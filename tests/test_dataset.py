"""数据集转换、内容级 hash、case_id 账本。口径见 docs/D1-契约.md §3。"""

from __future__ import annotations

import hashlib
import json

import pytest

from evalrunner import dataset
from evalrunner.models import EvalCase


@pytest.fixture(scope="module")
def converted(repo_root):
    return dataset.load_raw(repo_root / "datasets" / "oncall_cases_raw.jsonl")


def test_convert_counts_and_ids(converted):
    assert len(converted) == 50
    positives = [c for c in converted if not c.expected.must_abstain]
    assert len(positives) == 40
    assert len(converted) - len(positives) == 10


def test_convert_does_not_lose_content(converted, repo_root):
    raw = [
        json.loads(line)
        for line in (repo_root / "datasets" / "oncall_cases_raw.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_id = {c.case_id: c for c in converted}
    for row in raw:
        case = by_id[row["id"]]
        assert case.input == row["symptom"]
        assert case.expected.answer_terms == [row["gold_root_cause"]]
        assert case.expected.doc_urls == row["gold_doc_urls"]
        assert case.expected.keywords == row["gold_keywords"]
        assert case.expected.must_abstain == row["negative"]


def test_doc_urls_are_lists_not_strings(converted):
    """oncall 的 gold_doc_urls 是列表；转成 str 会把 URL 拆成字符，这里防止回归。"""
    assert all(isinstance(c.expected.doc_urls, list) for c in converted)


def test_tags_carry_resource_type_and_negative(converted):
    case = next(c for c in converted if c.case_id == "e001")
    assert case.tags == ["resource_type:Pod"]
    negative = next(c for c in converted if c.expected.must_abstain)
    assert "negative" in negative.tags


def test_hash_ignores_meta(converted):
    case = converted[0]
    base = EvalCase(**case.model_dump())
    with_meta = EvalCase(**{**case.model_dump(), "meta": {"source_sha256": "x", "line": 99}})
    assert dataset.dataset_hash([base]) == dataset.dataset_hash([with_meta])


def test_hash_ignores_serialization_format(converted, tmp_dir):
    """同一内容的两种写法（key 顺序不同、有无空格）必须得到同一个 hash。"""
    case = converted[0]
    canon = dataset.dataset_hash([case])
    shuffled = case.model_dump()
    reordered = json.loads(json.dumps(shuffled))  # 重新解析后 key 顺序由写入方决定
    assert dataset.dataset_hash([EvalCase.model_validate(reordered)]) == canon

    compact = tmp_dir / "compact.jsonl"
    spaced = tmp_dir / "spaced.jsonl"
    payload = case.model_dump()
    compact.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    spaced.write_text(json.dumps(payload, ensure_ascii=False, indent=None) + "\n", encoding="utf-8")
    assert dataset.dataset_hash(dataset.load_cases(compact)) == dataset.dataset_hash(dataset.load_cases(spaced))


def test_hash_changes_when_content_changes(converted):
    case = converted[0]
    mutated = case.model_copy(update={"expected": case.expected.model_copy(update={"keywords": ["x"]})})
    assert dataset.dataset_hash([case]) != dataset.dataset_hash([mutated])


def test_hash_is_order_independent(converted):
    assert dataset.dataset_hash(converted) == dataset.dataset_hash(list(reversed(converted)))


def test_full_dataset_hash_is_stable(converted, repo_root):
    """锁住 hash：改了字段定义或转换逻辑，这条会先红。

    文件级 sha 按把 CRLF 折成 LF 后的字节算：同一个 git blob 在不同 checkout 上
    可能是 CRLF 或 LF（core.autocrlf 决定），裸字节 sha 因此不可跨机器比较。
    内容级 ``dataset_hash`` 才是契约值，它本来就与行尾无关。
    """
    assert dataset.dataset_hash(converted) == "c4ac9c5217e90be042b47ccc12c504de0701a1b326134cd86bd5abbeb2c171f2"
    raw = (repo_root / "datasets" / "oncall_cases_raw.jsonl").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(raw).hexdigest() == "d9018125905c9af350ed2638c2a89b484b79756ae19b5c465bb2966bb34acec4"


def test_load_cases_rejects_duplicate_id(tmp_dir):
    case = EvalCase(case_id="dup", input="x", expected={"keywords": ["k"]})
    path = tmp_dir / "dup.jsonl"
    path.write_text(case.model_dump_json() + "\n" + case.model_dump_json() + "\n", encoding="utf-8")
    with pytest.raises(dataset.DatasetError, match="case_id 重复"):
        dataset.load_cases(path)


def test_ledger_only_grows(converted, tmp_dir):
    ledger = tmp_dir / "case_ids.txt"
    first = dataset.sync_id_ledger(ledger, converted)
    assert len(first["added"]) == 50 and first["retired"] == []

    second = dataset.sync_id_ledger(ledger, converted)
    assert second == {"added": [], "retired": []}
    assert dataset.read_id_ledger(ledger) == sorted(c.case_id for c in converted)

    subset = converted[1:]
    third = dataset.sync_id_ledger(ledger, subset)
    assert third["added"] == []
    assert third["retired"] == [converted[0].case_id]
    assert converted[0].case_id in dataset.read_id_ledger(ledger)  # 退役不删账本


def test_ledger_appends_new_ids_only(converted, tmp_dir):
    ledger = tmp_dir / "case_ids.txt"
    dataset.sync_id_ledger(ledger, converted[:10])
    new_case = EvalCase(case_id="e999", input="new", expected={"keywords": ["k"]})
    state = dataset.sync_id_ledger(ledger, [*converted[:10], new_case])
    assert state["added"] == ["e999"]
    assert dataset.read_id_ledger(ledger)[-1] == "e999"


def test_write_cases_keeps_old_file_when_render_fails(tmp_dir, monkeypatch):
    from evalrunner.models import EvalCase, Expected

    path = tmp_dir / "cases.jsonl"
    path.write_text("old-content\n", encoding="utf-8")
    cases = [
        EvalCase(case_id="a", input="x", expected=Expected(keywords=["k"])),
        EvalCase(case_id="b", input="x", expected=Expected(keywords=["k"])),
    ]

    def boom(self):
        raise RuntimeError("序列化失败")

    monkeypatch.setattr(EvalCase, "model_dump_json", boom)
    import pytest

    with pytest.raises(RuntimeError):
        dataset.write_cases(path, cases)

    assert path.read_text(encoding="utf-8") == "old-content\n"  # 旧文件没被截断
    assert not (tmp_dir / "cases.jsonl.tmp").exists()  # 临时文件已清掉
