"""replay 适配器：字段映射、variant 过滤、缺行、旧转储没有 context_urls。"""

from __future__ import annotations

import json

import pytest

from evalrunner.models import EvalCase, Expected
from evalrunner.sut import ReplaySUT


def case(case_id="r1"):
    return EvalCase(case_id=case_id, input="任意输入", expected=Expected(keywords=["k"]))


ROW_TMPL = {
    "variant": "full",
    "row_id": "r1",
    "negative": False,
    "abstained": False,
    "error": None,
    "rerank_top1": None,
    "ttft_ms": 1200.5,
    "latency_ms": 3200.0,
    "cost_cny": 0.0065,
    "causes": ["livenessProbe 探测过早", "initialDelaySeconds 太小"],
    "citations": ["https://kubernetes.io/a"],
    "recall_urls": ["https://kubernetes.io/a", "https://kubernetes.io/b"],
}


@pytest.fixture
def dump(tmp_dir):
    path = tmp_dir / "dump.jsonl"
    rows = [
        dict(ROW_TMPL),
        dict(ROW_TMPL, row_id="r2", abstained=True, causes=[], citations=[], latency_ms=900.0),
        dict(ROW_TMPL, row_id="r3", variant="bm25", causes=["别的东西"]),
        dict(ROW_TMPL, row_id="r4", error="timeout"),
    ]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return path


def test_filters_by_variant(dump):
    sut = ReplaySUT(dump, variant="full")
    assert sut.run_one(case("r3")).error.startswith("dump 里没有该 case")
    assert sut.run_one(case("r1")).answer.units[0] == "livenessProbe 探测过早"


def test_lists_available_variants(dump):
    assert set(ReplaySUT(dump).available_variants()) == {"full", "bm25"}


def test_maps_all_fields(dump):
    output = ReplaySUT(dump, variant="full").run_one(case("r1"))
    assert output.answer.units == ["livenessProbe 探测过早", "initialDelaySeconds 太小"]
    assert output.answer.citations == ["https://kubernetes.io/a"]
    assert output.answer.retrieved_urls == ["https://kubernetes.io/a", "https://kubernetes.io/b"]
    assert output.answer.context_urls == []  # 旧转储没有这个字段
    assert output.answer.text == "livenessProbe 探测过早\ninitialDelaySeconds 太小"
    assert output.latency_ms == 3200.0 and output.cost_cny == 0.0065
    assert output.error is None


def test_abstained_row_maps_to_empty_answer(dump):
    output = ReplaySUT(dump, variant="full").run_one(case("r2"))
    assert output.answer.abstained is True
    assert output.answer.units == []
    assert output.answer.text == ""


def test_error_row_passes_error_through(dump):
    output = ReplaySUT(dump, variant="full").run_one(case("r4"))
    assert output.error == "timeout"


def test_missing_row_is_error_not_crash(dump):
    output = ReplaySUT(dump, variant="full").run_one(case("nope"))
    assert output.error is not None
    assert output.extra["missing"] is True


def test_extra_keeps_raw_row_for_traceability(dump):
    output = ReplaySUT(dump, variant="full").run_one(case("r1"))
    assert output.extra["row_id"] == "r1"


def test_real_oncall_dump_is_readable(repo_root):
    """对真实转储的冒烟：d7 全量档 50 条必须都能取到。"""
    dump = (
        repo_root.parent
        / "default-workspace"
        / "oncall-copilot"
        / "eval"
        / "results_d7.jsonl"
    )
    if not dump.exists():
        pytest.skip("找不到 oncall results_d7.jsonl")
    sut = ReplaySUT(dump, variant="full")
    outputs = [sut.run_one(case(f"e{i:03d}")) for i in range(1, 11)]
    assert all(o.error is None for o in outputs)
    assert any(o.answer.units for o in outputs)
