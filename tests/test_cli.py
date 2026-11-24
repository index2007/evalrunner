"""CLI 接线：档位校验、退出码、重复 run_id、缺溯源。全部离线（--no-judge --no-embedding）。"""

from __future__ import annotations

import json

import pytest

from evalrunner import dataset
from evalrunner.cli import main
from evalrunner.models import EvalCase, Expected
from evalrunner.store import Store


ROW = {
    "variant": "full",
    "row_id": "",
    "negative": False,
    "abstained": False,
    "error": None,
    "rerank_top1": None,
    "ttft_ms": 100.0,
    "latency_ms": 2000.0,
    "cost_cny": 0.01,
    "causes": ["OOMKilled 内存超限"],
    "citations": ["https://k8s.io/a"],
    "recall_urls": ["https://k8s.io/a"],
}


@pytest.fixture
def workspace(tmp_dir):
    cases = [
        EvalCase(case_id="c1", input="x", expected=Expected(keywords=["OOMKilled"])),
        EvalCase(case_id="c2", input="x", expected=Expected(keywords=["OOMKilled"])),
    ]
    dataset.write_cases(tmp_dir / "cases.jsonl", cases)
    rows = [dict(ROW, row_id="c1"), dict(ROW, row_id="c2", variant="bm25")]
    dump = tmp_dir / "dump.jsonl"
    dump.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    (tmp_dir / "empty.env").write_text("", encoding="utf-8")
    return tmp_dir


def base_args(workspace):
    return [
        "run",
        "--dataset", str(workspace / "cases.jsonl"),
        "--sut", "oncall-replay",
        "--results", str(workspace / "dump.jsonl"),
        "--out", str(workspace / "runs"),
        "--cache", str(workspace / "cache.jsonl"),
        "--env-file", str(workspace / "empty.env"),
        "--no-judge",
        "--no-embedding",
        "--git-sha", "c1f712e",
        "--model", "deepseek-flash",
        "--temperature", "0",
        "--prompt-version", "p1",
    ]


def test_multi_variant_dump_requires_variant(workspace, capsys):
    assert main(base_args(workspace)) == 2
    assert "多个档位" in capsys.readouterr().err


def test_unknown_variant_is_rejected(workspace, capsys):
    assert main(base_args(workspace) + ["--variant", "nope"]) == 2
    assert "没有档位" in capsys.readouterr().err


def test_successful_run_writes_scores(workspace, capsys):
    assert main(base_args(workspace) + ["--variant", "full", "--run-id", "r1"]) == 0
    out = capsys.readouterr().out
    assert "run_id: r1" in out and "cases=2" in out
    with Store(workspace / "runs" / "eval.db") as store:
        assert store.count("runs") == 1
        scores = store.scores_for("r1")
        # 2 条正样本 × (keyword_hit + abstain_guard 不适用)；拒答口径始终有 scorer 产出
        assert len(scores) == 4
        assert {s.scorer for s in scores} == {"keyword_hit", "abstain_guard"}


def test_duplicate_run_id_exits_one(workspace, capsys):
    args = base_args(workspace) + ["--variant", "full", "--run-id", "r1"]
    assert main(args) == 0
    assert main(args) == 1
    assert "已存在" in capsys.readouterr().err


def test_missing_temperature_exits_one(workspace, capsys):
    args = [a for a in base_args(workspace) if a not in {"--temperature", "0"}]
    assert main(args + ["--variant", "full"]) == 1
    assert "temperature" in capsys.readouterr().err


def test_missing_results_exits_two(workspace, capsys):
    args = [a for a in base_args(workspace)]
    idx = args.index("--results")
    del args[idx:idx + 2]
    assert main(args + ["--variant", "full"]) == 2
    assert "--results" in capsys.readouterr().err

def test_diff_out_directory_writes_both_files(tmp_dir):
    # B.6：run 的 --out 是目录，diff 以前把目录当文件写，抛 PermissionError。
    from datetime import datetime, timezone

    from evalrunner.models import RunRecord, Score
    from evalrunner.runner import RunOutcome

    def record(run_id: str) -> RunRecord:
        return RunRecord(
            run_id=run_id,
            created_at=datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
            sut="fake",
            git_sha="sha",
            dataset_hash="h",
            model="m",
            judge_model="j",
            temperature=0.0,
            prompt_version="p",
            n_cases=1,
        )

    db = tmp_dir / "eval.db"
    with Store(db) as store:
        store.save_run(RunOutcome(record=record("b"), outputs=[], scores=[Score(case_id="c1", scorer="kw", version="v1", value=0.2, passed=False)]))
        store.save_run(RunOutcome(record=record("c"), outputs=[], scores=[Score(case_id="c1", scorer="kw", version="v1", value=0.8, passed=True)]))
    out_dir = tmp_dir / "reports"
    assert main(["diff", "--baseline", "b", "--candidate", "c", "--db", str(db), "--out", str(out_dir)]) == 0
    assert (out_dir / "diff.md").exists()
    assert (out_dir / "diff.json").exists()
