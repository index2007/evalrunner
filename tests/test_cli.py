"""CLI 接线：档位校验、退出码、重复 run_id、缺溯源。全部离线（--no-judge --no-embedding）。"""

from __future__ import annotations

import json
from datetime import UTC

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
        "--dataset",
        str(workspace / "cases.jsonl"),
        "--sut",
        "oncall-replay",
        "--results",
        str(workspace / "dump.jsonl"),
        "--out",
        str(workspace / "runs"),
        "--cache",
        str(workspace / "cache.jsonl"),
        "--env-file",
        str(workspace / "empty.env"),
        "--no-judge",
        "--no-embedding",
        "--git-sha",
        "c1f712e",
        "--model",
        "deepseek-flash",
        "--temperature",
        "0",
        "--prompt-version",
        "p1",
    ]


def test_multi_variant_dump_requires_variant(workspace, capsys):
    assert main(base_args(workspace)) == 2
    assert "多个档位" in capsys.readouterr().err


def test_unknown_variant_is_rejected(workspace, capsys):
    assert main([*base_args(workspace), "--variant", "nope"]) == 2
    assert "没有档位" in capsys.readouterr().err


def test_successful_run_writes_scores(workspace, capsys):
    assert main([*base_args(workspace), "--variant", "full", "--run-id", "r1"]) == 0
    out = capsys.readouterr().out
    assert "run_id: r1" in out and "cases=2" in out
    with Store(workspace / "runs" / "eval.db") as store:
        assert store.count("runs") == 1
        scores = store.scores_for("r1")
        # 2 条正样本 × (keyword_hit + abstain_guard 不适用)；拒答口径始终有 scorer 产出
        assert len(scores) == 4
        assert {s.scorer for s in scores} == {"keyword_hit", "abstain_guard"}


def test_duplicate_run_id_exits_one(workspace, capsys):
    args = [*base_args(workspace), "--variant", "full", "--run-id", "r1"]
    assert main(args) == 0
    assert main(args) == 1
    assert "已存在" in capsys.readouterr().err


def test_missing_temperature_exits_one(workspace, capsys):
    args = [a for a in base_args(workspace) if a not in {"--temperature", "0"}]
    assert main([*args, "--variant", "full"]) == 1
    assert "temperature" in capsys.readouterr().err


def test_missing_results_exits_two(workspace, capsys):
    args = list(base_args(workspace))
    idx = args.index("--results")
    del args[idx : idx + 2]
    assert main([*args, "--variant", "full"]) == 2
    assert "--results" in capsys.readouterr().err


def test_diff_out_directory_writes_both_files(tmp_dir):
    # B.6：run 的 --out 是目录，diff 以前把目录当文件写，抛 PermissionError。
    from datetime import datetime

    from evalrunner.models import RunRecord, Score
    from evalrunner.runner import RunOutcome

    def record(run_id: str) -> RunRecord:
        return RunRecord(
            run_id=run_id,
            created_at=datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC),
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
        store.save_run(
            RunOutcome(
                record=record("b"),
                outputs=[],
                scores=[Score(case_id="c1", scorer="kw", version="v1", value=0.2, passed=False)],
            )
        )
        store.save_run(
            RunOutcome(
                record=record("c"),
                outputs=[],
                scores=[Score(case_id="c1", scorer="kw", version="v1", value=0.8, passed=True)],
            )
        )
    out_dir = tmp_dir / "reports"
    assert main(["diff", "--baseline", "b", "--candidate", "c", "--db", str(db), "--out", str(out_dir)]) == 0
    assert (out_dir / "diff.md").exists()
    assert (out_dir / "diff.json").exists()


def _seed_diff_runs(db, ids: list[str]) -> None:
    """建几条只有 keyword 分数的最小 run；created_at 递增，最后一条就是"最新"。"""
    from datetime import datetime, timedelta

    from evalrunner.models import RunRecord, Score
    from evalrunner.runner import RunOutcome

    base = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
    with Store(db) as store:
        for index, run_id in enumerate(ids):
            record = RunRecord(
                run_id=run_id,
                created_at=base + timedelta(minutes=index),
                sut="fake",
                git_sha="sha",
                dataset_hash="h",
                model="m",
                judge_model="j",
                temperature=0.0,
                prompt_version="p",
                n_cases=1,
            )
            score = Score(case_id="c1", scorer="kw", version="v1", value=0.2 * index, passed=index > 0)
            store.save_run(RunOutcome(record=record, outputs=[], scores=[score]))


def test_diff_implicit_candidate_warns_and_reports_it(tmp_dir, capsys):
    db = tmp_dir / "eval.db"
    _seed_diff_runs(db, ["base", "older", "latest"])
    out_dir = tmp_dir / "reports"

    assert main(["diff", "--baseline", "base", "--db", str(db), "--out", str(out_dir)]) == 0
    captured = capsys.readouterr()
    assert "隐式选了 latest" in captured.err
    assert "[隐式]" in captured.out
    assert "隐式选择" in (out_dir / "diff.md").read_text(encoding="utf-8")


def test_diff_fail_on_regression_requires_explicit_candidate(tmp_dir, capsys):
    db = tmp_dir / "eval.db"
    _seed_diff_runs(db, ["base", "latest"])

    code = main(["diff", "--baseline", "base", "--db", str(db), "--fail-on-regression"])
    assert code == 2
    assert "显式" in capsys.readouterr().err


def test_diff_explicit_candidate_has_no_warning(tmp_dir, capsys):
    db = tmp_dir / "eval.db"
    _seed_diff_runs(db, ["base", "latest"])
    out_dir = tmp_dir / "reports"

    assert main(["diff", "--baseline", "base", "--candidate", "latest", "--db", str(db), "--out", str(out_dir)]) == 0
    captured = capsys.readouterr()
    assert "隐式" not in captured.err
    assert "[隐式]" not in captured.out


def ticket_args(workspace):
    return [
        "run",
        "--dataset",
        str(workspace / "cases.jsonl"),
        "--sut",
        "jsonl-replay",
        "--results",
        str(workspace / "ticket_dump.jsonl"),
        "--out",
        str(workspace / "runs"),
        "--cache",
        str(workspace / "cache.jsonl"),
        "--env-file",
        str(workspace / "empty.env"),
        "--scorers",
        "label_exact",
        "--git-sha",
        "a771fda",
        "--model",
        "deepseek-flash",
        "--temperature",
        "0",
        "--prompt-version",
        "473935d98a7e",
    ]


@pytest.fixture
def ticket_workspace(tmp_dir):
    cases = [
        EvalCase(case_id="t1", input="x", expected=Expected(keywords=["INFRA"])),
        EvalCase(case_id="t2", input="x", expected=Expected(keywords=[], must_abstain=True)),
    ]
    dataset.write_cases(tmp_dir / "cases.jsonl", cases)
    base = {
        "units": ["基础设施与网络：证书过期", "优先级 P2"],
        "text": "类别：INFRA",
        "citations": [],
        "retrieved_urls": [],
        "context_urls": [],
        "error": None,
        "latency_ms": 1000.0,
        "ttft_ms": None,
        "cost_cny": 0.0006,
    }
    rows = [
        dict(
            base,
            case_id="t1",
            abstained=False,
            extra={"decision": {"category": "INFRA", "priority": "P2"}, "rule_gate": "passed"},
        ),
        dict(
            base, case_id="t2", units=[], text="缺标题", abstained=True, extra={"decision": None, "rule_gate": "short"}
        ),
    ]
    (tmp_dir / "ticket_dump.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    (tmp_dir / "empty.env").write_text("", encoding="utf-8")
    return tmp_dir


def test_jsonl_replay_with_label_exact(ticket_workspace, capsys):
    assert main([*ticket_args(ticket_workspace), "--run-id", "ticket-1"]) == 0
    out = capsys.readouterr().out
    assert "sut:    jsonl-replay" in out and "label_exact" in out
    with Store(ticket_workspace / "runs" / "eval.db") as store:
        scores = store.scores_for("ticket-1")
        assert {s.scorer for s in scores} == {"label_exact", "abstain_guard"}
        label = [s for s in scores if s.scorer == "label_exact"]
        assert len(label) == 2  # 两条都产出行，但只有正样本 scored
        assert label[0].value == 1.0 and label[1].value is None


def test_scorers_flag_limits_set_but_keeps_abstain_guard(workspace, capsys):
    assert main([*base_args(workspace), "--variant", "full", "--scorers", "keyword_hit", "--run-id", "r2"]) == 0
    with Store(workspace / "runs" / "eval.db") as store:
        assert {s.scorer for s in store.scores_for("r2")} == {"keyword_hit", "abstain_guard"}


def test_unknown_scorer_name_is_rejected(ticket_workspace):
    with pytest.raises(SystemExit) as exc:
        main([*ticket_args(ticket_workspace), "--scorers", "label_exact,nope"])
    assert exc.value.code == 2


def test_jsonl_replay_without_results_exits_two(ticket_workspace, capsys):
    args = ticket_args(ticket_workspace)
    idx = args.index("--results")
    del args[idx : idx + 2]
    assert main(args) == 2
    assert "--results" in capsys.readouterr().err


def test_run_without_default_env_file_is_ok(ticket_workspace, monkeypatch, capsys):
    # CI / 新克隆里没有 .secrets/：只跑不联网的 scorer 时不该因为缺 env 文件失败
    monkeypatch.chdir(ticket_workspace)
    args = ticket_args(ticket_workspace)
    args = [a for a in args if a not in {"--env-file", str(ticket_workspace / "empty.env")}]
    args += ["--run-id", "no-env"]
    assert main(args) == 0
    assert "label_exact" in capsys.readouterr().out


def test_run_with_explicit_missing_env_file_exits_two(ticket_workspace, capsys):
    args = ticket_args(ticket_workspace)
    idx = args.index("--env-file")
    args[idx + 1] = str(ticket_workspace / "nope.env")
    assert main(args) == 2
    assert "env 文件不存在" in capsys.readouterr().err


def _seed_gate_run(
    db,
    run_id: str,
    rows: list[tuple[str, str, float | None, bool, dict]],
    *,
    dataset_hash: str = "hash-a",
    minute: int = 0,
) -> None:
    """构造只带分数的 run，供 diff 门禁用例使用；rows = (case_id, scorer, value, passed, detail)。"""
    from datetime import datetime, timedelta

    from evalrunner.models import RunRecord, Score
    from evalrunner.runner import RunOutcome

    record = RunRecord(
        run_id=run_id,
        created_at=datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC) + timedelta(minutes=minute),
        sut="fake",
        git_sha="sha",
        dataset_hash=dataset_hash,
        model="m",
        judge_model="j",
        temperature=0.0,
        prompt_version="p",
        n_cases=len({row[0] for row in rows}),
    )
    scores = [
        Score(case_id=case_id, scorer=scorer, version="v1", value=value, passed=passed, detail=detail)
        for case_id, scorer, value, passed, detail in rows
    ]
    with Store(db) as store:
        store.save_run(RunOutcome(record=record, outputs=[], scores=scores))


def _gate_args(tmp_dir, baseline: str = "base", candidate: str = "cand") -> list[str]:
    return [
        "diff",
        "--db",
        str(tmp_dir / "gate.db"),
        "--baseline",
        baseline,
        "--candidate",
        candidate,
        "--out",
        str(tmp_dir / "gate-out"),
        "--fail-on-regression",
    ]


def test_gate_exits_four_when_candidate_scorer_crashed(tmp_dir, capsys):
    db = tmp_dir / "gate.db"
    _seed_gate_run(db, "base", [("c1", "llm_judge", 1.0, True, {})])
    _seed_gate_run(
        db,
        "cand",
        [("c1", "llm_judge", None, False, {"error": "JudgeError: judge HTTP 401"})],
        minute=1,
    )

    code = main(_gate_args(tmp_dir))
    captured = capsys.readouterr()
    assert code == 4
    assert "BROKEN c1  llm_judge" in captured.out
    assert "判定缺失" in captured.err


def test_gate_exits_four_on_dataset_mismatch(tmp_dir, capsys):
    db = tmp_dir / "gate.db"
    _seed_gate_run(db, "base", [("c1", "kw", 1.0, True, {})], dataset_hash="hash-a")
    _seed_gate_run(db, "cand", [("c1", "kw", 1.0, True, {})], dataset_hash="hash-b", minute=1)

    code = main(_gate_args(tmp_dir))
    captured = capsys.readouterr()
    assert code == 4
    assert "数据集不同" in captured.err


def test_gate_exits_four_when_candidate_dropped_a_scorer(tmp_dir, capsys):
    db = tmp_dir / "gate.db"
    _seed_gate_run(
        db,
        "base",
        [("c1", "kw", 1.0, True, {}), ("c1", "llm_judge", 1.0, True, {})],
    )
    _seed_gate_run(db, "cand", [("c1", "kw", 1.0, True, {})], minute=1)

    code = main(_gate_args(tmp_dir))
    captured = capsys.readouterr()
    assert code == 4
    assert "消失" in captured.err


def test_gate_ignores_newly_scored_failure(tmp_dir):
    db = tmp_dir / "gate.db"
    _seed_gate_run(db, "base", [("c1", "llm_judge", None, False, {"applicable": False, "reason": "no_answer_terms"})])
    _seed_gate_run(db, "cand", [("c1", "llm_judge", 0.2, False, {})], minute=1)

    assert main(_gate_args(tmp_dir)) == 0


def test_gate_still_exits_three_on_real_regression(tmp_dir):
    db = tmp_dir / "gate.db"
    _seed_gate_run(db, "base", [("c1", "kw", 1.0, True, {})])
    _seed_gate_run(db, "cand", [("c1", "kw", 0.0, False, {})], minute=1)

    assert main(_gate_args(tmp_dir)) == 3
