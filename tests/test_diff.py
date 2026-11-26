"""diff_runs：四类变化、None 与阈值边界、计数一致、排序与元信息。

为什么用真实 Store 而不是 mock load_run：diff 的唯一输入是 load_run 的返回形状，
真实往返能顺带抓住 created_at 这类字段的类型变化（datetime → 文本 → datetime）。
"""

from __future__ import annotations

from datetime import UTC, datetime

from evalrunner.diff import diff_runs
from evalrunner.models import RunRecord, Score
from evalrunner.runner import RunOutcome
from evalrunner.store import Store

CREATED = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


def _record(
    run_id: str,
    *,
    dataset_hash: str = "hash-a",
    git_sha: str = "sha-base",
    model: str = "deepseek-flash",
    n_cases: int = 1,
) -> RunRecord:
    return RunRecord(
        run_id=run_id,
        created_at=CREATED,
        sut="fake-sut",
        git_sha=git_sha,
        dataset_hash=dataset_hash,
        model=model,
        judge_model="glm-5.3-flash",
        temperature=0.0,
        prompt_version="p1",
        n_cases=n_cases,
    )


def _score(
    case_id: str,
    *,
    value: float | None,
    passed: bool,
    scorer: str = "kw",
    detail: dict | None = None,
) -> Score:
    return Score(case_id=case_id, scorer=scorer, version="v1", value=value, passed=passed, detail=detail or {})


def _outcome(run_id: str, scores: list[Score], **record_kwargs) -> RunOutcome:
    return RunOutcome(record=_record(run_id, **record_kwargs), outputs=[], scores=scores)


def _store(tmp_dir, baseline: RunOutcome, candidate: RunOutcome) -> Store:
    store = Store(tmp_dir / "eval.db")
    store.save_run(baseline)
    store.save_run(candidate)
    return store


def test_improved_on_passed_flip(tmp_dir):
    baseline = _outcome("b", [_score("c1", value=0.2, passed=False)])
    candidate = _outcome("c", [_score("c1", value=0.8, passed=True)])
    with _store(tmp_dir, baseline, candidate) as store:
        result = diff_runs(store, "b", "c")
    assert result["changes"] == [
        {
            "case_id": "c1",
            "scorer": "kw",
            "kind": "improved",
            "baseline_value": 0.2,
            "candidate_value": 0.8,
            "baseline_passed": False,
            "candidate_passed": True,
            "note": "passed_flip",
            "broken": False,
        }
    ]
    assert result["summary"]["improved"] == 1
    assert result["summary"]["n_changes"] == 1
    assert result["summary"]["unchanged"] == 0


def test_regressed_on_passed_flip(tmp_dir):
    baseline = _outcome("b", [_score("c1", value=1.0, passed=True)])
    candidate = _outcome("c", [_score("c1", value=0.4, passed=False)])
    with _store(tmp_dir, baseline, candidate) as store:
        result = diff_runs(store, "b", "c")
    (change,) = result["changes"]
    assert change["kind"] == "regressed"
    assert change["note"] == "passed_flip"
    assert change["baseline_passed"] is True and change["candidate_passed"] is False
    assert result["summary"]["regressed"] == 1


def test_added_when_pair_only_in_candidate(tmp_dir):
    baseline = _outcome("b", [_score("c1", value=1.0, passed=True)], n_cases=1)
    candidate = _outcome(
        "c",
        [_score("c1", value=1.0, passed=True), _score("c2", value=0.0, passed=False)],
        n_cases=2,
    )
    with _store(tmp_dir, baseline, candidate) as store:
        result = diff_runs(store, "b", "c")
    (change,) = result["changes"]
    assert change == {
        "case_id": "c2",
        "scorer": "kw",
        "kind": "added",
        "baseline_value": None,
        "candidate_value": 0.0,
        "baseline_passed": None,
        "candidate_passed": False,
        "note": None,
        "broken": False,
    }
    assert result["summary"]["added"] == 1
    assert result["summary"]["unchanged"] == 1
    assert result["summary"]["n_cases"] == 2


def test_removed_when_pair_only_in_baseline(tmp_dir):
    baseline = _outcome(
        "b",
        [_score("c1", value=1.0, passed=True), _score("c2", value=0.5, passed=True)],
        n_cases=2,
    )
    candidate = _outcome("c", [_score("c1", value=1.0, passed=True)], n_cases=1)
    with _store(tmp_dir, baseline, candidate) as store:
        result = diff_runs(store, "b", "c")
    (change,) = result["changes"]
    assert change["case_id"] == "c2"
    assert change["kind"] == "removed"
    assert change["baseline_value"] == 0.5 and change["baseline_passed"] is True
    assert change["candidate_value"] is None and change["candidate_passed"] is None
    assert change["note"] is None
    assert result["summary"]["removed"] == 1


def test_value_only_improved(tmp_dir):
    baseline = _outcome("b", [_score("c1", value=0.60, passed=True)])
    candidate = _outcome("c", [_score("c1", value=0.70, passed=True)])
    with _store(tmp_dir, baseline, candidate) as store:
        result = diff_runs(store, "b", "c")
    (change,) = result["changes"]
    assert change["kind"] == "improved"
    assert change["note"] == "value_only"
    assert change["baseline_value"] == 0.60 and change["candidate_value"] == 0.70


def test_now_scored(tmp_dir):
    baseline = _outcome("b", [_score("c1", value=None, passed=True)])
    candidate = _outcome("c", [_score("c1", value=0.9, passed=True)])
    with _store(tmp_dir, baseline, candidate) as store:
        result = diff_runs(store, "b", "c")
    (change,) = result["changes"]
    assert change["kind"] == "improved"
    assert change["note"] == "now_scored"
    assert change["baseline_value"] is None and change["candidate_value"] == 0.9


def test_both_values_none_is_unchanged(tmp_dir):
    baseline = _outcome("b", [_score("c1", value=None, passed=False)])
    candidate = _outcome("c", [_score("c1", value=None, passed=False)])
    with _store(tmp_dir, baseline, candidate) as store:
        result = diff_runs(store, "b", "c")
    assert result["changes"] == []
    assert result["summary"]["n_changes"] == 0
    assert result["summary"]["unchanged"] == 1


def test_delta_below_threshold_is_unchanged(tmp_dir):
    baseline = _outcome("b", [_score("c1", value=0.70, passed=True)])
    candidate = _outcome("c", [_score("c1", value=0.72, passed=True)])
    with _store(tmp_dir, baseline, candidate) as store:
        result = diff_runs(store, "b", "c")
    assert result["changes"] == []
    assert result["summary"]["unchanged"] == 1


def test_delta_at_threshold_survives_float_error(tmp_dir):
    # 0.55 - 0.50 在二进制里是 0.04999999999999993，容差内仍应判为变化。
    baseline = _outcome("b", [_score("c1", value=0.50, passed=True)])
    candidate = _outcome("c", [_score("c1", value=0.55, passed=True)])
    with _store(tmp_dir, baseline, candidate) as store:
        result = diff_runs(store, "b", "c")
    (change,) = result["changes"]
    assert change["kind"] == "improved"
    assert change["note"] == "value_only"


def test_becoming_unscored_wins_when_value_missing(tmp_dir):
    # B.6 改口径：candidate 侧 value 变成 None = 该 scorer 不再适用（或崩了），记 unscored，
    # 不能按 baseline 的 passed 报成退化，也不能被 now_scored 报成改善。
    baseline = _outcome("b", [_score("c1", value=0.9, passed=True)])
    candidate = _outcome("c", [_score("c1", value=None, passed=False)])
    with _store(tmp_dir, baseline, candidate) as store:
        result = diff_runs(store, "b", "c")
    (change,) = result["changes"]
    assert change["kind"] == "unscored"
    assert change["note"] == "now_unscored"
    assert result["summary"]["regressed"] == 0
    assert result["summary"]["unscored"] == 1


def test_no_dataset_mismatch_when_hashes_match(tmp_dir):
    baseline = _outcome("b", [_score("c1", value=1.0, passed=True)], dataset_hash="same")
    candidate = _outcome("c", [_score("c1", value=1.0, passed=True)], dataset_hash="same")
    with _store(tmp_dir, baseline, candidate) as store:
        result = diff_runs(store, "b", "c")
    assert "dataset_mismatch" not in result


def test_dataset_mismatch_reports_both_hashes(tmp_dir):
    baseline = _outcome("b", [_score("c1", value=1.0, passed=True)], dataset_hash="hash-old")
    candidate = _outcome("c", [_score("c1", value=1.0, passed=True)], dataset_hash="hash-new")
    with _store(tmp_dir, baseline, candidate) as store:
        result = diff_runs(store, "b", "c")
    assert result["dataset_mismatch"] == {"baseline_hash": "hash-old", "candidate_hash": "hash-new"}
    assert result["summary"]["n_cases"] == 1  # 数据集不同也照样出 diff


def test_summary_matches_changes_in_fixed_scenario(tmp_dir):
    baseline = _outcome(
        "b",
        [_score("c1", value=0.0, passed=False), _score("c2", value=1.0, passed=True)],
        n_cases=2,
    )
    candidate = _outcome(
        "c",
        [
            _score("c1", value=0.8, passed=True),
            _score("c2", value=0.3, passed=False),
            _score("c3", value=1.0, passed=True),
        ],
        n_cases=3,
    )
    with _store(tmp_dir, baseline, candidate) as store:
        result = diff_runs(store, "b", "c")

    changes = result["changes"]
    assert [(c["case_id"], c["kind"]) for c in changes] == [
        ("c1", "improved"),
        ("c2", "regressed"),
        ("c3", "added"),
    ]
    summary = result["summary"]
    assert summary == {
        "n_cases": 3,
        "n_changes": 3,
        "improved": 1,
        "regressed": 1,
        "now_scored": 0,
        "unscored": 0,
        "broken": 0,
        "added": 1,
        "removed": 0,
        "unchanged": 0,
    }
    assert summary["n_changes"] == len(changes)
    assert summary["improved"] == sum(1 for c in changes if c["kind"] == "improved" and c["note"] != "now_scored")
    assert summary["regressed"] == sum(1 for c in changes if c["kind"] == "regressed" and c["note"] != "now_scored")
    for kind in ("added", "removed"):
        assert summary[kind] == sum(1 for c in changes if c["kind"] == kind)


def test_changes_sorted_by_case_then_scorer(tmp_dir):
    baseline = _outcome(
        "b",
        [
            _score("c2", value=0.0, passed=False, scorer="judge"),
            _score("c10", value=0.0, passed=False, scorer="kw"),
            _score("c2", value=0.0, passed=False, scorer="kw"),
        ],
        n_cases=2,
    )
    candidate = _outcome(
        "c",
        [
            _score("c2", value=0.9, passed=True, scorer="judge"),
            _score("c10", value=0.9, passed=True, scorer="kw"),
            _score("c2", value=0.9, passed=True, scorer="kw"),
        ],
        n_cases=2,
    )
    with _store(tmp_dir, baseline, candidate) as store:
        result = diff_runs(store, "b", "c")

    pairs = [(c["case_id"], c["scorer"]) for c in result["changes"]]
    assert pairs == sorted(pairs)
    assert pairs == [("c10", "kw"), ("c2", "judge"), ("c2", "kw")]
    assert result["summary"]["improved"] == 3


def test_run_metadata_fields(tmp_dir):
    baseline = _outcome(
        "b",
        [_score("c1", value=1.0, passed=True)],
        git_sha="sha-base",
        model="deepseek-flash",
        n_cases=1,
    )
    candidate = _outcome(
        "c",
        [_score("c1", value=1.0, passed=True)],
        git_sha="sha-cand",
        model="deepseek-pro",
        n_cases=1,
    )
    with _store(tmp_dir, baseline, candidate) as store:
        result = diff_runs(store, "b", "c")

    assert result["baseline"] == {
        "run_id": "b",
        "created_at": "2026-01-02T03:04:05+00:00",
        "git_sha": "sha-base",
        "model": "deepseek-flash",
        "n_cases": 1,
    }
    assert result["candidate"]["run_id"] == "c"
    assert result["candidate"]["git_sha"] == "sha-cand"
    assert result["candidate"]["model"] == "deepseek-pro"


def test_becoming_unscored_is_not_a_regression(tmp_dir):
    # B.6：candidate 侧 value 变成 None（scorer 不再适用）不是退化，应单独记 unscored。
    baseline = _outcome("b", [_score("c1", value=0.4, passed=False)])
    candidate = _outcome("c", [_score("c1", value=None, passed=False)])
    with _store(tmp_dir, baseline, candidate) as store:
        result = diff_runs(store, "b", "c")
    (change,) = result["changes"]
    assert change["kind"] == "unscored"
    assert change["note"] == "now_unscored"
    assert change["baseline_value"] == 0.4 and change["candidate_value"] is None
    assert result["summary"]["regressed"] == 0
    assert result["summary"]["unscored"] == 1


def test_crashed_scorer_is_flagged_broken(tmp_dir):
    baseline = _outcome("b", [_score("c1", value=1.0, passed=True, scorer="llm_judge")])
    candidate = _outcome(
        "c",
        [
            _score(
                "c1",
                value=None,
                passed=False,
                scorer="llm_judge",
                detail={"error": "JudgeError: judge HTTP 401"},
            )
        ],
    )
    with _store(tmp_dir, baseline, candidate) as store:
        result = diff_runs(store, "b", "c")

    (change,) = result["changes"]
    assert change["broken"] is True
    assert change["kind"] == "unscored"
    assert result["summary"]["broken"] == 1
    assert result["summary"]["unscored"] == 0  # broken 与 unscored 互斥
    assert result["summary"]["regressed"] == 0


def test_empty_output_is_broken_but_genuine_inapplicable_is_not(tmp_dir):
    baseline = _outcome(
        "b",
        [
            _score("c1", value=1.0, passed=True, scorer="llm_judge"),
            _score("c2", value=1.0, passed=True, scorer="llm_judge"),
        ],
        n_cases=2,
    )
    candidate = _outcome(
        "c",
        [
            _score(
                "c1",
                value=None,
                passed=False,
                scorer="llm_judge",
                detail={"applicable": True, "reason": "empty_output"},
            ),
            _score(
                "c2",
                value=None,
                passed=False,
                scorer="llm_judge",
                detail={"applicable": False, "reason": "must_abstain"},
            ),
        ],
        n_cases=2,
    )
    with _store(tmp_dir, baseline, candidate) as store:
        result = diff_runs(store, "b", "c")

    by_case = {change["case_id"]: change for change in result["changes"]}
    assert by_case["c1"]["broken"] is True
    assert by_case["c2"]["broken"] is False
    assert result["summary"]["broken"] == 1
    assert result["summary"]["unscored"] == 1


def test_now_scored_pass_counts_as_gained_not_improved(tmp_dir):
    baseline = _outcome("b", [_score("c1", value=None, passed=False, scorer="llm_judge")])
    candidate = _outcome("c", [_score("c1", value=0.9, passed=True, scorer="llm_judge")])
    with _store(tmp_dir, baseline, candidate) as store:
        result = diff_runs(store, "b", "c")

    (change,) = result["changes"]
    assert change["note"] == "now_scored"
    assert change["kind"] == "improved"
    assert result["summary"]["improved"] == 0
    assert result["summary"]["now_scored"] == 1


def test_now_scored_fail_is_not_a_regression(tmp_dir):
    baseline = _outcome("b", [_score("c1", value=None, passed=False, scorer="llm_judge")])
    candidate = _outcome("c", [_score("c1", value=0.2, passed=False, scorer="llm_judge")])
    with _store(tmp_dir, baseline, candidate) as store:
        result = diff_runs(store, "b", "c")

    (change,) = result["changes"]
    assert change["note"] == "now_scored"
    assert change["kind"] == "regressed"
    assert result["summary"]["regressed"] == 0
    assert result["summary"]["now_scored"] == 1
