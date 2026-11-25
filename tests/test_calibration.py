"""D5 校准分析：纯函数口径 + CLI 端到端。全部离线，不碰网络也不调 judge/embedding。

CLI 用例一律用 conftest 的 tmp_dir，不用 pytest 的 tmp_path：后者按 0o700 建目录，
Windows 沙箱 token 不是 owner，读写会 WinError 5。
"""

from __future__ import annotations

import itertools
import json

from evalrunner.calibration import (
    DEFAULT_THRESHOLDS,
    cos_rows,
    judge_stability,
    render_calibration_markdown,
    threshold_sweep,
)
from evalrunner.cli import main
from evalrunner.models import Answer, CaseOutput, RunRecord, Score
from evalrunner.runner import RunOutcome
from evalrunner.store import Store


def _semantic(case_id: str, cos: float, *, value: float | None = None) -> Score:
    """构造一条 semantic_sim 分数；value 默认等于 cos，需要区分时显式传入。"""
    return Score(
        case_id=case_id,
        scorer="semantic_sim",
        version="v1",
        value=cos if value is None else value,
        passed=cos >= 0.70,
        detail={"cos_raw": cos, "best_term": "x"},
    )


def _cos_scores() -> list[Score]:
    return [_semantic(f"c{i}", cos) for i, cos in enumerate([0.52, 0.68, 0.70, 0.72, 0.86])]


# -- cos_rows ---------------------------------------------------------------


def test_cos_rows_keeps_only_semantic_sim():
    scores = [
        _semantic("c1", 0.8),
        Score(case_id="c2", scorer="keyword", version="v1", value=1.0, passed=True, detail={"keyword": "x"}),
        Score(case_id="c3", scorer="judge", version="v1", value=1.0, passed=True, detail={}),
    ]
    assert [row["case_id"] for row in cos_rows(scores)] == ["c1"]


def test_cos_rows_skips_missing_cos_raw():
    scores = [
        _semantic("c1", 0.8),
        Score(case_id="c2", scorer="semantic_sim", version="v1", value=0.9, passed=True, detail={}),
    ]
    assert [row["case_id"] for row in cos_rows(scores)] == ["c1"]


def test_cos_rows_skips_unscored_and_uses_cos_raw():
    scores = [
        # value 被截断成 0.10，detail 里才是真值 0.90：阈值扫描必须认后者
        _semantic("c-truncated", 0.90, value=0.10),
        Score(
            case_id="c-abstain",
            scorer="semantic_sim",
            version="v1",
            value=None,
            passed=False,
            detail={"reason": "empty_output"},
        ),
    ]
    rows = cos_rows(scores)
    assert [row["case_id"] for row in rows] == ["c-truncated"]
    assert rows[0]["cos"] == 0.90
    assert rows[0]["passed_at_default"] is True


# -- threshold_sweep -------------------------------------------------------


def test_threshold_sweep_pass_counts():
    sweep = threshold_sweep(cos_rows(_cos_scores()), list(DEFAULT_THRESHOLDS))
    assert [item["threshold"] for item in sweep] == list(DEFAULT_THRESHOLDS)
    assert [item["passed"] for item in sweep] == [5, 4, 4, 4, 3, 1, 1, 1, 0]
    assert all(item["scored"] == 5 for item in sweep)
    assert sweep[4]["pass_rate"] == 3 / 5


def test_threshold_sweep_flipped_vs_default():
    sweep = threshold_sweep(cos_rows(_cos_scores()), list(DEFAULT_THRESHOLDS))
    assert [item["flipped_vs_default"] for item in sweep] == [2, 1, 1, 1, 0, 2, 2, 2, 3]


def test_threshold_sweep_empty_rows():
    sweep = threshold_sweep([], [0.50, 0.70])
    assert [item["scored"] for item in sweep] == [0, 0]
    assert [item["passed"] for item in sweep] == [0, 0]
    assert [item["pass_rate"] for item in sweep] == [0.0, 0.0]
    assert [item["flipped_vs_default"] for item in sweep] == [0, 0]


def test_default_thresholds_shape():
    assert len(DEFAULT_THRESHOLDS) == 9
    assert DEFAULT_THRESHOLDS[0] == 0.50
    assert DEFAULT_THRESHOLDS[-1] == 0.90
    assert all(round(b - a, 2) == 0.05 for a, b in itertools.pairwise(DEFAULT_THRESHOLDS))


# -- judge_stability -------------------------------------------------------


def test_judge_stability_all_consistent():
    data = {
        "meta": {},
        "rows": [
            {"case_id": "c1", "verdicts": ["correct", "correct", "correct"]},
            {"case_id": "c2", "verdicts": ["wrong", "wrong", "wrong"]},
        ],
    }
    result = judge_stability(data)
    assert result["n_cases"] == 2
    assert result["repeats"] == 3
    assert result["stable"] == 2
    assert result["flipped"] == 0
    assert result["flip_rate"] == 0.0
    assert result["by_case"]["c2"] == {"correct": 0, "partial": 0, "wrong": 3, "error": 0, "stable": True}
    assert result["agreement"] is None


def test_judge_stability_with_flips():
    data = {
        "meta": {},
        "rows": [
            {"case_id": "c1", "verdicts": ["correct", "correct", "correct"]},
            {"case_id": "c2", "verdicts": ["correct", "partial", "wrong"]},
            {"case_id": "c3", "verdicts": ["partial", "partial"]},
        ],
    }
    result = judge_stability(data)
    assert result["n_cases"] == 3
    assert result["flipped"] == 1
    assert result["stable"] == 2
    assert result["flip_rate"] == 1 / 3
    assert result["by_case"]["c2"] == {"correct": 1, "partial": 1, "wrong": 1, "error": 0, "stable": False}


def test_judge_stability_error_counts_as_flip():
    data = {
        "meta": {},
        "rows": [
            {"case_id": "c1", "verdicts": ["error", "correct"]},
            {"case_id": "c2", "verdicts": ["error", "error"]},
        ],
    }
    result = judge_stability(data)
    assert result["flipped"] == 2
    assert result["stable"] == 0
    assert result["by_case"]["c1"] == {"correct": 1, "partial": 0, "wrong": 0, "error": 1, "stable": False}


def test_judge_stability_agreement_and_ties():
    data = {
        "meta": {},
        "rows": [
            {"case_id": "c1", "verdicts": ["correct", "correct", "correct"]},
            {"case_id": "c2", "verdicts": ["partial", "wrong"]},  # 1:1 并列，取先出现的 partial
            {"case_id": "c3", "verdicts": ["wrong", "wrong"]},
        ],
    }
    labels = {"c1": "correct", "c2": "wrong", "c3": "wrong", "c-absent": "correct"}
    result = judge_stability(data, labels)
    agreement = result["agreement"]
    assert agreement["n"] == 3  # labels 里多出来的 case 跳过
    assert agreement["agree"] == 2
    assert agreement["rate"] == 2 / 3
    assert agreement["disagree"] == ["c2"]
    assert agreement["ties"] == ["c2"]


def test_judge_stability_empty_rows():
    result = judge_stability({"meta": {}, "rows": []})
    assert result == {
        "n_cases": 0,
        "repeats": 0,
        "stable": 0,
        "flipped": 0,
        "flip_rate": 0.0,
        "by_case": {},
        "agreement": None,
    }


# -- render_calibration_markdown ------------------------------------------


def _render_sample(stability: dict | None) -> str:
    sweep = threshold_sweep(cos_rows(_cos_scores()), [0.50, 0.70])
    meta = {"run_id": "r1", "scored": 5}
    return render_calibration_markdown(sweep, stability, meta)


def test_render_contains_threshold_table():
    stability = judge_stability({"meta": {}, "rows": [{"case_id": "c1", "verdicts": ["correct", "correct"]}]})
    md = _render_sample(stability)
    assert "# judge 校准实验" in md
    assert "## 阈值敏感度" in md
    assert "| threshold | passed | pass_rate | flipped |" in md
    assert "| 0.500 | 5 | 1.000 | 2 |" in md
    assert "| 0.700 | 3 | 0.600 | 0 |" in md


def test_render_marks_missing_stability():
    md = _render_sample(None)
    assert "## judge 重复判定稳定性" in md
    assert "本次未跑" in md
    assert "| case_id |" not in md


def test_render_stability_rows_and_meta():
    stability = judge_stability({"meta": {}, "rows": [{"case_id": "c2", "verdicts": ["correct", "partial"]}]})
    md = _render_sample(stability)
    assert "| case_id | verdicts 分布 | stable |" in md
    assert "| c2 | correct 1 · partial 1 · wrong 0 · error 0 | False |" in md
    assert "## meta" in md
    assert "| run_id | r1 |" in md


# -- CLI 端到端 ------------------------------------------------------------


def _write_run(db_path, scores: list[Score]) -> None:
    record = RunRecord(
        run_id="r-cal",
        sut="oncall-replay",
        git_sha="c1f712e",
        dataset_hash="d" * 16,
        model="deepseek-flash",
        judge_model="glm-5.3-flash",
        temperature=0.0,
        prompt_version="p1",
        n_cases=len(scores),
    )
    outputs = [CaseOutput(case_id=score.case_id, answer=Answer()) for score in scores]
    with Store(db_path) as store:
        store.save_run(RunOutcome(record=record, outputs=outputs, scores=scores))


def test_cli_calibrate_end_to_end(tmp_dir, capsys):
    db = tmp_dir / "eval.db"
    _write_run(db, [_semantic("c1", 0.60), _semantic("c2", 0.75), _semantic("c3", 0.90)])

    stability_path = tmp_dir / "judge_repeats.json"
    stability_path.write_text(
        json.dumps(
            {
                "meta": {"model": "glm-5.3-flash"},
                "rows": [
                    {"case_id": "c1", "verdicts": ["correct", "correct", "correct"]},
                    {"case_id": "c2", "verdicts": ["correct", "partial"]},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    out = tmp_dir / "calibration.md"

    code = main(
        [
            "calibrate",
            "--db",
            str(db),
            "--run-id",
            "r-cal",
            "--stability",
            str(stability_path),
            "--out",
            str(out),
        ]
    )

    assert code == 0
    printed = capsys.readouterr().out
    assert "scored=3" in printed
    assert "stable=1/2" in printed
    assert f"md: {out}" in printed
    assert out.exists()
    md = out.read_text(encoding="utf-8")
    assert "# judge 校准实验" in md
    assert "## judge 重复判定稳定性" in md
    assert "本次未跑" not in md


def test_cli_calibrate_empty_db_exits_two(tmp_dir, capsys):
    db = tmp_dir / "empty.db"
    # 先建库（Store 建表），但没有任何 run
    with Store(db):
        pass
    assert main(["calibrate", "--db", str(db)]) == 2
    assert "没有任何 run" in capsys.readouterr().err


def test_cli_calibrate_missing_stability_file_exits_one(tmp_dir, capsys):
    db = tmp_dir / "eval.db"
    _write_run(db, [_semantic("c1", 0.8)])
    missing = tmp_dir / "nope.json"
    assert main(["calibrate", "--db", str(db), "--stability", str(missing)]) == 1
    assert str(missing) in capsys.readouterr().err


def test_cli_calibrate_rejects_unknown_run_id(tmp_dir, capsys):
    db = tmp_dir / "eval.db"
    _write_run(db, [_semantic("c1", 0.8)])
    assert main(["calibrate", "--db", str(db), "--run-id", "nope"]) == 2
    assert "nope" in capsys.readouterr().err


def test_cli_calibrate_labels_review_tier_wins(tmp_dir, capsys):
    db = tmp_dir / "eval.db"
    _write_run(db, [_semantic("c1", 0.8), _semantic("c2", 0.4)])

    labels = tmp_dir / "labels.csv"
    labels.write_text(
        "case_id,tier_pre,review_tier\nc1,partial,correct\nc2,wrong,\n",
        encoding="utf-8",
    )
    stability_path = tmp_dir / "judge_repeats.json"
    stability_path.write_text(
        json.dumps(
            {
                "meta": {},
                "rows": [
                    {"case_id": "c1", "verdicts": ["correct", "correct"]},
                    {"case_id": "c2", "verdicts": ["wrong", "wrong"]},
                ],
            }
        ),
        encoding="utf-8",
    )
    out = tmp_dir / "calibration.md"
    code = main(
        [
            "calibrate",
            "--db",
            str(db),
            "--labels",
            str(labels),
            "--stability",
            str(stability_path),
            "--out",
            str(out),
        ]
    )
    assert code == 0
    assert "stable=2/2" in capsys.readouterr().out
    md = out.read_text(encoding="utf-8")
    # c1 的 review_tier=correct 覆盖 tier_pre=partial，因此与 judge 众数一致
    assert "与标注一致（复核后）：n=2，agree=2，rate=1.000" in md
