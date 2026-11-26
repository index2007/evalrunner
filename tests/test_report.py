"""report 渲染的离线测试：固定 dict，不碰 Store、不联网、不写文件。"""

from __future__ import annotations

import json
from datetime import UTC, datetime

from evalrunner.report import (
    render_diff_json,
    render_diff_markdown,
    render_run_json,
    render_run_markdown,
)


def _record(**overrides):
    record = {
        "run_id": "r-001",
        "created_at": "2026-11-23T10:00:00+00:00",
        "sut": "oncall",
        "sut_params": {"variant": "dump50"},
        "git_sha": "abc1234",
        "dataset_hash": "ds-999",
        "model": "deepseek-flash",
        "judge_model": "glm-4",
        "temperature": 0.2,
        "prompt_version": "p1",
        "scorer_versions": {"llm_judge": "v2"},
        "scorer_params": {"llm_judge": {"threshold": 0.5}},
        "provenance_sources": {"model": "declared", "git_sha": "measured"},
        "n_cases": 50,
        "n_errors": 1,
        "cost_cny": 1.23456,
        "totals": {
            "llm_judge.n": 50,
            "llm_judge.scored": 48,
            "llm_judge.passed": 36,
            "llm_judge.pass_rate": 0.75,
            "llm_judge.mean_value": 0.81234,
            "n_errors": 1,
            "abstained": 2,
            "cost_cny": 1.23456,
            "elapsed_s": 12.34,
        },
    }
    record.update(overrides)
    return record


def _change(**overrides):
    change = {
        "case_id": "e007",
        "scorer": "llm_judge",
        "kind": "regressed",
        "baseline_value": 1.0,
        "candidate_value": 0.5,
        "baseline_passed": True,
        "candidate_passed": False,
        "note": "passed_flip",
        "broken": False,
    }
    change.update(overrides)
    return change


def _summary(changes):
    return {
        "n_cases": 50,
        "n_changes": len(changes),
        "improved": sum(1 for c in changes if c["kind"] == "improved" and c["note"] != "now_scored"),
        "regressed": sum(1 for c in changes if c["kind"] == "regressed" and c["note"] != "now_scored"),
        "now_scored": sum(1 for c in changes if c["note"] == "now_scored"),
        "unscored": sum(1 for c in changes if c["kind"] == "unscored" and not c["broken"]),
        "broken": sum(1 for c in changes if c["broken"]),
        "added": sum(1 for c in changes if c["kind"] == "added"),
        "removed": sum(1 for c in changes if c["kind"] == "removed"),
        "unchanged": 148,
    }


def _diff(changes=None, mismatch=None):
    changes = changes or []
    diff = {
        "baseline": {
            "run_id": "r-base",
            "created_at": "2026-11-20T10:00:00+00:00",
            "git_sha": "base111",
            "model": "deepseek-flash",
            "n_cases": 50,
        },
        "candidate": {
            "run_id": "r-cand",
            "created_at": "2026-11-21T10:00:00+00:00",
            "git_sha": "cand222",
            "model": "deepseek-flash",
            "n_cases": 50,
        },
        "summary": _summary(changes),
        "changes": changes,
    }
    if mismatch is not None:
        diff["dataset_mismatch"] = mismatch
    return diff


def _section(markdown: str, heading: str) -> str:
    """取 ``## <heading>`` 到下一个 ``## `` 之间的正文。"""
    marker = f"## {heading}\n"
    start = markdown.index(marker) + len(marker)
    end = markdown.find("\n## ", start)
    return markdown[start:] if end == -1 else markdown[start:end]


def test_run_markdown_has_fields_and_provenance_labels():
    markdown = render_run_markdown(_record())

    assert markdown.startswith("# 评测报告：r-001")
    for value in (
        "oncall",
        "abc1234",
        "ds-999",
        "glm-4",
        "0.2",
        "p1",
        "2026-11-23T10:00:00+00:00",
    ):
        assert value in markdown
    assert "deepseek-flash（人工声明）" in markdown
    assert "abc1234（实测）" in markdown
    # 这份 fixture 是改造前的老 record：totals 里没有 {scorer}.failed，该列渲染成 —，不是 0
    assert "| llm_judge | 50 | 48 | 36 | — | 0.750 | 0.812 |" in markdown
    assert "1.2346" in markdown
    assert "12.3" in markdown


def test_run_markdown_metric_table_has_failed_column():
    record = _record()
    record["totals"] = {**record["totals"], "llm_judge.failed": 2}

    markdown = render_run_markdown(record)

    assert "| scorer | n | scored | passed | failed | pass_rate | mean_value |" in markdown
    assert "| llm_judge | 50 | 48 | 36 | 2 | 0.750 | 0.812 |" in markdown


def test_run_markdown_old_record_without_failed_renders_dash():
    markdown = render_run_markdown(_record())

    assert "| scorer | n | scored | passed | failed | pass_rate | mean_value |" in markdown
    assert "| llm_judge | 50 | 48 | 36 | — | 0.750 | 0.812 |" in markdown
    assert "| llm_judge | 50 | 48 | 36 | 0 |" not in markdown


def test_run_markdown_tolerates_missing_keys():
    markdown = render_run_markdown({})

    assert markdown.startswith("# 评测报告：—")
    assert "## 溯源" in markdown
    assert "（无）" in markdown
    assert markdown.count("—") >= 8


def test_run_json_roundtrips_record_and_scores():
    scores = [
        {
            "case_id": "e001",
            "scorer": "llm_judge",
            "version": "v2",
            "value": 1.0,
            "passed": True,
            "detail": {},
        }
    ]
    record = _record(created_at=datetime(2026, 11, 23, 10, 0, tzinfo=UTC))

    loaded = json.loads(render_run_json(record, scores))

    assert loaded["scores"] == scores
    assert loaded["record"]["run_id"] == "r-001"
    assert loaded["record"]["created_at"] == str(record["created_at"])


def test_diff_markdown_without_mismatch_has_no_warning():
    markdown = render_diff_markdown(_diff([_change()]))

    assert "# 退化对比：r-base → r-cand" in markdown
    assert "⚠️" not in markdown
    assert "dataset_hash 不同" not in markdown


def test_diff_markdown_with_mismatch_warns():
    markdown = render_diff_markdown(
        _diff(
            [_change()],
            mismatch={"baseline_hash": "hash-a", "candidate_hash": "hash-b"},
        )
    )

    assert "> ⚠️ 两次运行的 dataset_hash 不同：hash-a → hash-b" in markdown
    assert "口径可能有变" in markdown


def test_regressed_row_lands_in_degraded_section():
    markdown = render_diff_markdown(_diff([_change()]))

    degraded = _section(markdown, "退化")
    assert "e007" in degraded
    assert "passed_flip" in degraded
    assert "| 1.000 | 0.500 |" in degraded


def test_now_scored_is_not_improved_but_gained():
    now_scored = _change(
        case_id="e010",
        kind="improved",
        baseline_value=None,
        candidate_value=0.8,
        baseline_passed=False,
        candidate_passed=True,
        note="now_scored",
    )
    markdown = render_diff_markdown(_diff([now_scored]))

    assert "e010" not in _section(markdown, "改善")
    assert "e010" in _section(markdown, "新获得的判定（不算改善/退化）")


def test_added_and_removed_have_their_own_sections():
    changes = [
        _change(case_id="new-1", kind="added", note=None),
        _change(case_id="old-1", kind="removed", note=None),
    ]
    markdown = render_diff_markdown(_diff(changes))

    assert "new-1" in _section(markdown, "新增用例")
    assert "old-1" not in _section(markdown, "新增用例")
    assert "old-1" in _section(markdown, "消失用例")
    assert "new-1" not in _section(markdown, "消失用例")


def test_empty_changes_still_render_conclusion_and_no_diff_line():
    markdown = render_diff_markdown(_diff([]))

    assert "## 结论" in markdown
    assert "本次对比无差异" in markdown
    assert "（无）" in _section(markdown, "退化")


def test_empty_diff_dict_does_not_crash():
    markdown = render_diff_markdown({})

    assert markdown.startswith("# 退化对比：— → —")
    assert "本次对比无差异" in markdown


def test_diff_json_roundtrips_input():
    diff = _diff([_change()])

    assert json.loads(render_diff_json(diff)) == diff


def test_none_values_render_as_dash_not_none():
    now_scored = _change(
        case_id="e011",
        kind="improved",
        baseline_value=None,
        candidate_value=0.6,
        baseline_passed=False,
        candidate_passed=True,
        note="now_scored",
    )
    markdown = render_diff_markdown(_diff([now_scored]))

    assert "| — | 0.600 |" in markdown
    assert "None" not in markdown


def test_run_markdown_cost_falls_back_to_totals():
    record = _record(cost_cny=None, n_errors=None)

    markdown = render_run_markdown(record)

    assert "成本 1.2346 元" in markdown
    assert "错误 1" in markdown


def test_run_markdown_shows_embedding_requests_when_recorded():
    md = render_run_markdown(_record(totals={**_record()["totals"], "embedding_http_requests": 5}))
    assert "embedding 请求 5" in md


def test_run_markdown_old_record_without_embedding_requests_keeps_line_clean():
    # 老 run 没有这个键：整句不出现，而不是显示成 0 或 "—"
    md = render_run_markdown(_record())
    assert "embedding 请求" not in md


def test_broken_has_its_own_section_and_not_in_unscored():
    broken = _change(
        case_id="e011",
        kind="unscored",
        baseline_value=1.0,
        candidate_value=None,
        baseline_passed=True,
        candidate_passed=False,
        note="now_unscored",
        broken=True,
    )
    markdown = render_diff_markdown(_diff([broken]))

    assert "e011" in _section(markdown, "判定缺失（疑似故障，门禁会拦）")
    assert "e011" not in _section(markdown, "变为不适用（不算退化）")


def test_now_scored_failing_verdict_stays_out_of_regressed_section():
    gained = _change(
        case_id="e012",
        kind="regressed",
        baseline_value=None,
        candidate_value=0.2,
        baseline_passed=False,
        candidate_passed=False,
        note="now_scored",
    )
    markdown = render_diff_markdown(_diff([gained]))

    assert "e012" not in _section(markdown, "退化")
    assert "e012" in _section(markdown, "新获得的判定（不算改善/退化）")
