"""报告渲染：把 plain dict 渲染为 Markdown / JSON 文本。

纯函数，只依赖标准库与同包的 mdtable，让 CLI 与测试都不必 import Store；同一份输入也能直接喂给
其它前端。字段缺失一律渲染成 ``—``，因为历史 run 不一定有全部字段。
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from evalrunner.mdtable import cell, fmt_num, table

_DASH = "—"
_PROVENANCE_LABELS = {"declared": "（人工声明）", "measured": "（实测）"}
_METRIC_SUFFIXES = {"n", "scored", "passed", "failed", "pass_rate", "mean_value"}


def _text(value: Any) -> str:
    return _DASH if value is None else str(value)


def _fmt_decimal(value: Any, digits: int) -> str:
    if value is None:
        return _DASH
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return cell(value)


def _fmt_int(value: Any) -> str:
    """计数列：SQLite 把 totals 读成 REAL（50.0），先取整再交给 fmt_num，避免 50.000。"""
    try:
        return fmt_num(int(value))
    except (TypeError, ValueError):
        return fmt_num(value)


def _scorer_names(totals: dict[str, Any]) -> list[str]:
    """从 ``{scorer}.{metric}`` 扁平键反推 scorer；排序保证报告稳定。"""
    names: set[str] = set()
    for key in totals:
        if "." not in key:
            continue
        name, suffix = key.rsplit(".", 1)
        if suffix in _METRIC_SUFFIXES:
            names.add(name)
    return sorted(names)


def _change_row(change: dict) -> list[Any]:
    return [
        change.get("case_id"),
        change.get("scorer"),
        _fmt_decimal(change.get("baseline_value"), 3),
        _fmt_decimal(change.get("candidate_value"), 3),
        _text(change.get("note")),
    ]


def _changestable(items: list[dict]) -> str:
    if not items:
        return "（无）"
    return table(
        ["case_id", "scorer", "baseline", "candidate", "note"],
        [_change_row(item) for item in items],
    )


def _casetable(items: list[dict]) -> str:
    if not items:
        return "（无）"
    return table(
        ["case_id", "scorer"],
        [[item.get("case_id"), item.get("scorer")] for item in items],
    )


def _provenance_rows(record: dict, provenance: dict) -> list[list[Any]]:
    """溯源表：值一律 `str()` 后再拼 measured/declared 标记。"""
    rows: list[list[Any]] = []
    for field in (
        "sut",
        "git_sha",
        "dataset_hash",
        "model",
        "judge_model",
        "temperature",
        "prompt_version",
        "created_at",
    ):
        value = _text(record.get(field))
        key = provenance.get(field)
        label = _PROVENANCE_LABELS.get(key) if isinstance(key, str) else None
        rows.append([field, f"{value}{label}" if label else value])
    return rows


def _metric_block(totals: dict) -> str:
    """按 scorer 展开的指标表；没有任何 scorer 时返回「（无）」。"""
    metric_rows: list[list[Any]] = []
    for name in _scorer_names(totals):
        metric_rows.append(
            [
                name,
                _fmt_int(totals.get(f"{name}.n")),
                _fmt_int(totals.get(f"{name}.scored")),
                _fmt_int(totals.get(f"{name}.passed")),
                _fmt_int(totals.get(f"{name}.failed")),
                _fmt_decimal(totals.get(f"{name}.pass_rate"), 3),
                _fmt_decimal(totals.get(f"{name}.mean_value"), 3),
            ]
        )
    if not metric_rows:
        return "（无）"
    return table(["scorer", "n", "scored", "passed", "failed", "pass_rate", "mean_value"], metric_rows)


def _cost_parts(record: dict, totals: dict) -> list[str]:
    """成本/耗时一行里的各项；老 run 缺 `embedding_http_requests` 时整项不出现。"""
    cost = record.get("cost_cny")
    if cost is None:
        cost = totals.get("cost_cny")
    elapsed = totals.get("elapsed_s")
    if elapsed is None:
        elapsed = record.get("elapsed_s")
    n_errors = record.get("n_errors")
    if n_errors is None:
        n_errors = totals.get("n_errors")

    parts = [
        f"成本 {_fmt_decimal(cost, 4)} 元",
        f"耗时 {_fmt_decimal(elapsed, 1)} s",
        f"用例 {_fmt_int(record.get('n_cases'))}",
        f"错误 {_fmt_int(n_errors)}",
        f"拒答 {_fmt_int(totals.get('abstained'))}",
    ]
    embed_requests = totals.get("embedding_http_requests")
    if embed_requests is not None:
        parts.append(f"embedding 请求 {_fmt_int(embed_requests)}")
    return parts


def render_run_markdown(record: dict) -> str:
    """渲染单次运行的摘要页：溯源 → 指标 → 成本与耗时 → 口径。"""
    totals = record.get("totals") or {}
    provenance = record.get("provenance_sources") or {}
    lines = [
        f"# 评测报告：{cell(record.get('run_id'))}",
        "",
        "## 溯源",
        "",
        table(["字段", "值"], _provenance_rows(record, provenance)),
        "",
        "## 指标",
        "",
        _metric_block(totals),
        "",
        "## 成本与耗时",
        "",
        " · ".join(_cost_parts(record, totals)),
        "",
        "## 口径",
        "",
        "- `pass_rate` = `passed` / `scored`，分母是 `scored`（value 非 None 的条数），**不是 `n_cases`**。",
        "- `n_cases` 含不适用、拒答等未打分的用例；比较两个 run 前先确认 `scored` 是否一致。",
    ]
    return "\n".join(lines)


def render_run_json(record: dict, scores: list[dict]) -> str:
    """导出机读结果；record 里可能出现 datetime，用 ``default=str`` 兜底。"""
    return json.dumps(
        {"record": record, "scores": scores},
        ensure_ascii=False,
        indent=2,
        default=str,
    )


def render_diff_markdown(diff: Mapping[str, Any], *, candidate_note: str = "") -> str:
    """渲染 baseline → candidate 的退化清单。

    ``now_scored`` 单列一节：baseline 为 None 的判定不是改善，混进「改善」会虚报。
    ``candidate_note`` 用来标"候选是隐式选的"——报告离开终端后仍要看得出这一点。
    """
    baseline = diff.get("baseline") or {}
    candidate = diff.get("candidate") or {}
    summary = diff.get("summary") or {}
    changes = diff.get("changes") or []
    mismatch = diff.get("dataset_mismatch")

    lines = [f"# 退化对比：{cell(baseline.get('run_id'))} → {cell(candidate.get('run_id'))}"]
    if candidate_note:
        lines += ["", f"> {candidate_note}"]
    if mismatch:
        lines += [
            "",
            (
                "> ⚠️ 两次运行的 dataset_hash 不同："
                f"{cell(mismatch.get('baseline_hash'))} → {cell(mismatch.get('candidate_hash'))}，"
                "对比结果按 case_id 对齐，口径可能有变。"
            ),
        ]

    summary_row = [
        _fmt_int(summary.get("n_cases")),
        _fmt_int(summary.get("n_changes")),
        _fmt_int(summary.get("improved")),
        _fmt_int(summary.get("regressed")),
        _fmt_int(summary.get("now_scored")),
        _fmt_int(summary.get("unscored")),
        _fmt_int(summary.get("broken")),
        _fmt_int(summary.get("added")),
        _fmt_int(summary.get("removed")),
        _fmt_int(summary.get("unchanged")),
    ]
    lines += [
        "",
        "## 结论",
        "",
        table(
            ["用例数", "变化", "改善", "退化", "新判定", "不适用", "缺失", "新增", "消失", "未变"],
            [summary_row],
        ),
    ]
    if not changes:
        lines += ["", "本次对比无差异"]

    broken = [change for change in changes if change.get("broken")]
    regressed = [
        change for change in changes if change.get("kind") == "regressed" and change.get("note") != "now_scored"
    ]
    improved = [change for change in changes if change.get("kind") == "improved" and change.get("note") != "now_scored"]
    gained = [change for change in changes if change.get("note") == "now_scored"]
    added = [change for change in changes if change.get("kind") == "added"]
    removed = [change for change in changes if change.get("kind") == "removed"]
    unscored = [change for change in changes if change.get("kind") == "unscored" and not change.get("broken")]

    lines += ["", "## 退化", "", _changestable(regressed)]
    lines += ["", "## 改善", "", _changestable(improved)]
    lines += ["", "## 新获得的判定（不算改善/退化）", "", _changestable(gained)]
    lines += ["", "## 变为不适用（不算退化）", "", _changestable(unscored)]
    lines += ["", "## 判定缺失（疑似故障，门禁会拦）", "", _changestable(broken)]
    lines += ["", "## 新增用例", "", _casetable(added)]
    lines += ["", "## 消失用例", "", _casetable(removed)]

    lines += [
        "",
        "## 口径",
        "",
        "- `passed_flip`：passed 发生翻转；False→True 记为改善，True→False 记为退化。",
        "- `value_only`：passed 未变，value 变化 ≥ 0.05。",
        (
            "- `now_scored`：baseline 侧 value 为 `—`、candidate 侧有值；单列为「新获得的判定」，"
            "既不计入改善也不计入退化（新开的口径不能当质量变化）。"
        ),
        (
            "- `now_unscored`：candidate 侧 value 变为 `—` 且不是故障（该 scorer 不再适用，如拒答口径调整）；"
            "单列为「变为不适用」。"
        ),
        (
            "- `broken`：candidate 侧 value 为 `—` 且带 `detail.error`，或 `detail.reason == empty_output`；"
            "这是评分体系故障，不是“不适用”，单列且不进 `unscored`。"
        ),
        "- 分类顺序：candidate 变不适用 > baseline 无判定 > pass 翻转 > value 幅度 ≥ 0.05。",
    ]
    return "\n".join(lines)


def render_diff_json(diff: Mapping[str, Any]) -> str:
    """diff 的机读原文；形状由 diff 生产者负责，这里不做加工。"""
    return json.dumps(diff, ensure_ascii=False, indent=2)
