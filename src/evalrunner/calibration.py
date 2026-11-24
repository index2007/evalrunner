"""D5 校准分析：阈值敏感度、judge 重复判定稳定性、Markdown 渲染。

为什么全是纯函数：这两张表要能被反复重算（标注改了、阈值改了），不能每次都重跑
embedding / judge。输入只吃 Score 列表与 plain dict，CLI 与测试走同一条路径。

为什么 cos 用 detail["cos_raw"]：SemanticScorer 的 value 在展示层可能被四舍五入，
扫阈值时 0.6999 与 0.7001 必须可区分，所以只认未截断的原始浮点。
"""

from __future__ import annotations

from typing import Any

from evalrunner.models import Score

# 0.50 → 0.90，步长 0.05。覆盖"语义相似度阈值通常落在哪一段"，两端各留一格余量。
DEFAULT_THRESHOLDS: list[float] = [round(0.50 + 0.05 * i, 2) for i in range(9)]
# semantic_sim 的出厂阈值。cos_rows 的 passed_at_default 与 sweep 的 flipped 基准都取它，
# 与 cli run --threshold 的默认值保持一致。
DEFAULT_THRESHOLD = 0.70
VERDICT_KINDS = ("correct", "partial", "wrong", "error")
_DASH = "—"


def cos_rows(scores: list[Score]) -> list[dict]:
    """抽出 semantic_sim 的逐条余弦，作为扫阈值的唯一输入。

    value 为 None 的行（空输出/拒答）不参与阈值扫描——它们没有 cos，算进分母会让
    pass_rate 无故变低；detail 里缺 cos_raw 的行同理，那是历史数据或别的 scorer。
    """
    rows: list[dict] = []
    for score in scores:
        if score.scorer != "semantic_sim":
            continue
        if score.value is None:
            continue
        if "cos_raw" not in score.detail:
            continue
        raw = score.detail["cos_raw"]
        try:
            cos = float(raw)
        except (TypeError, ValueError):
            # 非数字说明那一行数据坏了；静默丢弃会让扫阈值的人以为样本变少了，所以报错。
            raise ValueError(f"case {score.case_id} 的 cos_raw 不是数字：{raw!r}") from None
        rows.append(
            {
                "case_id": score.case_id,
                "cos": cos,
                "passed_at_default": cos >= DEFAULT_THRESHOLD,
            }
        )
    return rows


def threshold_sweep(
    rows: list[dict],
    thresholds: list[float],
    default: float = DEFAULT_THRESHOLD,
) -> list[dict]:
    """对每个候选阈值算出 pass 数，并给出相对出厂阈值的翻转条数。

    flipped_vs_default 是"换阈值会让多少条判定变脸"的直接度量：为 0 的阈值说明
    这一段不是敏感区，选哪个都一样，报告里不必纠结。
    """
    base = [bool(row["cos"] >= default) for row in rows]
    sweep: list[dict] = []
    for threshold in thresholds:
        passed = 0
        flipped = 0
        for row, base_passed in zip(rows, base):
            now = bool(row["cos"] >= threshold)
            if now:
                passed += 1
            if now != base_passed:
                flipped += 1
        scored = len(rows)
        sweep.append(
            {
                "threshold": threshold,
                "scored": scored,
                "passed": passed,
                "pass_rate": (passed / scored) if scored else 0.0,
                "flipped_vs_default": flipped,
            }
        )
    return sweep


def judge_stability(data: dict, labels: dict[str, str] | None = None) -> dict:
    """统计同一输入重复判定的档位方差，并可选地算 judge 与人工标注的一致率。

    stable 的口径：该 case 全部判定都是同一档，且没有 error。没有判定（verdicts 为空）
    不算 stable——没有重复就谈不上稳定，把它算成稳定会虚高翻转率为 0。

    labels 的众数并列时取 dict 插入顺序第一个（即 verdicts 里先出现的档位），
    同时把该 case 记进 ties，让人知道一致率里有靠约定拍定的条目。
    """
    rows = data.get("rows") or []
    n_cases = len(rows)
    repeats = max((len(row.get("verdicts") or []) for row in rows), default=0)
    label_map = {key: value for key, value in (labels or {}).items() if value}

    by_case: dict[str, dict[str, Any]] = {}
    modes: dict[str, tuple[str | None, bool]] = {}
    flipped = 0

    for row in rows:
        case_id = row["case_id"]
        verdicts = [str(v) for v in (row.get("verdicts") or [])]
        counts = {kind: 0 for kind in VERDICT_KINDS}
        tally: dict[str, int] = {}
        for verdict in verdicts:
            if verdict in counts:
                counts[verdict] += 1
            if verdict != "error":
                tally[verdict] = tally.get(verdict, 0) + 1

        non_error = sum(tally.values())
        stable = non_error > 0 and counts["error"] == 0 and len(tally) == 1
        if not stable:
            flipped += 1
        by_case[case_id] = {**counts, "stable": stable}

        if tally:
            best = max(tally.values())
            mode = max(tally, key=lambda kind: tally[kind])  # 并列时取插入顺序第一个
            tie = sum(1 for count in tally.values() if count == best) > 1
        else:
            mode, tie = None, False
        modes[case_id] = (mode, tie)

    agreement: dict[str, Any] | None = None
    if label_map:
        n = 0
        agree = 0
        disagree: list[str] = []
        ties: list[str] = []
        for row in rows:
            case_id = row["case_id"]
            if case_id not in label_map:
                continue
            mode, tie = modes[case_id]
            if mode is None:
                continue  # judge 全是 error，没有可比对的档位
            n += 1
            if tie:
                ties.append(case_id)
            if mode == label_map[case_id]:
                agree += 1
            else:
                disagree.append(case_id)
        agreement = {
            "n": n,
            "agree": agree,
            "rate": (agree / n) if n else 0.0,
            "disagree": disagree,
            "ties": ties,
        }

    return {
        "n_cases": n_cases,
        "repeats": repeats,
        "stable": n_cases - flipped,
        "flipped": flipped,
        "flip_rate": (flipped / n_cases) if n_cases else 0.0,
        "by_case": by_case,
        "agreement": agreement,
    }


def _cell(value: Any) -> str:
    """表格单元格：转义竖线并压掉换行，避免破坏 Markdown 表格结构。"""
    if value is None:
        return _DASH
    return str(value).replace("|", "\\|").replace("\n", " ")


def _num(value: Any) -> str:
    """数字统一三位小数；非数字原样返回，别让一个字符串字段把整张表搞崩。"""
    if value is None:
        return _DASH
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return _cell(value)


def _table(header: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] * len(header)) + "|",
    ]
    lines.extend("| " + " | ".join(_cell(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def _verdict_cell(counts: dict[str, Any]) -> str:
    return " · ".join(f"{kind} {counts[kind]}" for kind in VERDICT_KINDS)


def render_calibration_markdown(
    sweep: list[dict],
    stability: dict | None,
    meta: dict,
) -> str:
    """渲染 D5 报告。

    stability 为 None 时保留小节标题但写「本次未跑」：让读者一眼看到这一项缺失，
    而不是以为报告漏了一节。
    """
    lines = ["# judge 校准实验", "", "## 阈值敏感度", ""]
    if sweep:
        lines.append(
            _table(
                ["threshold", "passed", "pass_rate", "flipped"],
                [
                    [
                        _num(item.get("threshold")),
                        _num(item.get("passed")),
                        _num(item.get("pass_rate")),
                        _num(item.get("flipped_vs_default")),
                    ]
                    for item in sweep
                ],
            )
        )
    else:
        lines.append("（无）")

    lines += ["", "## judge 重复判定稳定性", ""]
    if stability is None:
        lines.append("（本次未跑）")
    else:
        lines.append(
            f"- case 数 {_num(stability.get('n_cases'))}，最多重复 {_num(stability.get('repeats'))} 次，"
            f"翻转 {_num(stability.get('flipped'))}（flip_rate={_num(stability.get('flip_rate'))}）"
        )
        agreement = stability.get("agreement")
        if agreement:
            lines.append(
                f"- 与人工标注一致：n={_num(agreement.get('n'))}，agree={_num(agreement.get('agree'))}，"
                f"rate={_num(agreement.get('rate'))}"
            )
            if agreement.get("disagree"):
                lines.append("- 不一致：" + "、".join(str(case_id) for case_id in agreement["disagree"]))
            if agreement.get("ties"):
                lines.append("- 众数并列：" + "、".join(str(case_id) for case_id in agreement["ties"]))
        lines.append("")
        rows = [
            [case_id, _verdict_cell(counts), str(bool(counts.get("stable")))]
            for case_id, counts in (stability.get("by_case") or {}).items()
        ]
        lines.append(_table(["case_id", "verdicts 分布", "stable"], rows) if rows else "（无）")

    lines += ["", "## meta", ""]
    if meta:
        lines.append(
            _table(
                ["字段", "值"],
                [[key, value if isinstance(value, str) else _num(value)] for key, value in sorted(meta.items())],
            )
        )
    else:
        lines.append("（无）")

    return "\n".join(lines) + "\n"
