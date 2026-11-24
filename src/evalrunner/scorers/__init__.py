"""scorer 共用的回答取文本逻辑。"""

from __future__ import annotations

from evalrunner.models import CaseOutput


def answer_text(output: CaseOutput) -> str:
    """优先用压平的正文；正文为空时退回 units（适配器可能只填 units）。"""
    text = (output.answer.text or "").strip()
    if text:
        return text
    return " ".join(unit.strip() for unit in output.answer.units if unit.strip())


def answer_top1(output: CaseOutput) -> str:
    """Top-1 结论单元；没有 units 时退回正文。"""
    units = [u.strip() for u in output.answer.units if u.strip()]
    if units:
        return units[0]
    return (output.answer.text or "").strip()
