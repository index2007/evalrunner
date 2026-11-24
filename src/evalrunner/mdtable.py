"""Markdown 表格与数字单元格渲染：report 与 calibration 共用的展示层。

为什么单独一层：两边原本各有一份逐字节相同的 ``_cell``/``_table``，改一处忘另一处
就会出现表格宽度或转义不一致；数字格式的差异（bool、int、三位小数）集中到 ``fmt_num``。
"""

from __future__ import annotations

from typing import Any

_DASH = "—"


def cell(value: Any) -> str:
    """表格单元格：转义竖线并压掉换行，避免破坏 Markdown 表格结构。"""
    text = _DASH if value is None else str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def table(header: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] * len(header)) + "|",
    ]
    lines.extend("| " + " | ".join(cell(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def fmt_num(value: Any) -> str:
    """数字统一三位小数；非数字原样返回，别让一个字符串字段把整张表搞崩。

    bool 必须先于 int 判断：True/False 是有限取值域，渲染成 1/0 会丢掉语义。
    """
    if value is None:
        return _DASH
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return cell(value)
