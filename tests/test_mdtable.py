"""mdtable 的离线测试：report 与 calibration 共用的单元格/表格/数字渲染。"""

from __future__ import annotations

from evalrunner.mdtable import cell, fmt_num, table


def test_cell_none_renders_dash():
    assert cell(None) == "—"


def test_cell_escapes_pipe_and_flattens_newline():
    assert cell("a|b") == "a\\|b"
    assert cell("a\nb") == "a b"
    assert cell("a|b\nc|d") == "a\\|b c\\|d"


def test_cell_stringifies_non_none_values():
    assert cell(0) == "0"
    assert cell(1.5) == "1.5"
    assert cell(False) == "False"


def test_table_renders_header_separator_and_rows():
    rendered = table(["a", "b"], [[1, "x|y"], [None, "z"]])

    assert rendered == "| a | b |\n|---|---|\n| 1 | x\\|y |\n| — | z |"


def test_table_without_rows_keeps_header_and_separator():
    assert table(["a", "b"], []) == "| a | b |\n|---|---|"


def test_fmt_num_none_renders_dash():
    assert fmt_num(None) == "—"


def test_fmt_num_bool_renders_word_not_digit():
    assert fmt_num(True) == "True"
    assert fmt_num(False) == "False"


def test_fmt_num_int_stays_integer_literal():
    assert fmt_num(0) == "0"
    assert fmt_num(42) == "42"


def test_fmt_num_float_has_three_decimals():
    assert fmt_num(0.5) == "0.500"
    assert fmt_num(0.66666) == "0.667"


def test_fmt_num_integral_float_keeps_three_decimals():
    # report 的计数列因此先 int() 再调用 fmt_num；锁住这个语义，防止有人顺手"优化"掉。
    assert fmt_num(3.0) == "3.000"


def test_fmt_num_non_numeric_falls_back_to_cell():
    assert fmt_num("abc") == "abc"
    assert fmt_num("a|b") == "a\\|b"
