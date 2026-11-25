"""标准化与关键词匹配的边界。规则变更前先看这些断言为什么存在。

最后两条（gold 自命中、否定句误命中）是"钉住现状"的回归：它们不是理想行为，
而是当前口径的实测下限，改了标准化它们会先红。
"""

from __future__ import annotations

import pytest

from evalrunner import dataset
from evalrunner.text import keyword_hits, keyword_ratio, normalize


def test_nfkc_folds_fullwidth_letters_and_digits():
    assert normalize("ＬｉｖｅｎｅｓｓＰｒｏｂｅ １３７") == "livenessprobe 137"


def test_fullwidth_brackets_and_bars_become_separators():
    # 括号/竖线都是标点或符号：折成空格后再被首尾 strip，所以不会留下字符
    assert normalize("（livenessProbe）") == "livenessprobe"
    assert normalize("a｜b") == "a b"


def test_nfkc_fullwidth_symbols_are_separated_not_glued():
    # 折成空格而不是删除：避免 "ab.c" → "abc" 造出新的子串
    assert normalize("limits.memory") == "limits memory"
    assert normalize("limits.memory") != normalize("limitsmemory")


def test_ascii_lowercased_chinese_untouched():
    assert normalize("OOMKilled") == "oomkilled"
    assert normalize("容器重启") == "容器重启"


def test_whitespace_collapsed_including_ideographic_space():
    assert normalize("a\n\t b\u3000c") == "a b c"


def test_chinese_punctuation_becomes_space():
    assert normalize("重启，日志无异常。") == "重启 日志无异常"


def test_underscore_separated_config_name_matches_space_form():
    text = "事务等待行锁超过 innodb_lock_wait_timeout 而超时"
    assert keyword_hits(["lock wait timeout"], text) == ["lock wait timeout"]


def test_colon_between_words_does_not_block_match():
    assert keyword_hits(["Exit Code 137"], "Reason: OOMKilled, Exit Code: 137") == ["Exit Code 137"]


def test_keyword_hits_preserves_input_order_and_dedupes_normalized():
    text = "OOMKilled，limits.memory 太小"
    assert keyword_hits(["limits.memory", "OOMKilled", "oomkilled"], text) == [
        "limits.memory",
        "OOMKilled",
    ]


def test_blank_keywords_are_ignored():
    assert keyword_hits(["", "   ", "，"], "任意文本") == []
    assert keyword_ratio(["", "  "], "任意文本") is None


def test_keyword_ratio_partial_hit():
    assert keyword_ratio(["OOMKilled", "limits.memory", "Exit Code 137"], "根因是 OOMKilled") == pytest.approx(1 / 3)


def test_empty_text_scores_zero_not_none():
    assert keyword_hits(["OOMKilled"], "   ") == []
    assert keyword_ratio(["OOMKilled"], "   ") == 0.0


def test_negation_still_hits_keyword_pinned_limitation():
    """关键词匹配无法区分否定：这是已知缺陷，钉住它，防止有人以为改标准化能修。"""
    assert keyword_hits(["重启"], "不允许重启") == ["重启"]
    assert keyword_ratio(["重启"], "不允许重启") == 1.0


def test_gold_answers_self_hit_rate_is_at_least_36_of_40(repo_root):
    """oncall 的 keywords 是给模型输出调的，不是给 gold 调的：实测 36/40。

    这条断言只设下限——标准化变好可以过，变差会红。
    """
    cases = [
        c for c in dataset.load_cases(repo_root / "datasets" / "oncall_cases.jsonl") if not c.expected.must_abstain
    ]
    hits = sum(1 for c in cases if keyword_hits(c.expected.keywords, c.expected.answer_terms[0]))
    assert hits >= 36, f"gold 自命中退化到 {hits}/{len(cases)}"


def test_hit_uses_original_keyword_text_not_normalized(repo_root):
    """detail 里要能看出命中的是哪个原词，不能把 normalize 后的串写回去。"""
    case = next(
        c
        for c in dataset.load_cases(repo_root / "datasets" / "oncall_cases.jsonl")
        if any(k.lower() != k for k in c.expected.keywords)
    )
    hits = keyword_hits(case.expected.keywords, case.expected.answer_terms[0])
    assert all(h in case.expected.keywords for h in hits)
