"""keyword_hit 的边界：空输出 / 无关键词 / 部分命中 / 否定句 / 中文标点 / 超长 / 只填 units。"""

from __future__ import annotations

from evalrunner.models import Answer, CaseOutput, EvalCase, Expected
from evalrunner.scorers.keyword import KeywordScorer


def case(keywords, *, case_id="c1", must_abstain=False) -> EvalCase:
    return EvalCase(
        case_id=case_id,
        input="任意输入",
        expected=Expected(keywords=keywords, must_abstain=must_abstain),
    )


def output(text: str = "", *, units=None, case_id="c1") -> CaseOutput:
    return CaseOutput(case_id=case_id, answer=Answer(text=text, units=units or []))


def test_full_hit_scores_one_and_passes():
    score = KeywordScorer().score(case(["OOMKilled", "limits.memory"]), output("根因是 OOMKilled，limits.memory 太小"))
    assert score.value == 1.0
    assert score.passed is True
    assert set(score.detail["hits"]) == {"OOMKilled", "limits.memory"}


def test_partial_hit_still_passes_but_ratio_reflects_it():
    score = KeywordScorer().score(
        case(["OOMKilled", "limits.memory", "Exit Code 137"]), output("根因是 OOMKilled")
    )
    assert score.value == 1 / 3
    assert score.passed is True  # oncall 口径：任意命中
    assert score.detail["hits"] == ["OOMKilled"]


def test_zero_hit_fails():
    score = KeywordScorer().score(case(["OOMKilled"]), output("容器重启了"))
    assert score.value == 0.0
    assert score.passed is False


def test_empty_output_is_zero_not_error():
    score = KeywordScorer().score(case(["OOMKilled"]), output("   "))
    assert score.value == 0.0
    assert score.passed is False
    assert score.detail["reason"] == "empty_output"


def test_no_keywords_is_not_applicable_not_zero():
    # 契约不允许 expected 全空，所以用"只有 doc_urls 的用例"表达"这条没有关键词"
    bare = EvalCase(case_id="c9", input="任意输入", expected=Expected(doc_urls=["https://kubernetes.io/x"]))
    score = KeywordScorer().score(bare, output("有答案"))
    assert score.value is None
    assert score.passed is False
    assert score.detail["reason"] == "no_keywords"


def test_negation_is_pinned_known_false_positive():
    """否定句里的关键词照样命中——这是已知缺陷，不是实现 bug。"""
    score = KeywordScorer().score(case(["重启"]), output("不允许重启，请先确认"))
    assert score.passed is True


def test_chinese_punctuation_does_not_block_hit():
    score = KeywordScorer().score(case(["重启"]), output("容器重启，日志无异常。"))
    assert score.passed is True


def test_very_long_output_does_not_crash_and_still_hits():
    long_text = "无关内容" * 5000 + " 根因是 OOMKilled"
    score = KeywordScorer().score(case(["OOMKilled"]), output(long_text))
    assert score.value == 1.0
    assert score.detail["text_len"] > 20000


def test_falls_back_to_units_when_text_empty():
    score = KeywordScorer().score(case(["OOMKilled"]), output("", units=["容器内存超过 limits.memory，OOMKilled"]))
    assert score.passed is True


def test_deterministic_on_same_input():
    scorer = KeywordScorer()
    c, o = case(["OOMKilled"]), output("OOMKilled")
    assert scorer.score(c, o) == scorer.score(c, o)
