"""llm_judge：三档映射、关键词先判不调模型、缓存命中不调模型、失败降级为未判定。"""

from __future__ import annotations

import hashlib

import pytest

from evalrunner.cache import JsonlCache, judge_key
from evalrunner.clients.judge import JudgeClient, JudgeError
from evalrunner.models import Answer, CaseOutput, EvalCase, Expected
from evalrunner.scorers.judge import PROMPT_TEMPLATE, PROMPT_VERSION, JudgeScorer


class FakeClient:
    model = "glm-5.3-flash"
    prompt_version = PROMPT_VERSION

    def __init__(self, verdict="correct", *, error=None):
        self.verdict = verdict
        self.error = error
        self.calls = []

    def judge(self, key, prompt):
        self.calls.append((key, prompt))
        if self.error:
            raise self.error
        return {
            "verdict": self.verdict,
            "reason": "因为…",
            "model": self.model,
            "prompt_version": PROMPT_VERSION,
            "cache_hit": False,
            "usage": {"prompt_tokens": 180, "completion_tokens": 40},
        }


def case(*terms, keywords=(), case_id="c1"):
    return EvalCase(
        case_id=case_id,
        input="任意输入",
        expected=Expected(answer_terms=list(terms), keywords=list(keywords)),
    )


def output(text="", units=None, case_id="c1"):
    return CaseOutput(case_id=case_id, answer=Answer(text=text, units=units or []))


def test_correct_maps_to_one_and_passes():
    client = FakeClient("correct")
    score = JudgeScorer(client, keyword_first=False).score(case("标准根因"), output("候选答案"))
    assert (score.value, score.passed) == (1.0, True)
    assert score.detail["verdict"] == "correct"
    assert score.detail["keyword_prejudged"] is False


@pytest.mark.parametrize("verdict,value", [("partial", 0.5), ("wrong", 0.0)])
def test_partial_and_wrong_map_and_fail(verdict, value):
    client = FakeClient(verdict)
    score = JudgeScorer(client, keyword_first=False).score(case("标准根因"), output("候选答案"))
    assert score.value == value
    assert score.passed is False


def test_keyword_first_skips_model_call():
    client = FakeClient()
    score = JudgeScorer(client).score(case("标准", keywords=["OOMKilled"]), output("根因是 OOMKilled"))
    assert score.passed is True
    assert score.detail["keyword_prejudged"] is True
    assert client.calls == []


def test_keyword_first_can_be_disabled():
    client = FakeClient()
    JudgeScorer(client, keyword_first=False).score(case("标准", keywords=["OOMKilled"]), output("OOMKilled"))
    assert len(client.calls) == 1


def test_judge_error_becomes_not_applicable_not_wrong():
    client = FakeClient(error=JudgeError("HTTP 500"))
    score = JudgeScorer(client, keyword_first=False).score(case("标准"), output("候选"))
    assert score.value is None
    assert score.passed is False
    assert "HTTP 500" in score.detail["error"]


def test_empty_output_is_not_applicable():
    client = FakeClient()
    score = JudgeScorer(client).score(case("标准"), output("   "))
    assert score.value is None
    assert score.detail["reason"] == "empty_output"
    assert client.calls == []


def test_negative_case_is_not_applicable():
    negative = EvalCase(
        case_id="n1", input="今天天气如何", expected=Expected(must_abstain=True, keywords=["天气"])
    )
    client = FakeClient()
    score = JudgeScorer(client).score(negative, output("今天晴"))
    assert score.value is None
    assert score.detail["reason"] == "no_answer_terms"


def test_multi_term_gold_goes_into_one_prompt():
    client = FakeClient()
    JudgeScorer(client, keyword_first=False).score(case("根因A", "根因B"), output("候选"))
    assert len(client.calls) == 1
    prompt = client.calls[0][1]
    assert "- 根因A" in prompt and "- 根因B" in prompt


def test_prompt_version_is_derived_from_template():
    assert PROMPT_VERSION == hashlib.sha256(PROMPT_TEMPLATE.encode("utf-8")).hexdigest()[:12]
    assert len(PROMPT_VERSION) == 12


def test_long_output_is_passed_through_not_truncated():
    """judge 不做截断：截断会改变判定，宁可让模型看到全文（上下文足够）。"""
    client = FakeClient()
    long_text = "长" * 4000
    JudgeScorer(client, keyword_first=False).score(case("标准"), output(long_text))
    assert long_text in client.calls[0][1]
