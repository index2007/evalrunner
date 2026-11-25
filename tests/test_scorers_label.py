"""label_exact：类别精确命中、拒答不适用、缺 decision 算错、参数只读。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path("src")))

from evalrunner.models import Answer, CaseOutput, EvalCase, Expected  # noqa: E402
from evalrunner.scorers.label import LabelExactScorer  # noqa: E402


def case(case_id: str = "t1", *, gold: str | None = "INFRA", abstain: bool = False) -> EvalCase:
    keywords = [gold] if gold else []
    return EvalCase(
        case_id=case_id,
        input="工单原文",
        expected=Expected(keywords=keywords, answer_terms=["基础设施"] if not keywords else [], must_abstain=abstain),
    )


def output(decision: dict | None = None, *, abstained: bool = False, error: str | None = None) -> CaseOutput:
    extra = {} if decision is None else {"decision": decision}
    return CaseOutput(
        case_id="t1",
        answer=Answer(units=["基础设施与网络：证书过期"], abstained=abstained),
        error=error,
        extra=extra,
    )


def test_hit_gives_one_and_passes():
    score = LabelExactScorer().score(case(), output({"category": "INFRA", "priority": "P2"}))
    assert score.value == 1.0 and score.passed is True
    assert score.detail["gold"] == "INFRA" and score.detail["predicted"] == "INFRA"
    assert score.detail["priority"] == "P2" and score.detail["needs_human"] is None


def test_miss_gives_zero_and_fails():
    score = LabelExactScorer().score(case(), output({"category": "APP", "priority": "P1", "needs_human": True}))
    assert score.value == 0.0 and score.passed is False
    assert score.detail["predicted"] == "APP"


def test_must_abstain_is_not_applicable():
    score = LabelExactScorer().score(case(abstain=True, gold=None), output(abstained=True))
    assert score.value is None and score.passed is False
    assert score.detail == {"applicable": False, "reason": "must_abstain"}


def test_empty_gold_is_not_applicable():
    score = LabelExactScorer().score(case(gold=None), output({"category": "INFRA"}))
    assert score.value is None
    assert score.detail["reason"] == "no_gold_label"


def test_missing_decision_counts_as_failure_not_na():
    # SUT 崩掉/被规则门拦下时不能算"不适用"，否则分母变小、pass_rate 反而好看
    score = LabelExactScorer().score(case(), output(error="boom"))
    assert score.value == 0.0 and score.passed is False
    assert score.detail["reason"] == "no_decision"
    assert score.detail["output_error"] == "boom"


def test_params_readonly_and_version():
    scorer = LabelExactScorer()
    assert scorer.version == "v1"
    assert dict(scorer.params) == {}
    with pytest.raises(TypeError):
        scorer.params["x"] = 1  # type: ignore[index]
    json.dumps(dict(scorer.params))  # Runner 落库时先 dict()，可序列化
