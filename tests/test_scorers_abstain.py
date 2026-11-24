"""拒答口径（A.6）：must_abstain 只由 abstain_guard 判；三个 scorer 在拒答样本上不适用。"""

from __future__ import annotations

import pytest

from evalrunner.models import Answer, CaseOutput, EvalCase, Expected
from evalrunner.scorers.abstain import AbstainScorer
from evalrunner.scorers.judge import JudgeScorer
from evalrunner.scorers.keyword import KeywordScorer
from evalrunner.scorers.semantic import SemanticScorer


def case(must_abstain: bool, case_id="c1"):
    return EvalCase(
        case_id=case_id,
        input="任意",
        expected=Expected(
            answer_terms=["内存不足导致 Pod 被杀"],
            keywords=["OOMKilled"],
            must_abstain=must_abstain,
        ),
    )


def output(abstained: bool, text="OOMKilled 内存超限") -> CaseOutput:
    return CaseOutput(case_id="c1", answer=Answer(text=text, abstained=abstained))


# -- abstain_guard 自身 ---------------------------------------------------
def test_abstain_passes_when_model_abstained():
    score = AbstainScorer().score(case(True), output(True, text=""))
    assert score.value == 1.0 and score.passed is True
    assert score.detail["must_abstain"] is True


def test_abstain_fails_when_model_answered():
    score = AbstainScorer().score(case(True), output(False))
    assert score.value == 0.0 and score.passed is False
    assert score.detail["abstained"] is False


def test_abstain_not_applicable_on_positive_case():
    score = AbstainScorer().score(case(False), output(False))
    assert score.value is None
    assert score.detail["applicable"] is False


# -- 三个 scorer 在拒答样本上直接不适用 ---------------------------------------------------
def test_keyword_scorer_skips_must_abstain():
    score = KeywordScorer().score(case(True), output(False))
    assert score.value is None and score.passed is False
    assert score.detail["reason"] == "must_abstain"


def test_semantic_scorer_skips_must_abstain_without_calling_embedder():
    class ExplodingEmbedder:
        cache = None

        def embed_many(self, texts):
            raise AssertionError("拒答样本不该调 embedding")

    score = SemanticScorer(ExplodingEmbedder()).score(case(True), output(False))
    assert score.value is None and score.detail["reason"] == "must_abstain"


def test_judge_scorer_skips_must_abstain_without_calling_model():
    class ExplodingClient:
        model = "m"

        def judge(self, key, prompt):
            raise AssertionError("拒答样本不该调 judge")

    score = JudgeScorer(ExplodingClient()).score(case(True), output(False))
    assert score.value is None and score.detail["reason"] == "must_abstain"


# -- 正样本行为不变 ---------------------------------------------------
def test_positive_case_still_scored_normally():
    score = KeywordScorer().score(case(False), output(False))
    assert score.value == pytest.approx(1.0) and score.passed is True


def test_scorer_versions_are_bumped():
    assert KeywordScorer.version == "v2"
    assert SemanticScorer.version == "v2"
    assert JudgeScorer.version == "v2"
    assert AbstainScorer.version == "v1"


# -- P1-1：params 是共享只读映射，任何实例都改不动它 ---------------------------------------------------
@pytest.mark.parametrize("scorer", [KeywordScorer(), AbstainScorer()])
def test_params_mapping_is_readonly(scorer):
    with pytest.raises(TypeError):
        scorer.params["threshold"] = 0.5
    assert dict(scorer.params) == {}
