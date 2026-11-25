"""Scorer 协议：假 scorer 能在 5 条 fixture 上跑通，且协议可运行时检查。"""

from __future__ import annotations

import pytest

from evalrunner.models import Answer, CaseOutput, Score
from evalrunner.protocol import Scorer


class FakeKeywordScorer:
    """最小实现：expected.keywords 命中 answer.text 的比例。只为验证协议形状。"""

    name = "keyword_hit"
    version = "v1"
    requires_judge = False
    requires_embedding = False

    def score(self, case, output: CaseOutput) -> Score:
        hits = [k for k in case.expected.keywords if k.lower() in output.answer.text.lower()]
        value = len(hits) / len(case.expected.keywords) if case.expected.keywords else None
        return Score(
            case_id=case.case_id,
            scorer=self.name,
            version=self.version,
            value=value,
            passed=bool(value and value >= 0.5),
            detail={"hits": hits},
        )


class FakeJudgeScorer:
    """requires_judge=True 的占位：验证 Runner 需要 judge client 的分支。"""

    name = "llm_judge"
    version = "v1"
    requires_judge = True
    requires_embedding = False

    def score(self, case, output: CaseOutput) -> Score:
        raise NotImplementedError("D2 实现")


class NotAScorer:
    name = "broken"
    requires_judge = False
    requires_embedding = False


def _output(case_id: str, text: str, units: list[str] | None = None) -> CaseOutput:
    return CaseOutput(case_id=case_id, answer=Answer(units=units or [], text=text))


def test_fake_scorer_satisfies_protocol():
    assert isinstance(FakeKeywordScorer(), Scorer)


def test_object_missing_version_is_not_a_scorer():
    assert not isinstance(NotAScorer(), Scorer)


def test_fixture_dataset_shape(mini_cases):
    assert len(mini_cases) == 5
    assert sum(1 for c in mini_cases if c.expected.must_abstain) == 2
    assert {c.case_id for c in mini_cases} == {f"mini-e00{i}" for i in (1, 2, 3)} | {"mini-n001", "mini-n002"}


def test_scorer_runs_on_all_five_fixtures(mini_cases):
    scorer = FakeKeywordScorer()
    outputs = {c.case_id: _output(c.case_id, c.input) for c in mini_cases}
    scores = [scorer.score(case, outputs[case.case_id]) for case in mini_cases]
    assert len(scores) == 5
    assert all(isinstance(s, Score) for s in scores)
    assert all(s.scorer == "keyword_hit" and s.version == "v1" for s in scores)


def test_scorer_hits_keywords_and_abstain_cases_score_none(mini_cases):
    scorer = FakeKeywordScorer()
    by_id = {c.case_id: c for c in mini_cases}
    hit = scorer.score(by_id["mini-e001"], _output("mini-e001", "根因是 OOMKilled，limits.memory 太小，Exit Code 137"))
    assert hit.value == 1.0 and hit.passed is True
    miss = scorer.score(by_id["mini-e001"], _output("mini-e001", "容器重启了"))
    assert miss.value == 0.0 and miss.passed is False
    abstain = scorer.score(by_id["mini-n001"], _output("mini-n001", "我不知道"))
    assert abstain.value is None and abstain.passed is False


def test_scorer_is_deterministic_on_same_input(mini_cases):
    scorer = FakeKeywordScorer()
    case = mini_cases[0]
    output = _output(case.case_id, "OOMKilled limits.memory Exit Code 137")
    first, second = scorer.score(case, output), scorer.score(case, output)
    assert first == second


def test_judge_scorer_requires_judge_flag():
    assert FakeJudgeScorer().requires_judge is True
    assert FakeKeywordScorer().requires_judge is False
