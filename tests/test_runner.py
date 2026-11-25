"""Runner：并发、重试、计时、聚合。全部用假 SUT / 假 scorer，不联网。"""

from __future__ import annotations

import threading
import time
from typing import ClassVar

from evalrunner.models import Answer, CaseOutput, EvalCase, Expected, Score
from evalrunner.provenance import Provenance
from evalrunner.runner import Runner, make_run_id

PROV = Provenance(
    git_sha="c1f712e" + "0" * 33,
    dataset_hash="hash",
    model="deepseek-flash",
    judge_model="glm-5.3-flash",
    temperature=0.0,
    prompt_version="p1",
    sources={"git_sha": "measured"},
)


def case(case_id: str) -> EvalCase:
    return EvalCase(case_id=case_id, input="任意", expected=Expected(keywords=["OOMKilled"]))


class FakeSUT:
    name = "fake"
    params: ClassVar[dict] = {"variant": "v1"}

    def __init__(self, fail_on: set[str] | None = None, delay: float = 0.0):
        self.fail_on = fail_on or set()
        self.delay = delay
        self.calls: list[str] = []
        self.lock = threading.Lock()

    def run_one(self, c: EvalCase) -> CaseOutput:
        with self.lock:
            self.calls.append(c.case_id)
        if self.delay:
            time.sleep(self.delay)
        if c.case_id in self.fail_on:
            raise RuntimeError("boom")
        return CaseOutput(case_id=c.case_id, answer=Answer(text="OOMKilled"), cost_cny=0.01)


class CountingScorer:
    name = "counting"
    version = "v1"
    requires_judge = False
    requires_embedding = False
    params: ClassVar[dict] = {"thr": 0.5}

    def score(self, c, output):
        return Score(case_id=c.case_id, scorer=self.name, version=self.version, value=1.0, passed=True)


class ExplodingScorer:
    name = "exploding"
    version = "v1"
    requires_judge = False
    requires_embedding = False
    params: ClassVar[dict] = {}

    def score(self, c, output):
        raise RuntimeError("scorer down")


def test_processes_all_cases_in_order():
    runner = Runner(FakeSUT(), [CountingScorer()], max_workers=4)
    outcome = runner.run([case(f"c{i}") for i in range(10)], PROV)
    assert [o.case_id for o in outcome.outputs] == [f"c{i}" for i in range(10)]
    assert outcome.record.n_cases == 10


def test_record_carries_provenance_and_params():
    outcome = Runner(FakeSUT(), [CountingScorer()]).run([case("c1")], PROV)
    record = outcome.record
    assert record.git_sha == PROV.git_sha and record.dataset_hash == "hash"
    assert record.model == "deepseek-flash" and record.judge_model == "glm-5.3-flash"
    assert record.temperature == 0.0 and record.prompt_version == "p1"
    assert record.scorer_versions == {"counting": "v1"}
    assert record.scorer_params == {"counting": {"thr": 0.5}}
    assert record.provenance_sources["git_sha"] == "measured"
    assert record.sut_params == {"variant": "v1"}


def test_retry_then_success():
    sut = FakeSUT()
    calls = {"n": 0}
    original = sut.run_one

    def flaky(c):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient")
        return original(c)

    sut.run_one = flaky  # type: ignore[method-assign]
    outcome = Runner(sut, [CountingScorer()], retries=1).run([case("c2")], PROV)
    assert outcome.outputs[0].error is None
    assert outcome.record.n_errors == 0


def test_retry_exhausted_becomes_case_error():
    outcome = Runner(FakeSUT(fail_on={"c1"}), [CountingScorer()], retries=2).run([case("c1")], PROV)
    output = outcome.outputs[0]
    assert output.error and "boom" in output.error
    assert outcome.record.n_errors == 1
    assert outcome.record.totals["n_errors"] == 1.0


def test_wall_clock_latency_filled_when_adapter_returns_none():
    outcome = Runner(FakeSUT(delay=0.02), [CountingScorer()]).run([case("c1")], PROV)
    assert outcome.outputs[0].latency_ms is not None
    assert outcome.outputs[0].latency_ms >= 10


def test_adapter_latency_is_kept_when_present():
    class TimedSUT(FakeSUT):
        def run_one(self, c):
            return CaseOutput(case_id=c.case_id, answer=Answer(), latency_ms=3200.0)

    outcome = Runner(TimedSUT(), [CountingScorer()]).run([case("c1")], PROV)
    assert outcome.outputs[0].latency_ms == 3200.0


def test_scorer_exception_does_not_kill_run():
    outcome = Runner(FakeSUT(), [ExplodingScorer()]).run([case("c1")], PROV)
    score = outcome.scores[0]
    assert score.value is None
    assert "RuntimeError" in score.detail["error"]


def test_failed_counts_only_crashing_scorers():
    outcome = Runner(FakeSUT(), [CountingScorer(), ExplodingScorer()]).run([case("c1")], PROV)
    totals = outcome.record.totals
    assert totals["exploding.failed"] == 1.0
    assert totals["counting.failed"] == 0.0
    assert totals["counting.scored"] == 1.0


def test_failed_case_stays_out_of_scored_and_passed():
    class PartlyBrokenScorer:
        name = "partly_broken"
        version = "v1"
        requires_judge = False
        requires_embedding = False
        params: ClassVar[dict] = {}

        def score(self, c, output):
            if c.case_id == "c1":
                raise RuntimeError("scorer down")
            return Score(case_id=c.case_id, scorer=self.name, version=self.version, value=1.0, passed=True)

    outcome = Runner(FakeSUT(), [PartlyBrokenScorer()]).run([case("c0"), case("c1")], PROV)
    totals = outcome.record.totals
    assert totals["partly_broken.n"] == 2.0
    assert totals["partly_broken.scored"] == 1.0
    assert totals["partly_broken.passed"] == 1.0
    assert totals["partly_broken.failed"] == 1.0
    assert totals["partly_broken.pass_rate"] == 1.0


def test_totals_math():
    class HalfScorer:
        name = "half"
        version = "v1"
        requires_judge = False
        requires_embedding = False
        params: ClassVar[dict] = {}

        def score(self, c, output):
            passed = c.case_id.endswith("0")
            return Score(
                case_id=c.case_id, scorer=self.name, version=self.version, value=1.0 if passed else 0.0, passed=passed
            )

    outcome = Runner(FakeSUT(), [HalfScorer()]).run([case("c0"), case("c1")], PROV)
    totals = outcome.record.totals
    assert totals["half.n"] == 2.0 and totals["half.passed"] == 1.0
    assert totals["half.pass_rate"] == 0.5
    assert totals["half.mean_value"] == 0.5
    assert totals["cost_cny"] == 0.02


def test_concurrency_is_used_but_bounded():
    peak = {"now": 0, "max": 0}
    lock = threading.Lock()

    class SlowSUT(FakeSUT):
        def run_one(self, c):
            with lock:
                peak["now"] += 1
                peak["max"] = max(peak["max"], peak["now"])
            time.sleep(0.05)
            with lock:
                peak["now"] -= 1
            return CaseOutput(case_id=c.case_id, answer=Answer(text="x"))

    Runner(SlowSUT(), [], max_workers=3).run([case(f"c{i}") for i in range(9)], PROV)
    assert 1 < peak["max"] <= 3


def test_single_worker_stays_serial():
    sut = FakeSUT()
    Runner(sut, [], max_workers=1).run([case(f"c{i}") for i in range(3)], PROV)
    assert sut.calls == ["c0", "c1", "c2"]


def test_run_id_contains_sut_and_short_sha():
    run_id = make_run_id("oncall-replay", "c1f712e" + "0" * 33)
    assert "oncall-replay" in run_id and run_id.endswith("c1f712e")
    assert run_id[:4].isdigit()


# -- 批量预取钩子（B.3 第一步）：Runner 先调一次 prepare，再逐条 score -------------------
class PreparableScorer:
    name = "prep"
    version = "v1"
    requires_judge = False
    requires_embedding = True

    def __init__(self):
        self.events: list[str] = []

    def prepare(self, cases, outputs):
        self.events.append(f"prepare:{len(cases)}")

    def score(self, c, output):
        self.events.append(f"score:{c.case_id}")
        return Score(case_id=c.case_id, scorer=self.name, version=self.version, value=1.0, passed=True)


def test_runner_calls_prepare_once_before_any_scoring():
    scorer = PreparableScorer()
    Runner(FakeSUT(), [scorer]).run([case("c0"), case("c1")], PROV)
    assert scorer.events[0] == "prepare:2"
    assert all(event.startswith("score:") for event in scorer.events[1:])
    assert len([e for e in scorer.events if e.startswith("prepare:")]) == 1


def test_runner_leaves_scorers_without_prepare_alone():
    scorer = CountingScorer()
    outcome = Runner(FakeSUT(), [scorer]).run([case("c0")], PROV)
    assert len(outcome.scores) == 1


def test_prepare_failure_does_not_abort_the_run():
    class BrokenPreparable(PreparableScorer):
        def prepare(self, cases, outputs):
            raise RuntimeError("prefetch down")

    outcome = Runner(FakeSUT(), [BrokenPreparable()]).run([case("c0")], PROV)
    assert [s.value for s in outcome.scores] == [1.0]


# -- 打分并发（B.3 第二步）：判分也走线程池，但顺序与串行一致 -------------------------
class SecondScorer:
    name = "second"
    version = "v1"
    requires_judge = False
    requires_embedding = False
    params: ClassVar[dict] = {}

    def score(self, c, output):
        return Score(case_id=c.case_id, scorer=self.name, version=self.version, value=0.5, passed=False)


def test_scoring_uses_concurrency_but_stays_bounded():
    peak = {"now": 0, "max": 0}
    lock = threading.Lock()

    class SlowScorer:
        name = "slow"
        version = "v1"
        requires_judge = True
        requires_embedding = False
        params: ClassVar[dict] = {}

        def score(self, c, output):
            with lock:
                peak["now"] += 1
                peak["max"] = max(peak["max"], peak["now"])
            time.sleep(0.05)
            with lock:
                peak["now"] -= 1
            return Score(case_id=c.case_id, scorer=self.name, version=self.version, value=1.0, passed=True)

    Runner(FakeSUT(), [SlowScorer()], max_workers=3).run([case(f"c{i}") for i in range(9)], PROV)
    assert 1 < peak["max"] <= 3


def test_scoring_single_worker_stays_serial():
    peak = {"now": 0, "max": 0}
    lock = threading.Lock()

    class SlowScorer(SecondScorer):
        def score(self, c, output):
            with lock:
                peak["now"] += 1
                peak["max"] = max(peak["max"], peak["now"])
            time.sleep(0.01)
            with lock:
                peak["now"] -= 1
            return super().score(c, output)

    Runner(FakeSUT(), [SlowScorer()], max_workers=1).run([case(f"c{i}") for i in range(4)], PROV)
    assert peak["max"] == 1


def test_concurrent_scoring_keeps_case_and_scorer_order():
    cases = [case(f"c{i}") for i in range(5)]
    outcome = Runner(FakeSUT(), [CountingScorer(), SecondScorer()], max_workers=4).run(cases, PROV)
    expected = [(c.case_id, name) for c in cases for name in ("counting", "second")]
    assert [(s.case_id, s.scorer) for s in outcome.scores] == expected


def test_exceptions_are_isolated_per_case_under_concurrency():
    class FlakyScorer(SecondScorer):
        def score(self, c, output):
            if c.case_id == "c1":
                raise RuntimeError("judge 崩了")
            return super().score(c, output)

    outcome = Runner(FakeSUT(), [FlakyScorer()], max_workers=4).run([case(f"c{i}") for i in range(4)], PROV)
    by_case = {s.case_id: s for s in outcome.scores}
    assert by_case["c1"].value is None and "judge 崩了" in by_case["c1"].detail["error"]
    assert [by_case[f"c{i}"].value for i in (0, 2, 3)] == [0.5, 0.5, 0.5]


def test_totals_record_phase_timings():
    outcome = Runner(FakeSUT(delay=0.01), [CountingScorer()], max_workers=2).run(
        [case(f"c{i}") for i in range(3)], PROV
    )
    totals = outcome.record.totals
    assert totals["elapsed_sut_s"] > 0
    assert totals["elapsed_score_s"] >= 0
    assert totals["elapsed_sut_s"] + totals["elapsed_score_s"] <= totals["elapsed_s"] + 0.01


class FakeEmbedder:
    """最小 duck-typed embedder：只有 requests 计数器，够 Runner 快照用。"""

    def __init__(self, requests: int = 0) -> None:
        self.requests = requests


class EmbeddingScorer(CountingScorer):
    name = "semantic_sim"
    version = "v2"
    requires_embedding = True

    def __init__(self, *, start_requests: int = 0, per_score: int = 1) -> None:
        self.embedder = FakeEmbedder(start_requests)
        self.per_score = per_score

    def score(self, c, output):
        self.embedder.requests += self.per_score
        return Score(case_id=c.case_id, scorer=self.name, version=self.version, value=0.8, passed=True)


def test_totals_count_embedding_http_requests_as_delta():
    # client 的计数是本进程累计值，totals 只能记这一轮的增量
    scorer = EmbeddingScorer(start_requests=7, per_score=2)
    outcome = Runner(FakeSUT(), [scorer], max_workers=4).run([case(f"c{i}") for i in range(4)], PROV)
    assert outcome.record.totals["embedding_http_requests"] == 8.0


def test_totals_embedding_requests_zero_without_embedding_scorer():
    outcome = Runner(FakeSUT(), [CountingScorer()]).run([case("c1")], PROV)
    assert outcome.record.totals["embedding_http_requests"] == 0.0


def test_totals_embedding_requests_ignores_non_int_counter():
    # 鸭子类型要保守：requests 不是 int 就跳过，别把 None/属性对象加进去
    class WeirdEmbedder:
        requests = "lots"

    class WeirdScorer(CountingScorer):
        embedder = WeirdEmbedder()

    outcome = Runner(FakeSUT(), [WeirdScorer()]).run([case("c1")], PROV)
    assert outcome.record.totals["embedding_http_requests"] == 0.0
