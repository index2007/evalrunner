"""Runner：并发跑 SUT、并发打分、聚合、装 RunRecord。

两个阶段串行：先拿全部 SUT 输出，再一次批量预取（embedding），最后按 case 并发判分。
打分的并发上限与 SUT 共用 max_workers；缓存与语义预取各自持锁，见 cache.py / scorers/semantic.py。
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from evalrunner.models import Answer, CaseOutput, EvalCase, RunRecord, Score
from evalrunner.protocol import PreparableScorer, Scorer
from evalrunner.provenance import Provenance
from evalrunner.sut import SUTAdapter


@dataclass
class RunOutcome:
    record: RunRecord
    outputs: list[CaseOutput] = field(default_factory=list)
    scores: list[Score] = field(default_factory=list)


def make_run_id(sut_name: str, git_sha: str) -> str:
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return f"{stamp}-{sut_name}-{git_sha[:7]}"


class Runner:
    def __init__(
        self,
        sut: SUTAdapter,
        scorers: Iterable[Scorer],
        *,
        max_workers: int = 4,
        retries: int = 1,
        run_id: str | None = None,
    ) -> None:
        self.sut = sut
        self.scorers = list(scorers)
        self.max_workers = max(1, max_workers)
        self.retries = max(0, retries)
        self.run_id = run_id

    def run(self, cases: list[EvalCase], provenance: Provenance) -> RunOutcome:
        cases = list(cases)
        started = time.perf_counter()
        embed_requests_before = self._embedding_requests()
        sut_started = time.perf_counter()
        outputs = self._execute(cases)
        sut_elapsed = time.perf_counter() - sut_started
        score_started = time.perf_counter()
        scores = self._score(cases, outputs)
        score_elapsed = time.perf_counter() - score_started
        elapsed = time.perf_counter() - started

        record = RunRecord(
            run_id=self.run_id or make_run_id(self.sut.name, provenance.git_sha),
            sut=self.sut.name,
            sut_params=dict(getattr(self.sut, "params", {})),
            git_sha=provenance.git_sha,
            dataset_hash=provenance.dataset_hash,
            model=provenance.model,
            judge_model=provenance.judge_model,
            temperature=provenance.temperature,
            prompt_version=provenance.prompt_version,
            scorer_versions={s.name: s.version for s in self.scorers},
            scorer_params={s.name: dict(getattr(s, "params", {})) for s in self.scorers},
            provenance_sources=dict(provenance.sources),
            n_cases=len(cases),
            n_errors=sum(1 for o in outputs if o.error),
            totals=self._totals(
                outputs,
                scores,
                elapsed,
                sut_elapsed,
                score_elapsed,
                self._embedding_requests() - embed_requests_before,
            ),
            cost_cny=round(sum(o.cost_cny or 0.0 for o in outputs), 6),
        )
        return RunOutcome(record=record, outputs=outputs, scores=scores)

    # -- 执行 ---------------------------------------------------
    def _execute(self, cases: list[EvalCase]) -> list[CaseOutput]:
        if self.max_workers == 1 or len(cases) <= 1:
            return [self._run_one_with_retry(case) for case in cases]
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            return list(pool.map(self._run_one_with_retry, cases))

    def _run_one_with_retry(self, case: EvalCase) -> CaseOutput:
        last: Exception | None = None
        for _ in range(self.retries + 1):
            started = time.perf_counter()
            try:
                output: CaseOutput = self.sut.run_one(case)
            except Exception as exc:  # noqa: BLE001  适配器抛任意异常都要重试；返回 error 字段的不重试；返回 error 字段的不重试（那是 SUT 自己的结果）
                last = exc
                continue
            if output.latency_ms is None:
                output = output.model_copy(update={"latency_ms": (time.perf_counter() - started) * 1000})
            return output
        return CaseOutput(
            case_id=case.case_id,
            answer=Answer(),
            error=f"{type(last).__name__}: {last}",
        )

    # -- 打分 ---------------------------------------------------
    def _prepare(self, cases: list[EvalCase], outputs: list[CaseOutput]) -> None:
        """给支持批量预取的 scorer 一次机会（如整轮只发一次 embedding）。

        失败不中断：逐 case 的 score 会重新尝试，错误各自落到那条 Score 的 detail 里，
        与"没有预取"时的行为一致。
        """
        for scorer in self.scorers:
            if not isinstance(scorer, PreparableScorer):
                continue
            try:
                scorer.prepare(cases, outputs)
            except Exception:  # noqa: BLE001  预取失败要退回逐 case，不能让整轮 run 挂掉
                continue

    def _score(self, cases: list[EvalCase], outputs: list[CaseOutput]) -> list[Score]:
        by_id = {c.case_id: c for c in cases}
        self._prepare(cases, outputs)
        pairs = [(by_id[o.case_id], o) for o in outputs if o.case_id in by_id]
        if self.max_workers == 1 or len(pairs) <= 1:
            rows = [self._score_one(case, output) for case, output in pairs]
        else:
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                rows = list(pool.map(lambda pair: self._score_one(*pair), pairs))
        # 先按 case 收齐、再按 scorer 展开：并发只改墙钟，不改结果顺序
        return [score for row in rows for score in row]

    def _score_one(self, case: EvalCase, output: CaseOutput) -> list[Score]:
        scores: list[Score] = []
        for scorer in self.scorers:
            try:
                scores.append(scorer.score(case, output))
            except Exception as exc:  # noqa: BLE001  单个 scorer 崩了不该毁掉整次运行
                scores.append(
                    Score(
                        case_id=case.case_id,
                        scorer=scorer.name,
                        version=scorer.version,
                        value=None,
                        passed=False,
                        detail={"error": f"{type(exc).__name__}: {exc}"},
                    )
                )
        return scores

    # -- 聚合 ---------------------------------------------------
    def _embedding_requests(self) -> int:
        """所有 embedding client 的累计请求数（含重试，每次 HTTP 各算一次）。

        鸭子类型：只认同时带 ``embedder`` 和 int ``requests`` 的 scorer。
        没有 embedding scorer（``--no-embedding``）时得到 0，那是真实的 0 次请求，不是"没统计"。
        """
        total = 0
        for scorer in self.scorers:
            requests = getattr(getattr(scorer, "embedder", None), "requests", None)
            if isinstance(requests, int):
                total += requests
        return total

    def _totals(
        self,
        outputs: list[CaseOutput],
        scores: list[Score],
        elapsed: float,
        sut_elapsed: float,
        score_elapsed: float,
        embedding_requests: int,
    ) -> dict[str, float]:
        totals: dict[str, float] = {}
        for scorer in self.scorers:
            group = [s for s in scores if s.scorer == scorer.name]
            scored = [s for s in group if s.value is not None]
            passed = sum(1 for s in group if s.passed)
            # 崩掉的 scorer 没有 value，混进 scored 分母会把 pass_rate 算低，所以单列出来
            failed = [s for s in group if s.value is None and "error" in s.detail]
            totals[f"{scorer.name}.n"] = float(len(group))
            totals[f"{scorer.name}.scored"] = float(len(scored))
            totals[f"{scorer.name}.passed"] = float(passed)
            totals[f"{scorer.name}.failed"] = float(len(failed))
            totals[f"{scorer.name}.pass_rate"] = round(passed / len(scored), 4) if scored else 0.0
            values = [s.value for s in scored if s.value is not None]
            totals[f"{scorer.name}.mean_value"] = round(sum(values) / len(values), 4) if values else 0.0
        totals["n_errors"] = float(sum(1 for o in outputs if o.error))
        totals["abstained"] = float(sum(1 for o in outputs if o.answer.abstained))
        totals["cost_cny"] = round(sum(o.cost_cny or 0.0 for o in outputs), 6)
        totals["elapsed_s"] = round(elapsed, 3)
        # 分段计时：并发改造要看得出时间花在 SUT 还是打分上
        totals["elapsed_sut_s"] = round(sut_elapsed, 3)
        totals["elapsed_score_s"] = round(score_elapsed, 3)
        # 整轮 embedding 实际发了多少次 HTTP：报告里能看出批量预取有没有生效
        totals["embedding_http_requests"] = float(embedding_requests)
        return totals
