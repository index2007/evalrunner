"""semantic_sim：Top-1 结论 vs 期望根因的最大余弦。

必须把未截断的 cos_raw 落进 detail：D5 要扫阈值，不能靠重调 API。
已知缺陷（实测）：否定句 cos(0.8695) 高于真同义改写(0.7057)，任何阈值都救不了。
"""

from __future__ import annotations

import math
import threading

from evalrunner.defaults import DEFAULT_THRESHOLD
from evalrunner.models import CaseOutput, EvalCase, Score
from evalrunner.scorers import answer_top1


def cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"向量维度不一致：{len(a)} vs {len(b)}")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    if norm == 0:
        return 0.0
    return dot / norm


class SemanticScorer:
    name = "semantic_sim"
    version = "v2"
    requires_judge = False
    requires_embedding = True

    def __init__(self, embedder, *, threshold: float = DEFAULT_THRESHOLD, max_chars: int = 2000) -> None:
        self.embedder = embedder
        self.threshold = threshold
        self.max_chars = max_chars
        self.params = {"threshold": threshold, "max_chars": max_chars}
        # 批量预取的文本 → 向量；键是截断后的文本，与缓存键同粒度
        self._prefetched: dict[str, list[float]] = {}
        # 预取失败时的兜底路径会被多个判分线程同时走到，锁 + 二次检查保证同一文本只发一次
        self._fetch_lock = threading.Lock()

    def prepare(self, cases: list[EvalCase], outputs: list[CaseOutput]) -> None:
        """整轮一次发完所有待 embed 文本：37 条 case 从 37 次请求降到 5 次（按 16 分块）。

        只收"真会被打分"的文本，重复文本去重；失败时清空预取，让逐 case 路径各自重试并记录错误。
        """
        self._prefetched = {}
        by_id = {o.case_id: o for o in outputs}
        texts: dict[str, None] = {}  # 兼作有序去重集合
        for case in cases:
            truncated = self._truncated_texts(case, by_id.get(case.case_id))
            for text in truncated or []:
                texts[text] = None
        if not texts:
            return
        try:
            vectors = self.embedder.embed_many(list(texts))
        except Exception:  # noqa: BLE001  预取失败退回逐 case 重试，错误各自落到 Score.detail
            return
        self._prefetched = dict(zip(texts, vectors, strict=True))

    def score(self, case: EvalCase, output: CaseOutput) -> Score:
        if case.expected.must_abstain:
            return self._na(case, {"applicable": False, "reason": "must_abstain"})
        terms = [t.strip() for t in case.expected.answer_terms if t.strip()]
        if not terms:
            return self._na(case, {"reason": "no_answer_terms"})
        candidate = answer_top1(output)
        if not candidate.strip():
            return self._na(case, {"reason": "empty_output"})

        texts = [candidate, *terms]
        truncated = [t[: self.max_chars] for t in texts]
        used_prefetch = all(text in self._prefetched for text in truncated)
        before = self.embedder.cache.stats()["hit"]
        requests_before = self.embedder.requests
        vectors = self._vectors(truncated)

        similarities = [cosine(vectors[0], vectors[i]) for i in range(1, len(vectors))]
        best = max(range(len(similarities)), key=lambda i: similarities[i])
        cos_raw = similarities[best]
        detail = {
            "cos_raw": cos_raw,
            "best_term": terms[best],
            "threshold": self.threshold,
            "model": self.embedder.model,
            "cache_hits": self.embedder.cache.stats()["hit"] - before,
            "embed_requests": self.embedder.requests - requests_before,
            "truncated": any(len(t) > self.max_chars for t in texts),
            "prefetched": used_prefetch,
        }
        return Score(
            case_id=case.case_id,
            scorer=self.name,
            version=self.version,
            value=cos_raw,
            passed=cos_raw >= self.threshold,
            detail=detail,
        )

    def _truncated_texts(self, case: EvalCase, output: CaseOutput | None) -> list[str] | None:
        """这条 case 会被打分的文本；不适用（拒答/无 answer_terms/空输出）返回 None。"""
        if case.expected.must_abstain or output is None:
            return None
        terms = [t.strip() for t in case.expected.answer_terms if t.strip()]
        if not terms:
            return None
        candidate = answer_top1(output)
        if not candidate.strip():
            return None
        return [text[: self.max_chars] for text in [candidate, *terms]]

    def _vectors(self, truncated: list[str]) -> list[list[float]]:
        """优先用预取；缺的文本才发请求（预取失败或未预取时的兜底路径）。

        并发下同一批文本可能被多个线程同时发现"缺失"，所以进锁后要再查一次。
        """
        if any(text not in self._prefetched for text in truncated):
            with self._fetch_lock:
                missing = [text for text in truncated if text not in self._prefetched]
                if missing:
                    fetched = self.embedder.embed_many(missing)
                    self._prefetched.update(dict(zip(missing, fetched, strict=True)))
        return [self._prefetched[text] for text in truncated]

    def _na(self, case: EvalCase, detail: dict) -> Score:
        return Score(
            case_id=case.case_id,
            scorer=self.name,
            version=self.version,
            value=None,
            passed=False,
            detail=detail,
        )
