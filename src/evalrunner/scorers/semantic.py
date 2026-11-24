"""semantic_sim：Top-1 结论 vs 期望根因的最大余弦。

必须把未截断的 cos_raw 落进 detail：D5 要扫阈值，不能靠重调 API。
已知缺陷（实测）：否定句 cos(0.8695) 高于真同义改写(0.7057)，任何阈值都救不了。
"""

from __future__ import annotations

import math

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

    def __init__(self, embedder, *, threshold: float = 0.70, max_chars: int = 2000) -> None:
        self.embedder = embedder
        self.threshold = threshold
        self.max_chars = max_chars
        self.params = {"threshold": threshold, "max_chars": max_chars}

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
        before = self.embedder.cache.stats()["hit"]
        requests_before = self.embedder.requests
        vectors = self.embedder.embed_many(truncated)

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
        }
        return Score(
            case_id=case.case_id,
            scorer=self.name,
            version=self.version,
            value=cos_raw,
            passed=cos_raw >= self.threshold,
            detail=detail,
        )

    def _na(self, case: EvalCase, detail: dict) -> Score:
        return Score(
            case_id=case.case_id,
            scorer=self.name,
            version=self.version,
            value=None,
            passed=False,
            detail=detail,
        )
