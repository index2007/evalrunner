"""semantic_sim：阈值、取最大、空输入、否定句缺陷。向量用手算单位向量控制余弦。"""

from __future__ import annotations

import math

import pytest

from evalrunner.cache import JsonlCache
from evalrunner.models import Answer, CaseOutput, EvalCase, Expected
from evalrunner.scorers.semantic import SemanticScorer, cosine


class FakeCache:
    def __init__(self):
        self._hits = 0

    def stats(self):
        return {"hit": self._hits, "miss": 0, "size": 0}


class FakeEmbedder:
    model = "fake-bge"

    def __init__(self, vectors):
        self.vectors = vectors
        self.requests = 0
        self.cache = FakeCache()

    def embed_many(self, texts):
        self.requests += 1
        return [self.vectors[t] for t in texts]


def case(*terms, case_id="c1"):
    return EvalCase(case_id=case_id, input="任意输入", expected=Expected(answer_terms=list(terms)))


def output(text="", units=None, case_id="c1"):
    return CaseOutput(case_id=case_id, answer=Answer(text=text, units=units or []))


def unit(cos_theta: float) -> list[float]:
    return [cos_theta, math.sqrt(max(0.0, 1 - cos_theta**2))]


def test_identical_vectors_score_one_and_pass():
    emb = FakeEmbedder({"答": [1.0, 0.0], "期望": [1.0, 0.0]})
    score = SemanticScorer(emb).score(case("期望"), output("答"))
    assert score.value == pytest.approx(1.0)
    assert score.passed is True
    assert score.detail["cos_raw"] == pytest.approx(1.0)


def test_below_threshold_fails_but_keeps_raw_cosine():
    emb = FakeEmbedder({"答": [1.0, 0.0], "期望": unit(0.6)})
    score = SemanticScorer(emb, threshold=0.7).score(case("期望"), output("答"))
    assert score.passed is False
    assert score.value == pytest.approx(0.6, abs=1e-6)
    assert score.detail["cos_raw"] == pytest.approx(0.6, abs=1e-6)


def test_threshold_is_inclusive():
    emb = FakeEmbedder({"答": [1.0, 0.0], "期望": unit(0.7)})
    assert SemanticScorer(emb, threshold=0.7).score(case("期望"), output("答")).passed is True


def test_picks_best_term_and_records_which_one():
    emb = FakeEmbedder({"答": [1.0, 0.0], "差": unit(0.2), "好": unit(0.9)})
    score = SemanticScorer(emb).score(case("差", "好"), output("答"))
    assert score.value == pytest.approx(0.9, abs=1e-6)
    assert score.detail["best_term"] == "好"


def test_negation_scores_high_pinned_known_defect():
    """实测：否定句余弦 0.8695 > 真同义改写 0.7057。阈值救不了，只能写进局限。"""
    emb = FakeEmbedder({"不允许重启": [1.0, 0.0], "建议重启": unit(0.8695)})
    score = SemanticScorer(emb, threshold=0.7).score(case("建议重启"), output("不允许重启"))
    assert score.passed is True  # 错误地判成一致


def test_empty_output_is_not_applicable():
    emb = FakeEmbedder({})
    score = SemanticScorer(emb).score(case("期望"), output("  "))
    assert score.value is None
    assert score.detail["reason"] == "empty_output"
    assert emb.requests == 0  # 不该为一条空输出发请求


def test_no_answer_terms_is_not_applicable():
    emb = FakeEmbedder({})
    bare = EvalCase(case_id="c2", input="任意", expected=Expected(doc_urls=["https://x"]))
    score = SemanticScorer(emb).score(bare, output("答"))
    assert score.value is None
    assert score.detail["reason"] == "no_answer_terms"


def test_long_text_is_truncated_and_flagged():
    long_term = "长" * 3000
    emb = FakeEmbedder({"答": [1.0, 0.0], long_term[:100]: [1.0, 0.0]})
    score = SemanticScorer(emb, max_chars=100).score(case(long_term), output("答"))
    assert score.detail["truncated"] is True


def test_units_fallback_when_text_empty():
    emb = FakeEmbedder({"OOMKilled 根因": [1.0, 0.0], "期望": [1.0, 0.0]})
    score = SemanticScorer(emb).score(case("期望"), output("", units=["OOMKilled 根因"]))
    assert score.passed is True


def test_cosine_handles_zero_vector_without_crash():
    assert cosine([0.0, 0.0], [1.0, 0.0]) == 0.0
    with pytest.raises(ValueError, match="维度不一致"):
        cosine([1.0], [1.0, 0.0])


def test_scorer_records_no_requests_when_cache_is_used(tmp_dir):
    """真实客户端 + 真实缓存：第二次打分不发请求。"""
    from evalrunner.clients.embed import EmbeddingClient

    cache = JsonlCache(tmp_dir / "embed.jsonl")
    calls = []

    def fake_post(url, payload, headers, timeout):
        calls.append(payload["input"])
        return {"data": [{"index": i, "embedding": [1.0, 0.0]} for i in range(len(payload["input"]))]}

    client = EmbeddingClient(
        api_key="k", base_url="https://example.test/v1", model="m", cache=cache, post=fake_post
    )
    scorer = SemanticScorer(client)
    scorer.score(case("期望"), output("答"))
    scorer.score(case("期望"), output("答"))
    assert len(calls) == 1
    assert client.requests == 1
