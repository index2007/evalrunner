"""semantic_sim：阈值、取最大、空输入、否定句缺陷。向量用手算单位向量控制余弦。"""

from __future__ import annotations

import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor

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
        self.batches: list[list[str]] = []
        self.cache = FakeCache()

    def embed_many(self, texts):
        self.requests += 1
        self.batches.append(list(texts))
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

    client = EmbeddingClient(api_key="k", base_url="https://example.test/v1", model="m", cache=cache, post=fake_post)
    scorer = SemanticScorer(client)
    scorer.score(case("期望"), output("答"))
    scorer.score(case("期望"), output("答"))
    assert len(calls) == 1
    assert client.requests == 1


# -- 跨 case 批量预取（B.3 第一步）：一次 embed_many 覆盖全部文本 -------------------------
def test_prepare_prefetches_every_text_in_one_call():
    emb = FakeEmbedder({"答": [1.0, 0.0], "期望": [1.0, 0.0]})
    scorer = SemanticScorer(emb)
    cases = [case("期望", case_id="c1"), case("期望", case_id="c2")]
    outputs = [output("答", case_id="c1"), output("答", case_id="c2")]

    scorer.prepare(cases, outputs)
    assert emb.requests == 1

    first = scorer.score(cases[0], outputs[0])
    second = scorer.score(cases[1], outputs[1])
    assert emb.requests == 1, "预取过的文本不该再单独发请求"
    assert first.value == pytest.approx(1.0)
    assert second.value == pytest.approx(1.0)
    assert first.detail["prefetched"] is True


def test_prepare_dedupes_repeated_texts():
    emb = FakeEmbedder({"答": [1.0, 0.0], "期望": [1.0, 0.0]})
    scorer = SemanticScorer(emb)
    cases = [case("期望", case_id="c1"), case("期望", case_id="c2"), case("期望", case_id="c3")]
    outputs = [output("答", case_id=f"c{i}") for i in (1, 2, 3)]

    scorer.prepare(cases, outputs)
    assert emb.batches == [["答", "期望"]]


def test_prepare_skips_cases_that_would_not_be_scored():
    emb = FakeEmbedder({"答": [1.0, 0.0]})
    scorer = SemanticScorer(emb)
    abstain = EvalCase(case_id="n1", input="任意", expected=Expected(must_abstain=True))
    bare = EvalCase(case_id="n2", input="任意", expected=Expected(doc_urls=["https://x"]))
    cases = [case("期望", case_id="c1"), abstain, bare]
    outputs = [output("答", case_id="c1"), output("答", case_id="n1"), output("答", case_id="n2")]

    scorer.prepare(cases, outputs)
    # 只有 c1 的候选与 answer_term 进预取；abstain、无 answer_terms 的用例跳过
    assert emb.batches == [["答", "期望"]]


def test_prepare_failure_falls_back_to_per_case_calls():
    class BrokenEmbedder(FakeEmbedder):
        def embed_many(self, texts):
            self.requests += 1
            raise RuntimeError("batch down")

    emb = BrokenEmbedder({"答": [1.0, 0.0], "期望": [1.0, 0.0]})
    scorer = SemanticScorer(emb)
    cases = [case("期望", case_id="c1")]
    outputs = [output("答", case_id="c1")]

    scorer.prepare(cases, outputs)  # 不抛：批量失败留给逐 case 记录
    with pytest.raises(RuntimeError, match="batch down"):
        scorer.score(cases[0], outputs[0])


def test_fallback_fetch_is_single_flight_across_threads():
    """预取失败后 8 个线程同时打分，同一批文本只应该发一次请求（锁 + 二次检查）。"""

    class SlowEmbedder(FakeEmbedder):
        def __init__(self, vectors):
            super().__init__(vectors)
            self.lock = threading.Lock()

        def embed_many(self, texts):
            with self.lock:
                self.requests += 1
                self.batches.append(list(texts))
            time.sleep(0.02)
            return [self.vectors[t] for t in texts]

    emb = SlowEmbedder({"答": [1.0, 0.0], "期望": [1.0, 0.0]})
    scorer = SemanticScorer(emb)
    cases = [case("期望", case_id=f"c{i}") for i in range(8)]
    outputs = [output("答", case_id=f"c{i}") for i in range(8)]

    with ThreadPoolExecutor(max_workers=8) as pool:
        scores = list(pool.map(lambda pair: scorer.score(*pair), zip(cases, outputs, strict=False)))

    assert all(s.value == pytest.approx(1.0) for s in scores)
    assert emb.requests == 1
