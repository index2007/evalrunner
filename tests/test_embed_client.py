"""EmbeddingClient：批量、缓存、去重、4xx 不重试、5xx 重试、跨实例复用缓存。"""

from __future__ import annotations

import urllib.error

import pytest

from evalrunner.cache import JsonlCache
from evalrunner.clients import embed as embed_module
from evalrunner.clients.embed import EmbeddingClient, EmbeddingError


def make_client(tmp_dir, post, **kwargs):
    return EmbeddingClient(
        api_key="test-key",
        base_url="https://example.test/v1/",
        model="BAAI/bge-m3",
        cache=JsonlCache(tmp_dir / "embed.jsonl"),
        post=post,
        **kwargs,
    )


def ok_post(calls):
    def post(url, payload, headers, timeout):
        calls.append(list(payload["input"]))
        return {"data": [{"index": i, "embedding": [float(i), 1.0]} for i in range(len(payload["input"]))]}

    return post


def test_batches_and_orders_result(tmp_dir):
    calls = []
    client = make_client(tmp_dir, ok_post(calls), batch_size=2)
    vectors = client.embed_many(["a", "b", "c"])
    assert [len(c) for c in calls] == [2, 1]
    assert vectors == [[0.0, 1.0], [1.0, 1.0], [0.0, 1.0]]  # 每批 index 从 0 起
    assert client.requests == 2


def test_second_call_is_fully_cached(tmp_dir):
    calls = []
    client = make_client(tmp_dir, ok_post(calls))
    client.embed_many(["a", "b"])
    client.embed_many(["a", "b"])
    assert len(calls) == 1
    assert client.cache.stats()["hit"] == 2


def test_cache_survives_new_client_instance(tmp_dir):
    calls = []
    make_client(tmp_dir, ok_post(calls)).embed_many(["a"])
    client2 = make_client(tmp_dir, ok_post(calls))
    client2.embed_many(["a"])
    assert len(calls) == 1  # 第二个实例直接命中落盘缓存


def test_duplicate_texts_in_one_call_are_embedded_once(tmp_dir):
    calls = []
    client = make_client(tmp_dir, ok_post(calls))
    client.embed_many(["a", "a", "a"])
    assert calls == [["a"]]


def test_model_change_misses_cache(tmp_dir):
    calls = []
    make_client(tmp_dir, ok_post(calls)).embed_many(["a"])
    other = EmbeddingClient(
        api_key="k",
        base_url="https://example.test/v1",
        model="other-model",
        cache=JsonlCache(tmp_dir / "embed.jsonl"),
        post=ok_post(calls),
    )
    other.embed_many(["a"])
    assert len(calls) == 2


def test_4xx_fails_fast_without_retry(tmp_dir):
    attempts = []

    def post(url, payload, headers, timeout):
        attempts.append(1)
        raise urllib.error.HTTPError(url, 401, "unauthorized", {}, None)  # type: ignore[arg-type]

    with pytest.raises(EmbeddingError, match="不重试"):
        make_client(tmp_dir, post).embed_many(["a"])
    assert len(attempts) == 1


def test_5xx_retries_then_raises(tmp_dir, monkeypatch):
    monkeypatch.setattr(embed_module.time, "sleep", lambda _: None)
    attempts = []

    def post(url, payload, headers, timeout):
        attempts.append(1)
        raise urllib.error.HTTPError(url, 503, "busy", {}, None)  # type: ignore[arg-type]

    with pytest.raises(EmbeddingError, match="503"):
        make_client(tmp_dir, post, max_attempts=3).embed_many(["a"])
    assert len(attempts) == 3


def test_5xx_then_success_is_accepted(tmp_dir, monkeypatch):
    monkeypatch.setattr(embed_module.time, "sleep", lambda _: None)
    calls = []

    def post(url, payload, headers, timeout):
        if not calls:
            calls.append(1)
            raise urllib.error.HTTPError(url, 500, "boom", {}, None)  # type: ignore[arg-type]
        return {"data": [{"index": 0, "embedding": [1.0]}]}

    assert make_client(tmp_dir, post).embed_many(["a"]) == [[1.0]]


def test_count_mismatch_is_fatal(tmp_dir):
    def post(url, payload, headers, timeout):
        return {"data": []}

    with pytest.raises(EmbeddingError, match="条数不匹配"):
        make_client(tmp_dir, post).embed_many(["a", "b"])


def test_empty_input_returns_empty_without_request(tmp_dir):
    calls = []
    client = make_client(tmp_dir, ok_post(calls))
    assert client.embed_many([]) == []
    assert calls == []


def test_rejects_out_of_range_index(tmp_dir):
    def post(url, payload, headers, timeout):
        return {"data": [{"index": 5, "embedding": [1.0]}]}

    with pytest.raises(EmbeddingError, match="非法 index"):
        make_client(tmp_dir, post).embed_many(["a"])


def test_rejects_non_int_index(tmp_dir):
    def post(url, payload, headers, timeout):
        return {"data": [{"index": "0", "embedding": [1.0]}]}

    with pytest.raises(EmbeddingError, match="非法 index"):
        make_client(tmp_dir, post).embed_many(["a"])


def test_requests_counter_is_thread_safe(tmp_dir):
    import time as time_module
    from concurrent.futures import ThreadPoolExecutor

    def post(url, payload, headers, timeout):
        time_module.sleep(0.02)
        return {"data": [{"index": 0, "embedding": [1.0]}]}

    client = make_client(tmp_dir, post)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda i: client.embed_many([f"text-{i}"]), range(8)))
    assert client.requests == 8
