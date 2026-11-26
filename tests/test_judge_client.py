"""JudgeClient：解析、缓存、重试、参数底线（max_tokens ≥512 是实测出来的）。"""

from __future__ import annotations

import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor

import pytest

from evalrunner.cache import JsonlCache, judge_key
from evalrunner.clients import judge as judge_module
from evalrunner.clients.judge import JudgeClient, JudgeError, parse_verdict

PROMPT = "判断两段根因是否一致"


def make_client(tmp_dir, post, **kwargs):
    return JudgeClient(
        api_key="k",
        base_url="https://example.test/v1",
        model="glm-5.3-flash",
        cache=JsonlCache(tmp_dir / "judge.jsonl"),
        prompt_version="abc123",
        post=post,
        **kwargs,
    )


def reply(content):
    return {"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": 180, "completion_tokens": 40}}


def test_parses_plain_json():
    assert parse_verdict('{"verdict":"correct","reason":"同义"}') == ("correct", "同义")


def test_parses_fenced_json():
    content = '```json\n{"verdict":"partial","reason":"缺主因"}\n```'
    assert parse_verdict(content) == ("partial", "缺主因")


def test_parses_json_with_chatter_around_it():
    assert parse_verdict('好的，结果如下：{"verdict":"wrong","reason":"不同"} 以上') == ("wrong", "不同")


@pytest.mark.parametrize("content", ["", "  ", "我看这两个是一样的", '{"verdict":"same"}', '{"reason":"缺字段"}'])
def test_unparseable_content_raises(content):
    with pytest.raises(JudgeError):
        parse_verdict(content)


def test_first_call_writes_cache_second_returns_hit(tmp_dir):
    calls = []

    def post(url, payload, headers, timeout):
        calls.append(1)
        return reply('{"verdict":"correct","reason":"ok"}')

    client = make_client(tmp_dir, post)
    key = judge_key("glm-5.3-flash", "abc123", "v1", "gold", "cand")
    first = client.judge(key, PROMPT)
    second = client.judge(key, PROMPT)
    assert first["cache_hit"] is False
    assert second["cache_hit"] is True
    assert len(calls) == 1
    assert second["verdict"] == "correct"


def test_cache_entry_keeps_plaintext_metadata(tmp_dir):
    client = make_client(tmp_dir, lambda *a: reply('{"verdict":"partial","reason":"x"}'))
    key = judge_key("glm-5.3-flash", "abc123", "v1", "g", "c")
    client.judge(key, PROMPT)
    entry = JsonlCache(tmp_dir / "judge.jsonl").get(key)
    assert entry["model"] == "glm-5.3-flash"
    assert entry["prompt_version"] == "abc123"
    assert entry["scorer_version"] == "v1"


def test_invalid_json_retries_once_then_succeeds(tmp_dir):
    contents = iter(["", '{"verdict":"wrong","reason":"r"}'])
    client = make_client(tmp_dir, lambda *a: reply(next(contents)))
    result = client.judge("k1", PROMPT)
    assert result["verdict"] == "wrong"
    assert client.requests == 2


def test_invalid_json_twice_raises(tmp_dir):
    client = make_client(tmp_dir, lambda *a: reply(""))
    with pytest.raises(JudgeError, match="空内容"):
        client.judge("k2", PROMPT)


def test_429_is_retried(tmp_dir, monkeypatch):
    monkeypatch.setattr(judge_module.time, "sleep", lambda _: None)
    attempts = []

    def post(url, payload, headers, timeout):
        attempts.append(1)
        raise urllib.error.HTTPError(url, 429, "rate limited", {}, None)  # type: ignore[arg-type]

    with pytest.raises(JudgeError, match="429"):
        make_client(tmp_dir, post, max_attempts=2).judge("k3", PROMPT)
    assert len(attempts) == 2


def test_4xx_is_not_retried(tmp_dir):
    attempts = []

    def post(url, payload, headers, timeout):
        attempts.append(1)
        raise urllib.error.HTTPError(url, 400, "bad", {}, None)  # type: ignore[arg-type]

    with pytest.raises(JudgeError, match="不重试"):
        make_client(tmp_dir, post).judge("k4", PROMPT)
    assert len(attempts) == 1


def test_request_payload_respects_measured_constraints(tmp_dir):
    captured = {}

    def post(url, payload, headers, timeout):
        captured.update(payload)
        return reply('{"verdict":"correct","reason":"r"}')

    make_client(tmp_dir, post).judge("k5", PROMPT)
    assert captured["max_tokens"] >= 512
    assert captured["reasoning_effort"] == "low"
    assert captured["temperature"] == 0
    assert captured["response_format"] == {"type": "json_object"}


def test_small_max_tokens_is_rejected_at_construction(tmp_dir):
    with pytest.raises(ValueError, match="必须 ≥512"):
        make_client(tmp_dir, lambda *a: reply("{}"), max_tokens=128)


def test_429_backoff_honours_retry_after_then_grows(tmp_dir, monkeypatch):
    delays: list[float] = []
    monkeypatch.setattr(judge_module.time, "sleep", lambda seconds: delays.append(seconds))
    attempts = []

    def post(url, payload, headers, timeout):
        attempts.append(1)
        if len(attempts) == 1:
            raise urllib.error.HTTPError(url, 429, "rate limited", {"Retry-After": "2"}, None)  # type: ignore[arg-type]
        if len(attempts) == 2:
            raise urllib.error.HTTPError(url, 429, "rate limited", {}, None)  # type: ignore[arg-type]
        return reply('{"verdict":"correct","reason":"ok"}')

    result = make_client(tmp_dir, post, max_attempts=3).judge("k6", PROMPT)
    assert result["verdict"] == "correct"
    assert len(attempts) == 3
    assert delays[0] == pytest.approx(2.0)  # 服务端给了 Retry-After 就听它的
    assert 1.0 <= delays[1] <= 1.3  # 没给就指数退避（1s + ≤25% 抖动）


def test_requests_counter_and_cache_are_exact_under_concurrency(tmp_dir):
    def post(url, payload, headers, timeout):
        time.sleep(0.02)
        return reply('{"verdict":"correct","reason":"r"}')

    client = make_client(tmp_dir, post)
    keys = [f"kc{i}" for i in range(8)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda key: client.judge(key, PROMPT), keys))
    assert all(result["verdict"] == "correct" for result in results)
    assert client.requests == 8
    assert client.cache.size == 8
    assert JsonlCache(tmp_dir / "judge.jsonl").size == 8


def test_backoff_caps_retry_after_by_failing_fast(tmp_dir, monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr(judge_module.time, "sleep", lambda seconds: slept.append(seconds))
    client = make_client(tmp_dir, lambda *a, **k: reply('{"verdict":"correct","reason":"r"}'))

    client._backoff(0, 5.0)
    assert slept == [5.0]

    with pytest.raises(judge_module.JudgeTransient, match="超过上限"):
        client._backoff(0, 86400.0)
    assert slept == [5.0]  # 超限那次没有睡
