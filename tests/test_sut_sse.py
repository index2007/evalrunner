"""SSE 适配器：帧解析、字段装配、失败降级、dump 可被 ReplaySUT 吃回去。全部离线。"""

from __future__ import annotations

import json

import pytest

from evalrunner.models import EvalCase, Expected
from evalrunner.sut import ReplaySUT
from evalrunner.sut_http import AskSSESUT, SSEProtocolError, parse_sse, write_replay_dump


def case(case_id="c1", text="Pod 一直重启"):
    return EvalCase(case_id=case_id, input=text, expected=Expected(keywords=["OOMKilled"]))


CARD = {
    "abstained": False,
    "summary": "容器 OOM",
    "causes": [
        {"title": "容器内存超限被 OOMKilled", "confidence": 0.8, "explanation": "limit 设置过低"},
        {"title": "应用内存泄漏", "confidence": 0.5, "explanation": ""},
    ],
    "citations": [{"chunk_id": "c_1", "url": "https://k8s.io/a"}, {"chunk_id": "c_2", "url": "https://k8s.io/b"}],
}

CONTEXT = [
    {"chunk_id": "c_1", "url": "https://k8s.io/a", "score": 0.9},
    {"chunk_id": "c_2", "url": "https://k8s.io/b", "score": 0.8},
]


def sse(*frames) -> list[str]:
    lines: list[str] = []
    for event, data in frames:
        lines.append(f"event: {event}")
        lines.append("data: " + json.dumps(data, ensure_ascii=False))
        lines.append("")
    return lines


def happy_frames(**overrides):
    done = {
        "card": CARD,
        "ttft_ms": 1200,
        "latency_ms": 3900,
        "cost_cny": 0.0078,
        "timings": {"total_ms": 3900.0},
        "report": None,
        "regenerated": False,
        "abstained_at": None,
        "hit_chunk_ids": ["c_1", "c_2", "c_3"],
    }
    done.update(overrides.pop("done", {}))
    return sse(
        ("meta", {"request_id": "rid-1", "plan": {"intent": "diag"}}),
        ("citations", {"citations": [], "context": CONTEXT}),
        ("delta", {"text": "容器因为"}),
        ("delta", {"text": "OOMKilled 被杀"}),
        ("done", done),
        *overrides.pop("extra", []),
    )


def make_sut(lines, *, resolve_hits=False, fetch_url=None, timeout=180.0):
    return AskSSESUT(
        "http://x",
        resolve_hits=resolve_hits,
        timeout=timeout,
        stream=lambda payload: iter(lines),
        fetch_url=fetch_url or (lambda chunk_id: f"https://resolved/{chunk_id}"),
    )


# -- 帧解析 ---------------------------------------------------
def test_parse_sse_ignores_comments_and_retry():
    lines = [": ping - 1\n", "retry: 3000\n", "event: meta\n", 'data: {"a": 1}\n', "\n"]
    frames = list(parse_sse(lines))
    assert [(f.event, f.data) for f in frames] == [("meta", {"a": 1})]


def test_parse_sse_flushes_last_frame_without_blank_line():
    frames = list(parse_sse(["event: done\n", 'data: {"x": 1}\n']))
    assert frames[0].event == "done" and frames[0].data == {"x": 1}


def test_parse_sse_rejects_non_json_payload():
    with pytest.raises(SSEProtocolError):
        list(parse_sse(["event: meta\n", "data: not-json\n", "\n"]))


def test_parse_sse_rejects_non_object_payload():
    with pytest.raises(SSEProtocolError):
        list(parse_sse(["data: [1,2]\n", "\n"]))


# -- 字段装配 ---------------------------------------------------
def test_happy_path_maps_all_fields():
    output = make_sut(happy_frames()).run_one(case())
    assert output.error is None
    assert output.answer.units == ["容器内存超限被 OOMKilled", "应用内存泄漏"]
    # delta 里是整段卡片 JSON，不能直接拼；文本来自 summary + causes
    assert output.answer.text == "容器 OOM\n容器内存超限被 OOMKilled：limit 设置过低\n应用内存泄漏"
    assert output.answer.citations == ["https://k8s.io/a", "https://k8s.io/b"]
    assert output.answer.context_urls == ["https://k8s.io/a", "https://k8s.io/b"]
    assert output.answer.abstained is False
    assert output.latency_ms == 3900 and output.cost_cny == 0.0078
    assert output.ttft_ms is not None and output.ttft_ms >= 0
    assert output.extra["request_id"] == "rid-1"
    assert output.extra["hit_chunk_ids"] == ["c_1", "c_2", "c_3"]


def test_delta_json_is_not_used_as_answer_text():
    card = {"abstained": False, "summary": "真正可读的摘要", "causes": [], "citations": []}
    lines = sse(("delta", {"text": '{"abstained": false, "summary"'}), ("done", {"card": card, "latency_ms": 1}))
    output = make_sut(lines).run_one(case())
    assert output.answer.text == "真正可读的摘要"


def test_no_card_falls_back_to_delta_text():
    lines = sse(("delta", {"text": "只有增量"}), ("done", {"latency_ms": 1000}))
    output = make_sut(lines).run_one(case())
    assert output.answer.text == "只有增量"


def test_abstained_card_maps_flag():
    card = dict(CARD, causes=[], citations=[], abstained=True)
    lines = sse(("done", {"card": card, "latency_ms": 50}))
    output = make_sut(lines).run_one(case())
    assert output.answer.abstained is True
    assert output.answer.units == []


def test_error_frame_sets_error_and_keeps_partial():
    lines = sse(
        ("delta", {"text": "部分答案"}),
        ("error", {"stage": "generate", "message": "LLM timeout"}),
    )
    output = make_sut(lines).run_one(case())
    assert output.error == "generate: LLM timeout"
    assert output.answer.text == "部分答案"


def test_missing_done_is_an_error():
    lines = sse(("meta", {"request_id": "r"}), ("delta", {"text": "x"}))
    output = make_sut(lines).run_one(case())
    assert output.error == "stream ended without done frame"


def test_transport_exception_is_an_error_not_a_crash():
    def boom(payload):
        raise OSError("connection reset")

    sut = AskSSESUT("http://x", stream=boom)
    output = sut.run_one(case())
    assert output.error is not None and "connection reset" in output.error


# -- 召回补全 ---------------------------------------------------
def test_resolve_hits_maps_chunk_ids_to_urls():
    output = make_sut(happy_frames(), resolve_hits=True).run_one(case())
    assert output.answer.retrieved_urls == [
        "https://resolved/c_1",
        "https://resolved/c_2",
        "https://resolved/c_3",
    ]


def test_resolve_hits_skips_failures():
    def fetch(chunk_id):
        if chunk_id == "c_2":
            raise RuntimeError("boom")
        if chunk_id == "c_3":
            return ""
        return "https://ok"

    output = make_sut(happy_frames(), resolve_hits=True, fetch_url=fetch).run_one(case())
    assert output.answer.retrieved_urls == ["https://ok"]


def test_resolve_off_leaves_retrieved_urls_empty():
    output = make_sut(happy_frames()).run_one(case())
    assert output.answer.retrieved_urls == []


# -- dump 可回放 ---------------------------------------------------
def test_dump_roundtrips_through_replay_sut(tmp_dir):
    output = make_sut(happy_frames(), resolve_hits=True).run_one(case("e001"))
    path = tmp_dir / "http_dump.jsonl"
    assert write_replay_dump([output], path, variant="http") == 1

    replay = ReplaySUT(path, variant="http")
    replay_output = replay.run_one(case("e001"))
    assert replay_output.error is None
    assert replay_output.answer.units == output.answer.units
    assert replay_output.answer.citations == output.answer.citations
    assert replay_output.answer.retrieved_urls == output.answer.retrieved_urls
    assert replay_output.answer.context_urls == output.answer.context_urls
    assert replay_output.answer.text == output.answer.text
    assert replay_output.latency_ms == output.latency_ms


def test_dump_rejects_wrong_variant_lookup(tmp_dir):
    output = make_sut(happy_frames()).run_one(case("e001"))
    path = tmp_dir / "http_dump.jsonl"
    write_replay_dump([output], path, variant="http")
    assert ReplaySUT(path, variant="other").run_one(case("e001")).error.startswith("dump 里没有该 case")


def test_default_fetch_url_quotes_chunk_id(monkeypatch):
    from evalrunner import sut_http

    seen: list[str] = []

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b'{"url": "https://k8s.io/a"}'

    def fake_urlopen(url, timeout=None):
        seen.append(url)
        return Resp()

    monkeypatch.setattr(sut_http.urllib.request, "urlopen", fake_urlopen)
    sut = sut_http.AskSSESUT("http://127.0.0.1:8017")
    assert sut._default_fetch_url("../../etc/passwd") == "https://k8s.io/a"
    assert "/v1/sources/..%2F..%2Fetc%2Fpasswd" in seen[0]
