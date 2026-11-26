"""HTTP 适配器：/v1/ask 的 SSE 流式诊断 → Answer。

为什么走 SSE 而不是 /v1/diagnose：diagnose 只回验后的 citations，召回池拿不到；
SSE 的 citations 帧给 context（含 url），done 帧给 hit_chunk_ids。池级 recall 要 URL，
还得逐条查 /v1/sources（`resolve_hits=True`），默认关闭，因为 50 条 case 就是上千次请求。

帧契约（oncall app/core/streaming.py）：
  meta      {"plan": {...}, "request_id": "..."}
  citations {"citations": [...], "context": [{chunk_id,url,score,...}]}
  delta     {"text": "..."}        可 0..N 帧
  done      {"card": {...}, "ttft_ms", "latency_ms", "cost_cny", "timings",
             "report", "regenerated", "abstained_at", "hit_chunk_ids": [...]}
  error     {"stage": "...", "message": "..."}   可替代 done，也可能中途出现
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evalrunner.models import Answer, CaseOutput, EvalCase


class SSEProtocolError(RuntimeError):
    """帧不是合法 JSON、或流里出现无法解析的行。"""


@dataclass(frozen=True)
class SSEEvent:
    event: str
    data: dict[str, Any]


def parse_sse(lines: Iterable[str]) -> Iterator[SSEEvent]:
    """按 SSE 规范拼帧：空行分隔，`:` 开头是注释（sse-starlette 的心跳），`retry:` 忽略。"""
    event = "message"
    data_lines: list[str] = []
    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line:
            if data_lines:
                yield _frame(event, data_lines)
            event, data_lines = "message", []
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if field == "event":
            event = value
        elif field == "data":
            data_lines.append(value)
        # id / retry 对本次适配没有意义，忽略
    if data_lines:  # 流末尾没有空行时也要把最后一帧吐出来
        yield _frame(event, data_lines)


def _frame(event: str, data_lines: list[str]) -> SSEEvent:
    raw = "\n".join(data_lines)
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SSEProtocolError(f"帧 data 不是 JSON（event={event}）：{raw[:120]!r}") from exc
    if not isinstance(payload, dict):
        raise SSEProtocolError(f"帧 data 不是对象（event={event}）：{type(payload).__name__}")
    return SSEEvent(event=event, data=payload)


def _default_stream(url: str, payload: dict[str, Any], timeout: float) -> Iterator[str]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        status = getattr(response, "status", 200)
        if status != 200:
            raise SSEProtocolError(f"HTTP {status}: {response.read(200)!r}")
        for raw in response:
            yield raw.decode("utf-8", "replace")


class AskSSESUT:
    name = "oncall-ask-sse"
    params: dict[str, Any]

    def __init__(
        self,
        base_url: str,
        *,
        top_n: int | None = None,
        resolve_hits: bool = False,
        timeout: float = 180.0,
        stream: Callable[[dict], Iterable[str]] | None = None,
        fetch_url: Callable[[str], str] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.top_n = top_n
        self.resolve_hits = resolve_hits
        self.timeout = timeout
        self._stream = stream or (lambda payload: _default_stream(self._url("/v1/ask"), payload, timeout))
        self._fetch_url = fetch_url or self._default_fetch_url
        self.params = {"base_url": self.base_url, "top_n": top_n, "resolve_hits": resolve_hits}

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def _default_fetch_url(self, chunk_id: str) -> str:
        quoted = urllib.parse.quote(str(chunk_id), safe="")
        with urllib.request.urlopen(self._url(f"/v1/sources/{quoted}"), timeout=self.timeout) as resp:
            return str(json.load(resp).get("url") or "")

    def run_one(self, case: EvalCase) -> CaseOutput:
        payload: dict[str, Any] = {"query": case.input, "stream": True}
        if self.top_n is not None:
            payload["top_n"] = self.top_n

        started = time.perf_counter()
        ttft_ms: float | None = None
        deltas: list[str] = []
        meta: dict[str, Any] = {}
        context: list[dict] = []
        done: dict[str, Any] | None = None
        error: str | None = None

        try:
            for frame in parse_sse(self._stream(payload)):
                if frame.event == "delta":
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - started) * 1000
                    deltas.append(str(frame.data.get("text") or ""))
                elif frame.event == "meta":
                    meta = frame.data
                elif frame.event == "citations":
                    context = list(frame.data.get("context") or [])
                elif frame.event == "done":
                    done = frame.data
                elif frame.event == "error":
                    error = f"{frame.data.get('stage', '?')}: {frame.data.get('message', '')}"
                    break
        except (urllib.error.URLError, TimeoutError, OSError, SSEProtocolError) as exc:
            error = f"{type(exc).__name__}: {exc}"

        if done is None and error is None:
            error = "stream ended without done frame"
        return self._build(case, done or {}, meta, context, deltas, ttft_ms, error)

    def _build(
        self,
        case: EvalCase,
        done: dict[str, Any],
        meta: dict[str, Any],
        context: list[dict[str, Any]],
        deltas: list[str],
        ttft_ms: float | None,
        error: str | None,
    ) -> CaseOutput:
        card = done.get("card") or {}
        causes = list(card.get("causes") or [])
        units = [str(c.get("title") or "") for c in causes if str(c.get("title") or "").strip()]
        # delta 帧里是模型流出的整段 JSON（卡片本身），直接拼会得到 `{"abstained":...}`。
        # 只拿它当兜底；正常情况用卡片的 summary + 各 cause 组成人能读的文本。
        lines: list[str] = []
        summary = str(card.get("summary") or "").strip()
        if summary:
            lines.append(summary)
        for cause in causes:
            title = str(cause.get("title") or "").strip()
            explanation = str(cause.get("explanation") or "").strip()
            if title:
                lines.append(f"{title}：{explanation}" if explanation else title)
        text = "\n".join(lines).strip() or "".join(deltas).strip()
        hit_ids = list(done.get("hit_chunk_ids") or [])
        return CaseOutput(
            case_id=case.case_id,
            answer=Answer(
                units=units,
                citations=[str(c.get("url") or "") for c in (card.get("citations") or []) if c.get("url")],
                retrieved_urls=self._resolve(hit_ids) if self.resolve_hits else [],
                context_urls=list(dict.fromkeys(str(c.get("url") or "") for c in context if c.get("url"))),
                abstained=bool(card.get("abstained")),
                text=text,
            ),
            error=error,
            latency_ms=done.get("latency_ms"),
            ttft_ms=ttft_ms if ttft_ms is not None else done.get("ttft_ms"),
            cost_cny=done.get("cost_cny"),
            extra={
                "request_id": meta.get("request_id"),
                "plan": meta.get("plan"),
                "hit_chunk_ids": hit_ids,
                "timings": done.get("timings"),
                "report": done.get("report"),
                "regenerated": done.get("regenerated"),
                "abstained_at": done.get("abstained_at"),
            },
        )

    def _resolve(self, chunk_ids: list[str]) -> list[str]:
        """逐条把 chunk_id 还原成 url，按出现顺序去重。

        同一个 doc 会被切成多块，不去重时 20 个 chunk 只对应 10 个 URL，
        池级 recall 的分母看着会虚高。失败的行跳过——少一条召回不该让整条 case 失败。
        """
        urls: list[str] = []
        seen: set[str] = set()
        for chunk_id in chunk_ids:
            try:
                url = self._fetch_url(chunk_id)
            except Exception:  # noqa: BLE001 - 单条失败不影响整体
                continue
            if url and url not in seen:
                seen.add(url)
                urls.append(url)
        return urls


def write_replay_dump(outputs: Iterable[CaseOutput], path: str | Path, *, variant: str) -> int:
    """把 HTTP 结果写成 ReplaySUT 能吃的 JSONL：HTTP 只跑一次，之后进 CI 用 replay。

    字段与 oncall `--dump-results` 对齐（ReplaySUT 读 variant / row_id / causes / citations /
    recall_urls / context_urls / abstained / error / latency_ms / ttft_ms / cost_cny）。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for output in outputs:
            row = {
                "variant": variant,
                "row_id": output.case_id,
                "abstained": output.answer.abstained,
                "error": output.error,
                "causes": output.answer.units,
                "citations": output.answer.citations,
                "recall_urls": output.answer.retrieved_urls,
                "context_urls": output.answer.context_urls,
                "text": output.answer.text,
                "latency_ms": output.latency_ms,
                "ttft_ms": output.ttft_ms,
                "cost_cny": output.cost_cny,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count
