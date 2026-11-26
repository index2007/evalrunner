"""GLM judge 客户端：结构化输出、缓存、退避重试。

实测约束（见 docs/D1-契约.md §2.1）：
- 模型始终思考，不能关；`reasoning_effort="low"` 把推理压到个位数 token；
- max_tokens 低于 512 时思考会吃光预算、content 返回空串且不报错——所以空串按失败处理；
- 用 `response_format=json_object` 拿合法 JSON，但仍容忍代码块包裹。

并发（B.3 第二步）：判分线程池会同时调用 judge。`requests` 计数持锁；
429/5xx 按 Retry-After 或指数退避（0.5s 起翻倍、上限 8s）等待，抖动 ≤25%，避免 4 个 worker 同步撞限流。
Retry-After 也设上限：服务端可以合法地回 3600/86400，照单全收会把 worker 挂住几小时；
超过上限直接放弃本次调用，由上层记成判定缺失。
"""

from __future__ import annotations

import json
import random
import re
import threading
import time
import urllib.error

from evalrunner.cache import JsonlCache, now_str
from evalrunner.clients._http import PostJson, post_json

VERDICTS = ("correct", "partial", "wrong")
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


class JudgeError(RuntimeError):
    """judge 调用失败或返回不可解析：调用方必须当作"未判定"，不能当成判错。"""


class JudgeTransient(JudgeError):
    """可重试的失败：429、5xx、网络抖动。retry_after 来自服务端响应头（秒）。"""

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


# Retry-After 的等待上限：超过就不等，直接让本次调用失败。
MAX_BACKOFF_S = 30.0


def _retry_after(exc: urllib.error.HTTPError) -> float | None:
    headers = getattr(exc, "headers", None) or getattr(exc, "hdrs", None)
    if not headers:
        return None
    try:
        seconds = float(headers.get("Retry-After"))
    except (TypeError, ValueError):
        return None
    return seconds if seconds > 0 else None


def parse_verdict(content: str) -> tuple[str, str]:
    """从模型输出里抠出 {"verdict","reason"}。不可解析就抛 JudgeError。"""
    text = (content or "").strip()
    if not text:
        raise JudgeError("judge 返回空内容（多半是 max_tokens 被思考吃光）")
    fenced = _FENCE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise JudgeError(f"judge 输出不是 JSON：{text[:120]}") from None
        try:
            payload = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise JudgeError(f"judge 输出 JSON 解析失败：{text[:120]}") from exc
    verdict = str(payload.get("verdict", "")).strip().lower()
    if verdict not in VERDICTS:
        raise JudgeError(f"judge 返回了未知档位 {verdict!r}，只接受 {VERDICTS}")
    return verdict, str(payload.get("reason", "")).strip()


class JudgeClient:
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        cache: JsonlCache,
        prompt_version: str,
        scorer_version: str = "v1",
        max_tokens: int = 512,
        reasoning_effort: str = "low",
        timeout: float = 90.0,
        max_attempts: int = 3,
        post: PostJson | None = None,
    ) -> None:
        if max_tokens < 512:
            raise ValueError("max_tokens 必须 ≥512：实测 <512 时思考吃光预算、content 为空串")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.cache = cache
        self.prompt_version = prompt_version
        self.scorer_version = scorer_version
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.timeout = timeout
        self.max_attempts = max_attempts
        self._post = post or post_json
        self.requests = 0
        self._requests_lock = threading.Lock()

    def judge(self, cache_key: str, prompt: str) -> dict:
        entry = self.cache.get(cache_key)
        if entry is not None:
            return {**entry, "cache_hit": True}

        last_error: Exception | None = None
        for attempt in range(self.max_attempts):
            try:
                content, usage, latency_ms = self._complete(prompt)
            except JudgeTransient as exc:
                last_error = exc
                if attempt + 1 < self.max_attempts:
                    self._backoff(attempt, exc.retry_after)
                continue  # 429/5xx/网络：退避后再试
            try:
                verdict, reason = parse_verdict(content)
            except JudgeError as exc:
                last_error = exc
                continue  # 空串/非 JSON：同 prompt 再试一次，仍失败就交给上层
            entry = {
                "verdict": verdict,
                "reason": reason,
                "model": self.model,
                "prompt_version": self.prompt_version,
                "scorer_version": self.scorer_version,
                "max_tokens": self.max_tokens,
                "usage": usage,
                "latency_ms": latency_ms,
                "at": now_str(),
            }
            self.cache.put(cache_key, entry)
            return {**entry, "cache_hit": False}
        raise JudgeError(str(last_error) if last_error else "judge 调用失败")

    def _backoff(self, attempt: int, retry_after: float | None) -> None:
        """429 优先听服务端的 Retry-After；没给就指数退避 + 抖动，避免 worker 同步撞墙。

        Retry-After 超过上限时不再等待：服务端说“一小时后再来”，等 30 秒再重试仍然失败，
        只是把 CLI 挂住。直接抛给上层，让这条 case 记成判定缺失（diff 会拦）。
        """
        if retry_after is not None:
            if retry_after > MAX_BACKOFF_S:
                raise JudgeTransient(f"Retry-After={retry_after:.0f}s 超过上限 {MAX_BACKOFF_S:.0f}s，放弃等待")
            time.sleep(retry_after)
            return
        delay = min(8.0, 0.5 * (2**attempt))
        time.sleep(delay + random.uniform(0.0, min(1.0, delay * 0.25)))

    def _complete(self, prompt: str) -> tuple[str, dict, float]:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.max_tokens,
            "temperature": 0,
            "reasoning_effort": self.reasoning_effort,
            "response_format": {"type": "json_object"},
        }
        headers = {"Authorization": "Bearer " + self.api_key, "Content-Type": "application/json"}
        with self._requests_lock:
            self.requests += 1
        started = time.perf_counter()
        try:
            body = self._post(self.base_url + "/chat/completions", payload, headers, self.timeout)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            if exc.code == 429 or exc.code >= 500:
                raise JudgeTransient(f"judge HTTP {exc.code}：{detail}", retry_after=_retry_after(exc)) from exc
            raise JudgeError(f"judge HTTP {exc.code}（不重试，检查 key/模型名）：{detail}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise JudgeTransient(f"judge 网络错误：{exc}") from exc
        latency_ms = (time.perf_counter() - started) * 1000
        choice = (body.get("choices") or [{}])[0]
        return choice.get("message", {}).get("content", ""), body.get("usage", {}), latency_ms
