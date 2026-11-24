"""远程 embedding 客户端：批量、缓存、失败重试。用标准库 urllib，不引第三方 http 依赖。"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Callable

from evalrunner.cache import JsonlCache, embed_key, now_str

PostJson = Callable[[str, dict, dict, float], dict]


class EmbeddingError(RuntimeError):
    """不可重试的失败（4xx 非 429）：key 或模型名有问题，重试只是烧额度。"""


def _post_json(url: str, payload: dict, headers: dict, timeout: float) -> dict:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


class EmbeddingClient:
    """键 = sha256(model + text)。同一文本第二次必然命中，保证语义分数可复现。"""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        cache: JsonlCache,
        batch_size: int = 16,
        timeout: float = 60.0,
        max_attempts: int = 3,
        post: PostJson | None = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.cache = cache
        self.batch_size = batch_size
        self.timeout = timeout
        self.max_attempts = max_attempts
        self._post = post or _post_json
        self.requests = 0  # 真实 HTTP 次数，报告中用于证明缓存有效

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: dict[str, list[float]] = {}
        misses: list[str] = []
        for text in texts:
            key = embed_key(self.model, text)
            entry = self.cache.get(key)
            if entry is None:
                if text not in [t for t in misses]:
                    misses.append(text)
            else:
                vectors[text] = entry["v"]

        for start in range(0, len(misses), self.batch_size):
            batch = misses[start : start + self.batch_size]
            got = self._post_batch(batch)
            for text, vector in zip(batch, got):
                vectors[text] = vector
                self.cache.put(embed_key(self.model, text), {"m": self.model, "v": vector, "at": now_str()})
        return [vectors[text] for text in texts]

    def _post_batch(self, texts: list[str]) -> list[list[float]]:
        payload = {"model": self.model, "input": texts}
        headers = {"Authorization": "Bearer " + self.api_key, "Content-Type": "application/json"}
        last_error: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            self.requests += 1
            try:
                body = self._post(self.base_url + "/embeddings", payload, headers, self.timeout)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:300]
                if exc.code == 429 or exc.code >= 500:
                    last_error = EmbeddingError(f"embeddings HTTP {exc.code}: {detail}")
                    time.sleep(min(2 ** (attempt - 1), 8))
                    continue
                raise EmbeddingError(
                    f"embeddings HTTP {exc.code}（不重试，检查 key 与模型名 {self.model}）：{detail}"
                ) from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                last_error = EmbeddingError(f"embeddings 网络错误：{exc}")
                time.sleep(min(2 ** (attempt - 1), 8))
                continue

            data = body.get("data") or []
            if len(data) != len(texts):
                raise EmbeddingError(f"embeddings 返回条数不匹配：请求 {len(texts)} 条，返回 {len(data)} 条")
            ordered: list[list[float] | None] = [None] * len(texts)
            for index, item in enumerate(data):
                position = item.get("index", index)
                ordered[position] = item["embedding"]
            if any(v is None for v in ordered):
                raise EmbeddingError("embeddings 返回的 index 不完整")
            return [v for v in ordered if v is not None]

        raise last_error or EmbeddingError("embeddings 失败且没有异常记录")
