"""只追加的 JSONL 缓存，以及两类缓存 key 的构造。

不重写文件的原因：Windows 沙箱下"写临时文件再 rename"会被拒（上一轮已踩），
只追加写没有原子替换问题；同一 key 后写的行覆盖先写的（加载时后者胜出）。

并发：判分线程池会同时读写同一份缓存（B.3 第二步），所以 get/put/stats 全部持锁。
锁的粒度是整条记录——一次 put 只写一行，持锁时间以微秒计，串行化开销可以忽略；
换来的是文件不会出现两行交错、命中计数不会丢增量。
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

from evalrunner.defaults import SEP


def now_str() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _digest(*parts: str) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(part.encode("utf-8"))
        h.update(SEP.encode("utf-8"))
    return h.hexdigest()


def embed_key(model: str, text: str) -> str:
    """embedding 缓存 key：只要 model 或正文变了就必须未命中。"""
    return _digest("embed", model, text)


def judge_key(model: str, prompt_version: str, scorer_version: str, gold: str, candidate: str) -> str:
    """judge 缓存 key：模型 + 提示词版本 + scorer 版本 + 两端文本，缺一项就会串结果。"""
    return _digest("judge", model, prompt_version, scorer_version, gold, candidate)


class JsonlCache:
    """按 key 取值的只追加缓存。命中/未命中计数用于报告"缓存命中率可观测"。"""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._entries: dict[str, dict] = {}
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue  # 单行损坏不该拖垮整个缓存
            key = entry.get("k")
            if isinstance(key, str):
                self._entries[key] = entry  # 后者胜出

    def get(self, key: str) -> dict | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self.misses += 1
                return None
            self.hits += 1
            return entry

    def put(self, key: str, payload: dict) -> dict:
        entry = {"k": key, **payload}
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self._entries[key] = entry
        return entry

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._entries)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"hit": self.hits, "miss": self.misses, "size": len(self._entries)}
