"""缓存：命中计数、只追加、版本变化必须未命中。"""

from __future__ import annotations

import json
import threading

from evalrunner.cache import JsonlCache, embed_key, judge_key


def test_second_read_hits_first_misses(tmp_dir):
    cache = JsonlCache(tmp_dir / "c.jsonl")
    assert cache.get("k1") is None
    cache.put("k1", {"v": [0.1, 0.2]})
    assert cache.get("k1") == {"k": "k1", "v": [0.1, 0.2]}
    assert cache.stats() == {"hit": 1, "miss": 1, "size": 1}


def test_entries_survive_reopen(tmp_dir):
    path = tmp_dir / "c.jsonl"
    JsonlCache(path).put("k1", {"v": "x"})
    assert JsonlCache(path).get("k1")["v"] == "x"


def test_file_is_append_only(tmp_dir):
    path = tmp_dir / "c.jsonl"
    cache = JsonlCache(path)
    cache.put("a", {"v": 1})
    first = path.read_text(encoding="utf-8")
    cache.put("b", {"v": 2})
    # 旧行一个字节都不动，新行只追加在后面
    assert path.read_text(encoding="utf-8").startswith(first)


def test_last_write_wins_without_rewriting(tmp_dir):
    path = tmp_dir / "c.jsonl"
    cache = JsonlCache(path)
    cache.put("k", {"v": 1})
    cache.put("k", {"v": 2})
    assert JsonlCache(path).get("k")["v"] == 2


def test_broken_line_is_skipped(tmp_dir):
    path = tmp_dir / "c.jsonl"
    path.write_text('{"k":"good","v":1}\nnot json\n\n{"k":"good2","v":2}\n', encoding="utf-8")
    cache = JsonlCache(path)
    assert cache.size == 2
    assert cache.get("good2")["v"] == 2


def test_embed_key_changes_with_model_or_text():
    base = embed_key("BAAI/bge-m3", "容器 OOM")
    assert base != embed_key("BAAI/bge-m3", "容器 OOMKilled")
    assert base != embed_key("other/model", "容器 OOM")
    assert embed_key("BAAI/bge-m3", "容器 OOM") == base  # 确定性


def test_judge_key_changes_with_every_component():
    base = judge_key("glm-5.3-flash", "p1", "v1", "gold", "cand")
    variants = [
        judge_key("glm-4", "p1", "v1", "gold", "cand"),
        judge_key("glm-5.3-flash", "p2", "v1", "gold", "cand"),
        judge_key("glm-5.3-flash", "p1", "v2", "gold", "cand"),
        judge_key("glm-5.3-flash", "p1", "v1", "gold2", "cand"),
        judge_key("glm-5.3-flash", "p1", "v1", "gold", "cand2"),
    ]
    assert len({base, *variants}) == 6


def test_judge_key_separator_prevents_boundary_collision():
    """字段拼接必须用分隔符，否则 ("ab","c") 与 ("a","bc") 会撞 key。"""
    assert judge_key("m", "p", "v", "ab", "c") != judge_key("m", "p", "v", "a", "bc")


def test_keys_are_stored_plaintext_alongside_metadata(tmp_dir):
    path = tmp_dir / "j.jsonl"
    cache = JsonlCache(path)
    cache.put(
        judge_key("glm-5.3-flash", "abc123", "v1", "g", "c"), {"model": "glm-5.3-flash", "prompt_version": "abc123"}
    )
    entry = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert entry["model"] == "glm-5.3-flash"
    assert entry["prompt_version"] == "abc123"


def test_concurrent_puts_do_not_lose_or_tear_entries(tmp_dir):
    """8 线程各写 20 条：文件行数必须是 160，且每一行都能被 json.loads 解析。"""
    path = tmp_dir / "c.jsonl"
    cache = JsonlCache(path)

    def worker(base: int) -> None:
        for i in range(20):
            cache.put(f"k{base}-{i}", {"v": base * 100 + i})

    threads = [threading.Thread(target=worker, args=(b,)) for b in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 160
    assert all(json.loads(line)["k"].startswith("k") for line in lines)  # 没有半行交错
    assert cache.size == 160
    assert JsonlCache(path).size == 160


def test_concurrent_hit_and_miss_counters_are_exact(tmp_dir):
    cache = JsonlCache(tmp_dir / "c.jsonl")
    cache.put("hit", {"v": 1})

    def worker() -> None:
        for _ in range(100):
            assert cache.get("hit") is not None
            assert cache.get("miss") is None

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert cache.stats() == {"hit": 800, "miss": 800, "size": 1}
