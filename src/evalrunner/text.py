"""文本标准化与关键词匹配。纯函数，零依赖。

标准化规则是被数据推着定的：先量了 40 条正样本的 gold 答案能否命中自己的 keywords，
NFKC+小写+折空白只有 36/40，加上"标点折成空格"到 37/40，且修好的是
`innodb_lock_wait_timeout` 这类下划线配置名——所以标点必须折，不是可选优化。

保留的已知缺陷：关键词是英文、gold 是中文时（e019 的 `Waiting` vs「无法拉取」）照样漏判；
以及子串匹配会命中 `block` 里的 `lock`。这两条归 D5 的校准实验处理，不在标准化里硬修。
"""

from __future__ import annotations

import re
import unicodedata

_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    """用于匹配的标准化：NFKC → 小写 → 标点/符号折成空格 → 折空白。

    不删标点而是折成空格，是为了让 `limits.memory` 与 `limits memory` 等价，
    同时避免 `ab.c` 被拼成 `abc` 后产生新的子串误命中。
    """
    folded = unicodedata.normalize("NFKC", str(text)).lower()
    chars = [" " if unicodedata.category(ch)[0] in ("P", "S") else ch for ch in folded]
    return _WS.sub(" ", "".join(chars)).strip()


def keyword_hits(keywords: list[str] | tuple[str, ...], text: str) -> list[str]:
    """返回命中的原始关键词（按入参顺序、按标准化后去重）。空关键词直接忽略。"""
    haystack = normalize(text)
    if not haystack:
        return []
    hits: list[str] = []
    seen: set[str] = set()
    for keyword in keywords:
        needle = normalize(keyword)
        if needle and needle not in seen and needle in haystack:
            seen.add(needle)
            hits.append(keyword)
    return hits


def keyword_ratio(keywords: list[str] | tuple[str, ...], text: str) -> float | None:
    """命中比例。没有任何可用关键词时返回 None（表示该用例不适用，不是 0 分）。"""
    needles = {normalize(k) for k in keywords}
    needles.discard("")
    if not needles:
        return None
    haystack = normalize(text)
    return sum(1 for needle in needles if needle in haystack) / len(needles)
