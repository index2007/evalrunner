"""共享的 JSON-over-HTTP POST：embed / judge 不再各存一份，返回前收窄成 dict。

`json.load` 的返回是 Any；在边界处做一次 isinstance 窄化，调用方就不必各自
处理"服务端返回了 list/str"的情况（那属于协议被破坏，应当直接失败）。
"""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Callable

PostJson = Callable[[str, dict, dict, float], dict]


def post_json(url: str, payload: dict, headers: dict, timeout: float) -> dict:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.load(response)
    if not isinstance(data, dict):
        raise ValueError(f"期望 JSON 对象，实际是 {type(data).__name__}：{url}")
    return data
