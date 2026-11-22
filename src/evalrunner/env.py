"""读 env 文件。密钥只描述来源，不复制值：evalrunner.env 里只放 ONCALL_ENV_FILE 指针。"""

from __future__ import annotations

import os
from pathlib import Path


class EnvError(RuntimeError):
    """缺密钥或缺配置，消息里必须给出"去哪儿补"。"""


def read_env_file(path: str | Path) -> dict[str, str]:
    path = Path(path)
    if not path.exists():
        raise EnvError(f"env 文件不存在：{path}")
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def load_env(*paths: str | Path) -> dict[str, str]:
    """按顺序加载，先到的赢（后面的文件不覆盖已有键）。环境变量优先级最高。"""
    env: dict[str, str] = {}
    for path in paths:
        for key, value in read_env_file(path).items():
            env.setdefault(key, value)
    for key, value in os.environ.items():
        if key in env:
            env[key] = value  # 显式 export 覆盖文件
    return env


def require(env: dict[str, str], *keys: str) -> dict[str, str]:
    missing = [k for k in keys if not env.get(k)]
    if missing:
        raise EnvError(
            "缺少配置：" + ", ".join(missing) + "。补在 .secrets/evalrunner.env，"
            "embedding 的三个键（SF_API_KEY/SF_BASE_URL/EMBED_MODEL）来自 ONCALL_ENV_FILE 指向的文件。"
        )
    return env
