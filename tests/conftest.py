"""共享 fixture：仓库根目录、5 条最小样例数据集、临时目录。

不用 pytest 的 tmp_path，也不用 tempfile.mkdtemp：两者按 0o700 建目录，Windows 上 ACL
只给 owner，本会话的沙箱 token 不是 owner，读写都 WinError 5。这里用 Path.mkdir（默认权限）。
"""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import pytest

from evalrunner import dataset


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def mini_cases(repo_root):
    return dataset.load_cases(repo_root / "tests" / "fixtures" / "cases_mini.jsonl")


@pytest.fixture
def tmp_dir(repo_root):
    tmp_root = repo_root / ".tmp"
    tmp_root.mkdir(exist_ok=True)
    path = tmp_root / f"t-{uuid.uuid4().hex[:8]}"
    path.mkdir()
    yield path
    shutil.rmtree(path, ignore_errors=True)
