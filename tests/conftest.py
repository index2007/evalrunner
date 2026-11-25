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


FAKE_SHA = "3f2a1c0d9b8e7f6a5c4d3b2a1908f7e6d5c4b3a2"


@pytest.fixture(scope="session")
def git_repo(repo_root) -> Path:
    """造一个只含 ``.git`` 的最小仓库。

    provenance 只读 ``HEAD`` 与 ``refs/``；测试不该要求"跑测试的目录本身是 git checkout"——
    从 tarball 解出来的副本没有 ``.git``，那 6 条测试会假红（D7 干净目录验证时踩到）。
    """
    path = repo_root / ".tmp" / f"git-{uuid.uuid4().hex[:8]}"
    (path / ".git" / "refs" / "heads").mkdir(parents=True)
    (path / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (path / ".git" / "refs" / "heads" / "main").write_text(FAKE_SHA + "\n", encoding="utf-8")
    yield path
    shutil.rmtree(path, ignore_errors=True)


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
