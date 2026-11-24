"""导入守则（用户约定）：src 里一律用绝对导入，不写 `from ..x import y`。

用 AST 而不是正则：`from . import x` 与多行括号导入都要覆盖。
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"


def test_no_relative_imports_in_src():
    offenders = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level:
                offenders.append(f"{path.name}:{node.lineno} level={node.level} module={node.module}")
    assert offenders == [], "存在相对导入：\n" + "\n".join(offenders)
