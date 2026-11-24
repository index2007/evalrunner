"""Scorer 协议。见 docs/D1-契约.md §2。"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from evalrunner.models import CaseOutput, EvalCase, Score


@runtime_checkable
class Scorer(Protocol):
    """无状态、不联网（judge / embedding 由 Runner 注入 client）。同一 (case, output) 必须确定性。

    requires_* 两个标记让 Runner 在没有 judge/embedding 能力时能明确跳过，而不是抛异常。
    """

    name: str
    version: str
    requires_judge: bool
    requires_embedding: bool

    def score(self, case: EvalCase, output: CaseOutput) -> Score: ...
