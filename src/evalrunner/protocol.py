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


@runtime_checkable
class PreparableScorer(Protocol):
    """可选钩子：拿全量 case/output 做一次批量准备（如远程 embedding 一次发完）。

    只为把"每条 case 一次远程调用"收敛成"整轮一次"。Runner 在打分前调用一次；
    没有这个方法的 scorer 不受影响。prepare 失败不应中断运行——逐 case 的 score 会各自记录错误。
    """

    def prepare(self, cases: list[EvalCase], outputs: list[CaseOutput]) -> None: ...
