"""label_exact：确定性 scorer，类别精确命中（工单分类这类非 RAG 任务的主力口径）。

口径：`output.extra["decision"]["category"] == expected.keywords[0]`。
为什么不用关键词/语义：`units[0]` 会复述工单原文，而 `expected.keywords[1:]` 就是原文证据词，
`keyword_hit` 在这种任务上恒命中（40 条实测 34/34），不区分好坏；语义阈值又是给 oncall 调的。

拒答样本不适用（由 `abstain_guard` 判），与 A.6 的口径一致：分类分只算"该给类别"的样本。
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, ClassVar

from evalrunner.models import CaseOutput, EvalCase, Score


class LabelExactScorer:
    name = "label_exact"
    version = "v1"
    requires_judge = False
    requires_embedding = False
    # 无旋钮；共享只读，避免实例之间互相污染
    params: ClassVar[Mapping[str, Any]] = MappingProxyType({})

    def score(self, case: EvalCase, output: CaseOutput) -> Score:
        if case.expected.must_abstain:
            return self._na(case, {"applicable": False, "reason": "must_abstain"})
        gold = case.expected.keywords[0] if case.expected.keywords else None
        if gold is None:
            return self._na(case, {"applicable": False, "reason": "no_gold_label"})
        decision = (output.extra or {}).get("decision")
        if not isinstance(decision, dict):
            # SUT 没给出结构化作答（error 行或被规则门拦下）→ 算错，不能算"不适用"，
            # 否则 SUT 崩掉时 pass_rate 反而好看
            return Score(
                case_id=case.case_id,
                scorer=self.name,
                version=self.version,
                value=0.0,
                passed=False,
                detail={
                    "applicable": True,
                    "reason": "no_decision",
                    "gold": gold,
                    "predicted": None,
                    "output_error": output.error,
                },
            )
        predicted = decision.get("category")
        hit = predicted == gold
        return Score(
            case_id=case.case_id,
            scorer=self.name,
            version=self.version,
            value=1.0 if hit else 0.0,
            passed=hit,
            detail={
                "applicable": True,
                "gold": gold,
                # 只判类别，优先级 / needs_human 记下来供人工看，不参与分数
                "predicted": predicted,
                "priority": decision.get("priority"),
                "needs_human": decision.get("needs_human"),
            },
        )

    def _na(self, case: EvalCase, detail: dict[str, Any]) -> Score:
        return Score(
            case_id=case.case_id,
            scorer=self.name,
            version=self.version,
            value=None,
            passed=False,
            detail=detail,
        )
