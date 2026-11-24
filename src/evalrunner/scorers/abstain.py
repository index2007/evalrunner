"""abstain_guard：must_abstain 样本只看"该不该拒答"，不看答案写得像不像。

为什么单独一个 scorer：语义/judge 拿"拒答摘要"去和 gold 文本比相似度，测的是"拒答理由写得好不好"，
与"该不该拒答"无关（D6 前置 A.6）。把它拆出来，三个 scorer 在拒答样本上直接不适用，
pass_rate 的分母只含真正被评判的样本。
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, ClassVar

from evalrunner.models import CaseOutput, EvalCase, Score


class AbstainScorer:
    name = "abstain_guard"
    version = "v1"
    requires_judge = False
    requires_embedding = False
    # 共享只读：params 属于类而不是实例，可变 dict 会被任一次赋值污染到所有 scorer。
    params: ClassVar[Mapping[str, Any]] = MappingProxyType({})

    def score(self, case: EvalCase, output: CaseOutput) -> Score:
        if not case.expected.must_abstain:
            return Score(
                case_id=case.case_id,
                scorer=self.name,
                version=self.version,
                value=None,
                passed=False,
                detail={"applicable": False, "reason": "not_must_abstain"},
            )
        abstained = bool(output.answer.abstained)
        return Score(
            case_id=case.case_id,
            scorer=self.name,
            version=self.version,
            value=1.0 if abstained else 0.0,
            passed=abstained,
            detail={
                "applicable": True,
                "must_abstain": True,
                "abstained": abstained,
                "output_error": output.error,
            },
        )
