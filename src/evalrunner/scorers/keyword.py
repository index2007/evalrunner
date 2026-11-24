"""keyword_hit：确定性 scorer。口径与 oncall 一致——任意关键词命中即判过。

已知缺陷（钉在测试里）：关键词匹配不认否定，`不允许重启` 会命中 `重启`。
真正的判定靠 judge；这个 scorer 的价值是便宜、可解释、可离线。
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, ClassVar

from evalrunner.models import CaseOutput, EvalCase, Score
from evalrunner.scorers import answer_text
from evalrunner.text import keyword_hits, keyword_ratio


class KeywordScorer:
    name = "keyword_hit"
    version = "v2"
    requires_judge = False
    requires_embedding = False
    # 共享只读：params 属于类而不是实例，可变 dict 会被任一次赋值污染到所有 scorer。
    params: ClassVar[Mapping[str, Any]] = MappingProxyType({})

    def score(self, case: EvalCase, output: CaseOutput) -> Score:
        if case.expected.must_abstain:
            # 拒答样本由 abstain_guard 判；关键词命中没有意义（keywords 通常为空）
            return Score(
                case_id=case.case_id,
                scorer=self.name,
                version=self.version,
                value=None,
                passed=False,
                detail={"applicable": False, "reason": "must_abstain"},
            )
        keywords = [k for k in case.expected.keywords if k.strip()]
        if not keywords:
            return Score(
                case_id=case.case_id,
                scorer=self.name,
                version=self.version,
                value=None,
                passed=False,
                detail={"reason": "no_keywords"},
            )
        text = answer_text(output)
        if not text.strip():
            return Score(
                case_id=case.case_id,
                scorer=self.name,
                version=self.version,
                value=0.0,
                passed=False,
                detail={"reason": "empty_output"},
            )
        hits = keyword_hits(keywords, text)
        ratio = keyword_ratio(keywords, text)
        return Score(
            case_id=case.case_id,
            scorer=self.name,
            version=self.version,
            value=ratio,
            passed=bool(hits),
            detail={"hits": hits, "ratio": ratio, "text_len": len(text)},
        )
