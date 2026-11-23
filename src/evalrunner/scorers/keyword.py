"""keyword_hit：确定性 scorer。口径与 oncall 一致——任意关键词命中即判过。

已知缺陷（钉在测试里）：关键词匹配不认否定，`不允许重启` 会命中 `重启`。
真正的判定靠 judge；这个 scorer 的价值是便宜、可解释、可离线。
"""

from __future__ import annotations

from ..models import CaseOutput, EvalCase, Score
from ..text import keyword_hits, keyword_ratio
from . import answer_text


class KeywordScorer:
    name = "keyword_hit"
    version = "v1"
    requires_judge = False
    requires_embedding = False
    params: dict = {}

    def score(self, case: EvalCase, output: CaseOutput) -> Score:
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
