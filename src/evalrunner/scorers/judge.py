"""llm_judge：关键词先判、漏判才调模型；三档 → 数值。

三档全量落 detail（不只存 pass/fail）：D5 要算 judge 与人工的一致率、重跑方差，
只存布尔值就没有材料了。
"""

from __future__ import annotations

import hashlib

from evalrunner.cache import judge_key
from evalrunner.clients.judge import JudgeError
from evalrunner.models import CaseOutput, EvalCase, Score
from evalrunner.scorers import answer_top1
from evalrunner.text import keyword_hits

PROMPT_TEMPLATE = """你是评测裁判。判断【候选答案】与【标准答案】是否表达了同一个故障机理。

标准答案：
{gold}

候选答案：
{candidate}

档位定义：
- correct：同一故障机理；同义改写、术语换用、只覆盖主因而非全部要素都算
- partial：提到了相关组件或现象，但机理不完整、方向有偏差
- wrong：机理不同、答非所问，或只复述现象没有因果

只返回 JSON：{{"verdict":"correct"|"partial"|"wrong","reason":"一句话说明"}}"""

# 直接从模板正文算：改一个字缓存自动失效，不靠人记得改常量
PROMPT_VERSION = hashlib.sha256(PROMPT_TEMPLATE.encode("utf-8")).hexdigest()[:12]

VERDICT_VALUE = {"correct": 1.0, "partial": 0.5, "wrong": 0.0}


class JudgeScorer:
    name = "llm_judge"
    version = "v2"
    requires_judge = True
    requires_embedding = False

    def __init__(self, client, *, keyword_first: bool = True) -> None:
        self.client = client
        self.keyword_first = keyword_first
        self.params = {"keyword_first": keyword_first, "prompt_version": PROMPT_VERSION}

    def score(self, case: EvalCase, output: CaseOutput) -> Score:
        if case.expected.must_abstain:
            # 拒答样本判"该不该拒答"，不判"拒答理由像不像 gold"；别浪费一次 judge 调用
            return self._na(case, {"applicable": False, "reason": "must_abstain"})
        terms = [t.strip() for t in case.expected.answer_terms if t.strip()]
        if not terms:
            return self._na(case, {"reason": "no_answer_terms"})
        candidate = answer_top1(output)
        if not candidate.strip():
            return self._na(case, {"reason": "empty_output"})

        if self.keyword_first:
            hits = keyword_hits(case.expected.keywords, candidate)
            if hits:
                return Score(
                    case_id=case.case_id,
                    scorer=self.name,
                    version=self.version,
                    value=1.0,
                    passed=True,
                    detail={
                        "keyword_prejudged": True,
                        "hits": hits,
                        "model": getattr(self.client, "model", None),
                        "prompt_version": PROMPT_VERSION,
                    },
                )

        gold = "\n".join(f"- {t}" for t in terms)
        prompt = PROMPT_TEMPLATE.format(gold=gold, candidate=candidate)
        key = judge_key(self.client.model, PROMPT_VERSION, self.version, gold, candidate)
        try:
            result = self.client.judge(key, prompt)
        except JudgeError as exc:
            return self._na(case, {"error": str(exc), "model": getattr(self.client, "model", None)})

        verdict = result["verdict"]
        return Score(
            case_id=case.case_id,
            scorer=self.name,
            version=self.version,
            value=VERDICT_VALUE[verdict],
            passed=verdict == "correct",
            detail={
                "verdict": verdict,
                "reason": result.get("reason", ""),
                "keyword_prejudged": False,
                "model": result.get("model"),
                "prompt_version": result.get("prompt_version"),
                "cache_hit": result.get("cache_hit"),
                "usage": result.get("usage"),
            },
        )

    def _na(self, case: EvalCase, detail: dict) -> Score:
        return Score(
            case_id=case.case_id,
            scorer=self.name,
            version=self.version,
            value=None,
            passed=False,
            detail={**detail, "keyword_prejudged": False, "prompt_version": PROMPT_VERSION},
        )
