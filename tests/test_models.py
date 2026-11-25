"""契约层模型的往返序列化与校验。字段定义见 docs/D1-契约.md §1。"""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from evalrunner.models import Answer, CaseOutput, EvalCase, Expected, RunRecord, Score

CASE = {
    "case_id": "e001",
    "input": "kubectl get pod 显示 CrashLoopBackOff，liveness probe failed",
    "expected": {
        "answer_terms": ["livenessProbe 探测过早，kubelet 反复杀死容器"],
        "doc_urls": ["https://kubernetes.io/zh-cn/docs/tasks/configure-pod-container/x/"],
        "keywords": ["存活探针", "livenessProbe"],
        "must_abstain": False,
    },
    "tags": ["resource_type:Pod"],
    "meta": {"source_sha256": "abc", "line": 1},
}


def _roundtrip(model_type, payload: dict):
    instance = model_type.model_validate(payload)
    parsed = model_type.model_validate_json(instance.model_dump_json())
    assert parsed == instance
    return instance


def test_evalcase_roundtrip_keeps_chinese():
    case = _roundtrip(EvalCase, CASE)
    assert case.expected.keywords == ["存活探针", "livenessProbe"]
    assert json.loads(case.model_dump_json())["input"] == CASE["input"]


@pytest.mark.parametrize(
    "payload",
    [
        {"answer_terms": ["x"]},
        {"doc_urls": ["u"], "keywords": [], "answer_terms": []},
        {"keywords": ["k"]},
        {"must_abstain": True},
    ],
)
def test_expected_accepts_any_judgeable_target(payload):
    _roundtrip(Expected, payload)


def test_expected_rejects_empty():
    with pytest.raises(ValidationError, match="没有任何可判定目标"):
        Expected()


def test_evalcase_rejects_blank_case_id_and_input():
    with pytest.raises(ValidationError, match="case_id 不能为空"):
        EvalCase(**{**CASE, "case_id": "   "})
    with pytest.raises(ValidationError, match="input 不能为空"):
        EvalCase(**{**CASE, "input": "\n\t"})


def test_evalcase_rejects_nonpositive_weight():
    with pytest.raises(ValidationError, match="weight 必须 > 0"):
        EvalCase(**{**CASE, "weight": 0})


def test_evalcase_forbids_unknown_fields():
    with pytest.raises(ValidationError, match="extra_forbidden"):
        EvalCase(**{**CASE, "symptom": "被测系统字段不许混进来"})


def test_answer_and_output_roundtrip():
    answer = _roundtrip(
        Answer,
        {
            "units": ["OOMKilled：容器内存超过 limits.memory"],
            "citations": ["https://kubernetes.io/zh-cn/docs/assign-memory-resource/"],
            "retrieved_urls": ["https://kubernetes.io/zh-cn/docs/assign-memory-resource/"],
            "context_urls": [],
            "abstained": False,
            "text": "根因：内存超限",
        },
    )
    output = _roundtrip(
        CaseOutput,
        {"case_id": "e002", "answer": answer.model_dump(), "latency_ms": 2756.6, "cost_cny": 0.00574},
    )
    assert output.answer.units[0].startswith("OOMKilled")
    assert output.error is None


def test_score_roundtrip_and_value_bounds():
    score = _roundtrip(
        Score,
        {
            "case_id": "e001",
            "scorer": "keyword_hit",
            "version": "v1",
            "value": 0.5,
            "passed": True,
            "detail": {"hits": ["livenessProbe"], "cache_hit": False},
        },
    )
    assert score.detail["cache_hit"] is False
    with pytest.raises(ValidationError, match="value 必须在"):
        Score(case_id="e001", scorer="s", version="v1", value=1.2)
    _roundtrip(Score, {"case_id": "e001", "scorer": "s", "version": "v1", "value": None})  # 不适用


RUN = {
    "run_id": "20261122T130000Z-oncall-replay-c1f712e",
    "sut": "oncall-replay",
    "sut_params": {"variant": "full"},
    "git_sha": "c1f712e",
    "dataset_hash": "c4ac9c52",
    "model": "deepseek-flash",
    "judge_model": "glm-5.3-flash",
    "temperature": 0.0,
    "prompt_version": "p7f3a91c2e8b4",
    "scorer_versions": {"keyword_hit": "v1"},
    "scorer_params": {"semantic_sim": {"threshold": 0.7}, "llm_judge": {"keyword_first": True}},
    "provenance_sources": {"git_sha": "measured", "temperature": "declared"},
    "n_cases": 50,
    "n_errors": 0,
    "totals": {"keyword_hit.pass_rate": 0.82},
    "cost_cny": 0.33,
}


def test_runrecord_roundtrip():
    record = _roundtrip(RunRecord, RUN)
    assert record.provenance_sources["temperature"] == "declared"
    assert record.scorer_params["semantic_sim"]["threshold"] == 0.7


@pytest.mark.parametrize("field", ["git_sha", "dataset_hash", "model", "prompt_version"])
def test_runrecord_rejects_blank_provenance(field):
    with pytest.raises(ValidationError, match="溯源字段不能为空"):
        RunRecord(**{**RUN, field: "  "})


def test_runrecord_rejects_unknown_provenance_kind():
    with pytest.raises(ValidationError, match="只能取 measured/declared"):
        RunRecord(**{**RUN, "provenance_sources": {"git_sha": "guessed"}})
