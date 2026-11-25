"""jsonl-replay 适配器：schema v1 字段映射、缺行、text 兜底、extra 透传。"""

from __future__ import annotations

import json

import pytest

from evalrunner.models import EvalCase, Expected
from evalrunner.sut_jsonl import JsonlReplaySUT


def case(case_id: str = "t1") -> EvalCase:
    return EvalCase(case_id=case_id, input="工单原文", expected=Expected(keywords=["INFRA"]))


ROW = {
    "case_id": "t1",
    "units": ["基础设施与网络：证书过期", "优先级 P2"],
    "text": "类别：INFRA\n优先级：P2",
    "citations": [],
    "retrieved_urls": [],
    "context_urls": [],
    "abstained": False,
    "error": None,
    "latency_ms": 1500.0,
    "ttft_ms": 800.0,
    "cost_cny": 0.0006,
    "extra": {"decision": {"category": "INFRA", "priority": "P2", "needs_human": False}, "rule_gate": "passed"},
}


@pytest.fixture
def dump(tmp_dir):
    path = tmp_dir / "dump.jsonl"
    rows = [
        dict(ROW),
        dict(
            ROW,
            case_id="t2",
            units=[],
            text="缺标题，无法判断",
            abstained=True,
            extra={"decision": None, "rule_gate": "short"},
        ),
        dict(ROW, case_id="t3", text=None, units=["只有 units"], error="boom"),
    ]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return path


def test_name_and_params(dump):
    sut = JsonlReplaySUT(dump)
    assert sut.name == "jsonl-replay"
    assert sut.params == {"dump": str(dump)}


def test_maps_all_answer_fields(dump):
    out = JsonlReplaySUT(dump).run_one(case("t1"))
    assert out.answer.units == ["基础设施与网络：证书过期", "优先级 P2"]
    assert out.answer.text == "类别：INFRA\n优先级：P2"
    assert out.answer.abstained is False
    assert out.answer.citations == [] and out.answer.retrieved_urls == []
    assert out.latency_ms == 1500.0 and out.ttft_ms == 800.0 and out.cost_cny == 0.0006
    assert out.error is None


def test_extra_passthrough_keeps_decision(dump):
    out = JsonlReplaySUT(dump).run_one(case("t1"))
    assert out.extra["decision"]["category"] == "INFRA"
    assert out.extra["rule_gate"] == "passed"


def test_abstain_row_keeps_empty_units_and_null_decision(dump):
    out = JsonlReplaySUT(dump).run_one(case("t2"))
    assert out.answer.units == []
    assert out.answer.abstained is True
    assert out.extra["decision"] is None


def test_missing_text_falls_back_to_units_joined(dump):
    out = JsonlReplaySUT(dump).run_one(case("t3"))
    assert out.answer.text == "只有 units"
    assert out.error == "boom"


def test_missing_case_returns_error_not_raise(dump):
    out = JsonlReplaySUT(dump).run_one(case("t999"))
    assert out.error is not None and "t999" in out.error
    assert out.extra == {"missing": True}
    assert out.answer.units == []


def test_non_dict_row_raises(tmp_dir):
    path = tmp_dir / "bad.jsonl"
    path.write_text('["not", "a", "dict"]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="缺 case_id"):
        JsonlReplaySUT(path).run_one(case("t1"))


def test_blank_lines_are_skipped(dump, tmp_dir):
    path = tmp_dir / "spaced.jsonl"
    path.write_text("\n\n" + json.dumps(ROW, ensure_ascii=False) + "\n\n", encoding="utf-8")
    out = JsonlReplaySUT(path).run_one(case("t1"))
    assert out.answer.units[0].startswith("基础设施")
