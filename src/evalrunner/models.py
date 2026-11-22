"""D1 契约层的五个模型。字段定义与校验规则见 docs/D1-契约.md §1。"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Expected(BaseModel):
    """期望。三个列表均为多值，命中任一即算命中；must_abstain 表达"该拒答"。"""

    model_config = ConfigDict(extra="forbid")

    answer_terms: list[str] = Field(default_factory=list)
    doc_urls: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    must_abstain: bool = False

    @model_validator(mode="after")
    def _must_be_judgeable(self) -> Expected:
        if not (self.answer_terms or self.doc_urls or self.keywords or self.must_abstain):
            raise ValueError(
                "expected 没有任何可判定目标：至少给 answer_terms / doc_urls / keywords 之一，或 must_abstain=True"
            )
        return self


class EvalCase(BaseModel):
    """用例。不含任何被测系统的字段名；tags 承载分组，meta 只放溯源信息。"""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    input: str
    expected: Expected
    context: str | None = None
    tags: list[str] = Field(default_factory=list)
    weight: float = 1.0
    meta: dict[str, Any] = Field(default_factory=dict)  # 不进 dataset_hash

    @field_validator("case_id")
    @classmethod
    def _case_id_not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("case_id 不能为空")
        return v

    @field_validator("input")
    @classmethod
    def _input_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("input 不能为空")
        return v

    @field_validator("weight")
    @classmethod
    def _weight_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("weight 必须 > 0")
        return v


class Answer(BaseModel):
    """SUT 输出的归一化层。scorer 只读这里，永远不读 SUT 原生结构。"""

    model_config = ConfigDict(extra="forbid")

    units: list[str] = Field(default_factory=list)  # units[0] 即 Top-1
    citations: list[str] = Field(default_factory=list)
    retrieved_urls: list[str] = Field(default_factory=list)
    context_urls: list[str] = Field(default_factory=list)
    abstained: bool = False
    text: str = ""


class CaseOutput(BaseModel):
    """单条用例的执行结果：归一化回答 + 执行元数据。"""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    answer: Answer
    error: str | None = None
    latency_ms: float | None = None
    ttft_ms: float | None = None
    cost_cny: float | None = None
    extra: dict[str, Any] = Field(default_factory=dict)  # SUT 原生行，仅追溯


class Score(BaseModel):
    """单个 scorer 对单条用例的判定。value 无定义时为 None（如该用例不适用）。"""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    scorer: str
    version: str
    value: float | None = None
    passed: bool = False
    detail: dict[str, Any] = Field(default_factory=dict)

    @field_validator("value")
    @classmethod
    def _value_in_unit_range(cls, v: float | None) -> float | None:
        if v is not None and not 0.0 <= v <= 1.0:
            raise ValueError("value 必须在 [0, 1] 或为 None")
        return v


_PROVENANCE_KINDS = {"measured", "declared"}


class RunRecord(BaseModel):
    """一次运行的溯源与聚合。缺任一溯源字段就该被 adapter 拒绝入库（见契约 §4）。"""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    sut: str
    sut_params: dict[str, Any] = Field(default_factory=dict)
    git_sha: str
    dataset_hash: str
    model: str
    judge_model: str
    temperature: float
    prompt_version: str
    scorer_versions: dict[str, str] = Field(default_factory=dict)
    # 口径旋钮（阈值、关键词先判开关等）。不记下来，两个 run 的分数就不可比。
    scorer_params: dict[str, dict[str, Any]] = Field(default_factory=dict)
    provenance_sources: dict[str, str] = Field(default_factory=dict)
    n_cases: int = 0
    n_errors: int = 0
    totals: dict[str, float] = Field(default_factory=dict)
    cost_cny: float = 0.0

    @field_validator("git_sha", "dataset_hash", "model", "prompt_version")
    @classmethod
    def _required_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("溯源字段不能为空字符串")
        return v.strip()

    @field_validator("provenance_sources")
    @classmethod
    def _provenance_kinds(cls, v: dict[str, str]) -> dict[str, str]:
        bad = {k: val for k, val in v.items() if val not in _PROVENANCE_KINDS}
        if bad:
            raise ValueError(f"provenance_sources 只能取 measured/declared，发现：{bad}")
        return v
