"""被测对象（SUT）适配器。Runner 只依赖 run_one，不关心对面是 HTTP 还是回放文件。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from evalrunner.models import Answer, CaseOutput, EvalCase


@runtime_checkable
class SUTAdapter(Protocol):
    name: str
    params: dict[str, Any]

    def run_one(self, case: EvalCase) -> CaseOutput: ...


class ReplaySUT:
    """回放 oncall `--dump-results` 的 JSONL：零网络、可重跑、适合进 CI。

    dump 字段（oncall run_eval.py:673-704）：variant / row_id / negative / abstained /
    error / rerank_top1 / ttft_ms / latency_ms / cost_cny / causes / citations /
    recall_urls / context_urls（旧转储没有 context_urls，按空处理）。
    """

    params: dict[str, Any]

    def __init__(self, dump_path: str | Path, *, variant: str | None = None) -> None:
        self.dump_path = Path(dump_path)
        self.variant = variant
        self.name = "oncall-replay"
        self.params = {"dump": str(self.dump_path), "variant": variant}
        self._rows: dict[str, dict] | None = None
        self._variants: list[str] = []

    def _load(self) -> dict[str, dict]:
        rows: dict[str, dict] = {}
        variants: list[str] = []
        for line in self.dump_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            variant = row.get("variant")
            if variant and variant not in variants:
                variants.append(variant)
            if self.variant is not None and variant != self.variant:
                continue
            rows[str(row["row_id"])] = row
        self._variants = variants
        return rows

    def available_variants(self) -> list[str]:
        if self._rows is None:
            self._rows = self._load()
        return list(self._variants)

    def run_one(self, case: EvalCase) -> CaseOutput:
        if self._rows is None:
            self._rows = self._load()
        row = self._rows.get(case.case_id)
        if row is None:
            return CaseOutput(
                case_id=case.case_id,
                answer=Answer(),
                error=f"dump 里没有该 case（variant={self.variant}）",
                extra={"missing": True},
            )
        causes = [str(c) for c in (row.get("causes") or [])]
        # HTTP 转储自带 text（delta 累积的原文）；老 dump 没有这一列，退回 causes 拼接
        text = row.get("text")
        return CaseOutput(
            case_id=case.case_id,
            answer=Answer(
                units=causes,
                citations=[str(u) for u in (row.get("citations") or [])],
                retrieved_urls=[str(u) for u in (row.get("recall_urls") or [])],
                context_urls=[str(u) for u in (row.get("context_urls") or [])],
                abstained=bool(row.get("abstained")),
                text=str(text) if text is not None else "\n".join(causes),
            ),
            error=row.get("error"),
            latency_ms=row.get("latency_ms"),
            ttft_ms=row.get("ttft_ms"),
            cost_cny=row.get("cost_cny"),
            extra=row,
        )
