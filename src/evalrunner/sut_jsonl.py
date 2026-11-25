"""回放 v1 schema 的 JSONL dump（第二个被测对象：工单分类）。

与 `ReplaySUT` 的区别只是字段名：oncall 的 `--dump-results` 用
`row_id / variant / causes / recall_urls`，v1 schema 用
`case_id / units / text / retrieved_urls`。Runner 只依赖 `run_one`，所以这里
只做字段搬运，不做任何判定——判定交给 scorer（`label_exact` 读 `extra.decision`）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evalrunner.models import Answer, CaseOutput, EvalCase


class JsonlReplaySUT:
    """读 `sut_dump_*.jsonl`（schema v1）：一行一个 case，缺行返回 error 而不是抛异常。"""

    name = "jsonl-replay"
    params: dict[str, Any]

    def __init__(self, dump_path: str | Path) -> None:
        self.dump_path = Path(dump_path)
        self.params = {"dump": str(self.dump_path)}
        self._rows: dict[str, dict] | None = None

    def _load(self) -> dict[str, dict]:
        rows: dict[str, dict] = {}
        for line in self.dump_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or "case_id" not in row:
                raise ValueError(f"dump 行缺 case_id：{line[:120]}")
            rows[str(row["case_id"])] = row
        self._rows = rows
        return rows

    def rows(self) -> dict[str, dict]:
        """原始行，按 case_id；dump 路径不存在时抛 FileNotFoundError，由 CLI 统一报错。"""
        if self._rows is None:
            self._rows = self._load()
        return self._rows

    def run_one(self, case: EvalCase) -> CaseOutput:
        row = self.rows().get(case.case_id)
        if row is None:
            return CaseOutput(
                case_id=case.case_id,
                answer=Answer(),
                error=f"dump 里没有该 case：{case.case_id}",
                extra={"missing": True},
            )
        units = [str(u) for u in (row.get("units") or [])]
        text = row.get("text")
        return CaseOutput(
            case_id=case.case_id,
            answer=Answer(
                units=units,
                citations=[str(u) for u in (row.get("citations") or [])],
                retrieved_urls=[str(u) for u in (row.get("retrieved_urls") or [])],
                context_urls=[str(u) for u in (row.get("context_urls") or [])],
                abstained=bool(row.get("abstained")),
                # 有 text 用 text；老转储没有这一列时退回 units 拼接
                text=str(text) if text is not None else "\n".join(units),
            ),
            error=row.get("error"),
            latency_ms=row.get("latency_ms"),
            ttft_ms=row.get("ttft_ms"),
            cost_cny=row.get("cost_cny"),
            # 只保留 schema 里的 extra（decision / rule_gate / usage…），判定要用它
            extra=dict(row.get("extra") or {}),
        )
