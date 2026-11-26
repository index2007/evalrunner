"""数据集：raw→EvalCase 转换、JSONL 读写、内容级 dataset_hash、case_id 账本。

口径见 docs/D1-契约.md §3。dataset_hash 走内容规范化，不是文件字节 hash：
重排 key / 加空行 / 改编码不变，改一条内容必变。
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from evalrunner.defaults import SEP
from evalrunner.models import EvalCase, Expected


class DatasetError(ValueError):
    """数据集层面的错误：id 重复、raw 缺字段、账本冲突。"""


def canonical_case_json(case: EvalCase) -> str:
    """规范化序列化：排除 meta（溯源信息不该进 hash），排序 key、压缩分隔符。"""
    payload = case.model_dump(exclude={"meta"})
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def dataset_hash(cases: Iterable[EvalCase]) -> str:
    """sha256(按 case_id 排序后逐条 case_id + canonical_json) 的十六进制摘要。"""
    rows = sorted(cases, key=lambda c: c.case_id)
    body = "\n".join(f"{c.case_id}{SEP}{canonical_case_json(c)}" for c in rows)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def from_raw(raw: dict[str, Any], *, line: int | None = None, source_sha256: str = "") -> EvalCase:
    """oncall 原始字段 → EvalCase。映射表见契约 §3.1。"""
    try:
        case_id = str(raw["id"])
        symptom = raw["symptom"]
    except KeyError as exc:
        raise DatasetError(f"raw 行缺少字段 {exc}（行号 {line}）") from exc

    tags: list[str] = []
    resource_type = raw.get("resource_type")
    if resource_type:
        tags.append(f"resource_type:{resource_type}")
    if raw.get("negative"):
        tags.append("negative")

    root_cause = raw.get("gold_root_cause")
    expected = Expected(
        answer_terms=[root_cause] if root_cause else [],
        doc_urls=list(raw.get("gold_doc_urls") or []),
        keywords=list(raw.get("gold_keywords") or []),
        must_abstain=bool(raw.get("negative", False)),
    )
    meta: dict[str, Any] = {}
    if source_sha256:
        meta["source_sha256"] = source_sha256
    if line is not None:
        meta["line"] = line

    return EvalCase(case_id=case_id, input=symptom, expected=expected, tags=tags, meta=meta)


def load_raw(path: str | Path) -> list[EvalCase]:
    """读 raw JSONL，转换并检查 id 重复。"""
    path = Path(path)
    source_sha = file_sha256(path)
    cases: list[EvalCase] = []
    seen: dict[str, int] = {}
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        raw = json.loads(line)
        case = from_raw(raw, line=lineno, source_sha256=source_sha)
        if case.case_id in seen:
            raise DatasetError(f"case_id 重复：{case.case_id}（行 {seen[case.case_id]} 与行 {lineno}）")
        seen[case.case_id] = lineno
        cases.append(case)
    return cases


def load_cases(path: str | Path) -> list[EvalCase]:
    path = Path(path)
    cases: list[EvalCase] = []
    seen: set[str] = set()
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        case = EvalCase.model_validate_json(line)
        if case.case_id in seen:
            raise DatasetError(f"case_id 重复：{case.case_id}（行 {lineno}）")
        seen.add(case.case_id)
        cases.append(case)
    return cases


def write_cases(path: str | Path, cases: Iterable[EvalCase]) -> int:
    """写 JSONL，按 case_id 排序保证 diff 稳定。返回写出的条数。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(cases, key=lambda c: c.case_id)
    # 先写同目录临时文件再原子替换：中断时保留旧文件，而不是留半截数据集。
    tmp_path = path.with_name(path.name + ".tmp")
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
            for case in rows:
                fh.write(case.model_dump_json() + "\n")
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    tmp_path.replace(path)
    return len(rows)


def read_id_ledger(path: str | Path) -> list[str]:
    path = Path(path)
    if not path.exists():
        return []
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def sync_id_ledger(path: str | Path, cases: Iterable[EvalCase]) -> dict[str, list[str]]:
    """账本只增不删。返回 {"added": [...], "retired": [...]}，retired 只告警不改账本。"""
    path = Path(path)
    ledger = read_id_ledger(path)
    known = set(ledger)
    current = {c.case_id for c in cases}
    added = sorted(current - known)
    retired = sorted(known - current)
    if added:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as fh:
            for case_id in added:
                fh.write(case_id + "\n")
    return {"added": added, "retired": retired}
