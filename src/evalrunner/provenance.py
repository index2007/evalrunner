"""RunRecord 的溯源装配：artifact 文件 / git HEAD / CLI 参数三处拼装，缺项直接拒绝。

口径（docs/D1-契约.md §4）：每个字段都标 measured（现场读到/算出）或 declared（人工声明）。
replay 场景下 git_sha 是"回放时读到的 HEAD"，不是"跑那次 dump 时的 HEAD"——这个区别
必须体现在 sources 里，否则报告会暗示一个不存在的因果关系。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from evalrunner.dataset import dataset_hash
from evalrunner.models import EvalCase


class ProvenanceError(RuntimeError):
    """缺溯源字段：宁可拒绝入库，也不要生成一个无法解释的 run。"""


def read_git_sha(repo: str | Path) -> str:
    """直接读 .git，不调 subprocess（本机 subprocess 带管道会被拒）。支持 packed-refs。"""
    repo = Path(repo)
    git_dir = repo / ".git"
    if git_dir.is_file():  # worktree：.git 是 "gitdir: <path>" 文本
        line = git_dir.read_text(encoding="utf-8").strip()
        if not line.startswith("gitdir:"):
            raise ProvenanceError(f"{git_dir} 格式不认识，请用 --git-sha 显式传")
        git_dir = (repo / line.split(":", 1)[1].strip()).resolve()
    head_file = git_dir / "HEAD"
    if not head_file.exists():
        raise ProvenanceError(f"{repo} 不是 git 仓库（找不到 {head_file}），请用 --git-sha 显式传")
    head = head_file.read_text(encoding="utf-8").strip()
    if not head.startswith("ref:"):
        return head  # detached HEAD
    ref = head[4:].strip()
    ref_file = git_dir / ref
    if ref_file.exists():
        return ref_file.read_text(encoding="utf-8").strip()
    packed = git_dir / "packed-refs"
    if packed.exists():
        for line in packed.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#") or line.startswith("^"):
                continue
            sha, _, name = line.partition(" ")
            if name.strip() == ref:
                return sha.strip()
    raise ProvenanceError(f"找不到 {ref} 的 sha（git 仓库可能损坏），请用 --git-sha 显式传")


@dataclass(frozen=True)
class Provenance:
    git_sha: str
    dataset_hash: str
    model: str
    judge_model: str
    temperature: float
    prompt_version: str
    sources: dict[str, str] = field(default_factory=dict)

    def required_sources(self) -> dict[str, str]:
        missing = [
            k for k in ("git_sha", "dataset_hash", "model", "temperature", "prompt_version") if not getattr(self, k)
        ]
        if missing:
            raise ProvenanceError(f"溯源字段为空：{missing}")
        return self.sources


def prompt_version_from_file(path: str | Path) -> str:
    """prompt 文件内容的 sha256 前 12 位。oncall 没有版本号，只能钉文件内容。"""
    path = Path(path)
    if not path.exists():
        raise ProvenanceError(f"prompt 文件不存在：{path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def read_sidecar(path: str | Path | None) -> dict:
    if not path:
        return {}
    path = Path(path)
    if not path.exists():
        raise ProvenanceError(f"sidecar 不存在：{path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ProvenanceError(f"sidecar 顶层必须是 JSON 对象：{path}，实际是 {type(data).__name__}")
    return data


def assemble(
    *,
    cases: Iterable[EvalCase],
    repo: str | Path | None = None,
    sidecar: str | Path | None = None,
    git_sha: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    prompt_version: str | None = None,
    judge_model: str,
) -> Provenance:
    """优先级：显式参数（declared） > artifact 文件（measured） > git HEAD（measured）。"""
    sources: dict[str, str] = {}
    meta = read_sidecar(sidecar)

    if git_sha:
        sha, sources["git_sha"] = git_sha.strip(), "declared"
    elif repo:
        sha, sources["git_sha"] = read_git_sha(repo), "measured"
    else:
        raise ProvenanceError("缺少 git_sha：传 --git-sha，或 --repo 指向被测仓库（只读取 .git）")

    if model:
        resolved_model, sources["model"] = model, "declared"
    elif meta.get("model"):
        resolved_model, sources["model"] = str(meta["model"]), "measured"
    else:
        raise ProvenanceError("缺少 model：传 --model，或用 --sidecar 指向 report_*.json")

    if temperature is not None:
        resolved_temp, sources["temperature"] = float(temperature), "declared"
    elif meta.get("temperature") is not None:
        resolved_temp, sources["temperature"] = float(meta["temperature"]), "measured"
    else:
        raise ProvenanceError("缺少 temperature：传 --temperature（老 report.json 里没有这个字段）")

    if prompt_version:
        resolved_prompt, sources["prompt_version"] = prompt_version.strip(), "declared"
    else:
        raise ProvenanceError(
            "缺少 prompt_version：oncall 没有显式版本号。传 --prompt-version，"
            "或 --prompt-file（对该文件内容求 sha256 前 12 位）"
        )

    hashed = dataset_hash(cases)
    sources["dataset_hash"] = "measured"
    sources["judge_model"] = "declared"
    return Provenance(
        git_sha=sha,
        dataset_hash=hashed,
        model=resolved_model,
        judge_model=judge_model,
        temperature=resolved_temp,
        prompt_version=resolved_prompt,
        sources=sources,
    )
