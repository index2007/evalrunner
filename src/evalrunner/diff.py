"""baseline diff：按 (case_id, scorer) 配对比较两个 run，产出报告层唯一依赖的 dict。

为什么把比较语义压在这一层：报告只需要吃 dict，不 import Store；None、阈值、passed 翻转
优先级这些口径集中在这里，改判定规则时只改一处，报告两端不会各写一份。
"""

from __future__ import annotations

from collections import Counter
from typing import Literal, NotRequired, TypedDict

from evalrunner.models import RunRecord, Score
from evalrunner.runner import RunOutcome
from evalrunner.store import Store

# 0.05 是"分数变化值得记一笔"的最小幅度；1e-9 吃掉 0.55-0.5 这类二进制误差，
# 否则边界值会被判成 unchanged。
VALUE_DELTA = 0.05
EPS = 1e-9

Kind = Literal["improved", "regressed", "added", "removed"]
Note = Literal["passed_flip", "value_only", "now_scored"]
Pair = tuple[str, str]


class RunMeta(TypedDict):
    run_id: str
    created_at: str
    git_sha: str
    model: str
    n_cases: int


class Change(TypedDict):
    case_id: str
    scorer: str
    kind: Kind
    baseline_value: float | None
    candidate_value: float | None
    baseline_passed: bool | None
    candidate_passed: bool | None
    note: Note | None


class Summary(TypedDict):
    n_cases: int
    n_changes: int
    improved: int
    regressed: int
    added: int
    removed: int
    unchanged: int


class DatasetMismatch(TypedDict):
    baseline_hash: str
    candidate_hash: str


class DiffResult(TypedDict):
    baseline: RunMeta
    candidate: RunMeta
    summary: Summary
    changes: list[Change]
    dataset_mismatch: NotRequired[DatasetMismatch]


def diff_runs(store: Store, baseline_id: str, candidate_id: str) -> DiffResult:
    """比较两个 run，返回契约 §2 的 dict。

    added/removed 的缺侧 value 与 passed 记 None——报告层要靠它区分"没有这个判定"和
    "判定为 false"，用 False 填会把新增用例算成回归。
    """
    baseline = store.load_run(baseline_id)
    candidate = store.load_run(candidate_id)
    baseline_scores = _pairs(baseline)
    candidate_scores = _pairs(candidate)

    changes: list[Change] = []
    unchanged = 0
    # 直接按 (case_id, scorer) 升序遍历，changes 的顺序天然稳定，不需要事后再排。
    for pair in sorted(baseline_scores.keys() | candidate_scores.keys()):
        old = baseline_scores.get(pair)
        new = candidate_scores.get(pair)
        if old is None:
            changes.append(_change(pair, "added", old, new, None))
        elif new is None:
            changes.append(_change(pair, "removed", old, new, None))
        else:
            change = _compare_scored(pair, old, new)
            if change is None:
                unchanged += 1
            else:
                changes.append(change)

    counts = Counter(change["kind"] for change in changes)
    summary: Summary = {
        "n_cases": len(_case_ids(baseline) | _case_ids(candidate)),
        "n_changes": len(changes),
        "improved": counts["improved"],
        "regressed": counts["regressed"],
        "added": counts["added"],
        "removed": counts["removed"],
        "unchanged": unchanged,
    }

    result: DiffResult = {
        "baseline": _meta(baseline.record),
        "candidate": _meta(candidate.record),
        "summary": summary,
        "changes": changes,
    }
    if baseline.record.dataset_hash != candidate.record.dataset_hash:
        result["dataset_mismatch"] = {
            "baseline_hash": baseline.record.dataset_hash,
            "candidate_hash": candidate.record.dataset_hash,
        }
    return result


def _compare_scored(pair: Pair, old: Score, new: Score) -> Change | None:
    """两侧都有这一对时判 improved/regressed；返回 None 表示计入 unchanged。

    优先级：passed 翻转 > 一侧缺 value > value 幅度。passed 翻转是最硬的信号，
    即使另一侧缺 value 也按翻转算——否则 candidate 的 scorer 崩了（passed=False）
    会被 now_scored 误报成"改善"。
    """
    if old.passed != new.passed:
        return _change(pair, "improved" if new.passed else "regressed", old, new, "passed_flip")
    if old.value is None and new.value is None:
        return None
    if old.value is None or new.value is None:
        scored = new if old.value is None else old
        return _change(pair, "improved" if scored.passed else "regressed", old, new, "now_scored")
    delta = new.value - old.value
    if abs(delta) >= VALUE_DELTA - EPS:
        return _change(pair, "improved" if delta > 0 else "regressed", old, new, "value_only")
    return None


def _pairs(outcome: RunOutcome) -> dict[Pair, Score]:
    return {(score.case_id, score.scorer): score for score in outcome.scores}


def _case_ids(outcome: RunOutcome) -> set[str]:
    # scores 可能比 outputs 多出被跳过的用例，两侧都算，n_cases 才是真实的用例并集。
    return {output.case_id for output in outcome.outputs} | {score.case_id for score in outcome.scores}


def _meta(record: RunRecord) -> RunMeta:
    return {
        "run_id": record.run_id,
        "created_at": record.created_at.isoformat(),
        "git_sha": record.git_sha,
        "model": record.model,
        "n_cases": record.n_cases,
    }


def _change(pair: Pair, kind: Kind, old: Score | None, new: Score | None, note: Note | None) -> Change:
    return {
        "case_id": pair[0],
        "scorer": pair[1],
        "kind": kind,
        "baseline_value": old.value if old is not None else None,
        "candidate_value": new.value if new is not None else None,
        "baseline_passed": old.passed if old is not None else None,
        "candidate_passed": new.passed if new is not None else None,
        "note": note,
    }
