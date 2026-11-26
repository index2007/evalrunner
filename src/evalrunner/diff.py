"""baseline diff：按 (case_id, scorer) 配对比较两个 run，产出报告层唯一依赖的 dict。

为什么把比较语义压在这一层：报告只需要吃 dict，不 import Store；None、阈值、passed 翻转
优先级这些口径集中在这里，改判定规则时只改一处，报告两端不会各写一份。
"""

from __future__ import annotations

from typing import Literal, NotRequired, TypedDict

from evalrunner.models import RunRecord, Score
from evalrunner.runner import RunOutcome
from evalrunner.store import Store

# 0.05 是"分数变化值得记一笔"的最小幅度；1e-9 吃掉 0.55-0.5 这类二进制误差，
# 否则边界值会被判成 unchanged。
VALUE_DELTA = 0.05
EPS = 1e-9

# 只有这两种 detail 形态算"该有判定却没有"：scorer 抛异常（error）或 SUT 交了空答案
# （语义 scorer 的 empty_output）。must_abstain / no_answer_terms / no_gold_label 是
# 真不适用，不在这个集合里。
BROKEN_REASONS = frozenset({"empty_output"})

Kind = Literal["improved", "regressed", "added", "removed", "unscored"]
Note = Literal["passed_flip", "value_only", "now_scored", "now_unscored"]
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
    # candidate 侧该有判定却没有（scorer 崩了 / SUT 空输出）。这些条目不算“不适用”，
    # 报告要单列、门禁要拦住，否则评分体系整段宕机时 CI 会变绿。
    broken: bool


class Summary(TypedDict):
    n_cases: int
    n_changes: int
    improved: int
    regressed: int
    # baseline 侧没有判定、candidate 侧有：新开的口径，既不算改善也不算退化。
    now_scored: int
    unscored: int
    # 判定缺失（疑似故障），与 unscored 互斥。
    broken: int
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


def _is_broken(score: Score) -> bool:
    """candidate 侧这条判定是不是“该有分却没有”。

    ``value=None`` 有两种来源，混在一起会让门禁在评分体系宕机时放行：
    - 真不适用（must_abstain / 无 gold 关键词 / 无 answer_terms）→ 不是故障；
    - scorer 崩了（``detail.error``）或 SUT 交白卷（``detail.reason == "empty_output"``）→ 是故障。
    """
    if score.value is not None:
        return False
    detail = score.detail or {}
    if detail.get("error"):
        return True
    return detail.get("reason") in BROKEN_REASONS


def diff_runs(store: Store, baseline_id: str, candidate_id: str) -> DiffResult:
    """比较两个 run，返回契约 §2 的 dict。

    added/removed 的缺侧 value 与 passed 记 None——报告层要靠它区分"没有这个判定"和
    "判定为 false"，用 False 填会把新增用例算成回归。

    ``broken`` 与 ``unscored`` 互斥：判定缺失不是“不适用”，门禁必须能据此拒绝放行。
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

    broken = [change for change in changes if change["broken"]]
    scored = [change for change in changes if not change["broken"]]
    improved = [c for c in scored if c["kind"] == "improved" and c["note"] != "now_scored"]
    regressed = [c for c in scored if c["kind"] == "regressed" and c["note"] != "now_scored"]
    newly_scored = [change for change in changes if change["note"] == "now_scored"]
    unscored = [c for c in scored if c["kind"] == "unscored"]
    summary: Summary = {
        "n_cases": len(_case_ids(baseline) | _case_ids(candidate)),
        "n_changes": len(changes),
        "improved": len(improved),
        "regressed": len(regressed),
        "now_scored": len(newly_scored),
        "unscored": len(unscored),
        "broken": len(broken),
        "added": sum(1 for change in changes if change["kind"] == "added"),
        "removed": sum(1 for change in changes if change["kind"] == "removed"),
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
    """两侧都有这一对时判 improved/regressed/unscored；返回 None 表示计入 unchanged。

    优先级：candidate 侧变不适用 > baseline 侧没有判定 > passed 翻转 > value 幅度。
    baseline 侧 value 为 None 说明这条判定是新开的口径（now_scored），既不算改善也不算退化，
    所以必须排在 passed 翻转之前判——否则“新判定且通过”会被记成 passed_flip。
    """
    old_value, new_value = old.value, new.value
    if new_value is None:
        # candidate 侧没有分数：两侧都缺 → 未变；只有 baseline 有 → 该 scorer 不再适用。
        if old_value is None:
            return None
        return _change(pair, "unscored", old, new, "now_unscored")
    if old_value is None:
        # 新获得的判定：按 candidate 的 passed 记 improved/regressed，但 note 固定 now_scored，
        # 汇总与门禁都不把它算成改善或退化（报告单列）。
        return _change(pair, "improved" if new.passed else "regressed", old, new, "now_scored")
    if old.passed != new.passed:
        return _change(pair, "improved" if new.passed else "regressed", old, new, "passed_flip")
    delta = new_value - old_value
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
        "broken": new is not None and _is_broken(new),
    }
