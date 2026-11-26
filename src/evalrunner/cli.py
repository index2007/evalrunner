"""CLI 骨架：convert / run / diff / calibrate 四个子命令，全部离线可测。"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from evalrunner import __version__, dataset
from evalrunner import env as envmod
from evalrunner.cache import JsonlCache
from evalrunner.calibration import (
    DEFAULT_THRESHOLDS,
    cos_rows,
    judge_stability,
    render_calibration_markdown,
    threshold_sweep,
)
from evalrunner.defaults import DEFAULT_THRESHOLD
from evalrunner.diff import DiffResult, diff_runs
from evalrunner.env import EnvError
from evalrunner.models import EvalCase
from evalrunner.protocol import Scorer
from evalrunner.provenance import ProvenanceError, assemble, prompt_version_from_file
from evalrunner.report import render_diff_json, render_diff_markdown, render_run_json, render_run_markdown
from evalrunner.runner import Runner
from evalrunner.store import RunExistsError, Store
from evalrunner.sut import ReplaySUT
from evalrunner.sut_http import AskSSESUT, write_replay_dump
from evalrunner.sut_jsonl import JsonlReplaySUT

EXIT_NOT_IMPLEMENTED = 2
EXIT_REGRESSION = 3
# 4：门禁无法信任这次比较——判定缺失（scorer 崩了 / SUT 空输出），或两次 run 不可比
# （数据集换了、有判定消失）。它不是“质量退化”，但同样不能放行。
EXIT_UNRELIABLE = 4
DEFAULT_ENV_FILE = Path(".secrets/evalrunner.env")

# --scorers 可选值；label_exact 只在显式要求时加入（oncall 的 dump 没有 decision，默认加会让报告多出全是 None 的行）
_KNOWN_SCORERS = ("keyword_hit", "semantic_sim", "llm_judge", "label_exact")


def _scorer_list(raw: str) -> list[str]:
    names = [x.strip() for x in raw.split(",") if x.strip()]
    unknown = [x for x in names if x not in _KNOWN_SCORERS]
    if unknown:
        raise argparse.ArgumentTypeError(f"未知 scorer：{', '.join(unknown)}；可选：{', '.join(_KNOWN_SCORERS)}")
    if not names:
        raise argparse.ArgumentTypeError("--scorers 不能为空")
    return names


def _cmd_convert(args: argparse.Namespace) -> int:
    cases: list[EvalCase] = dataset.load_raw(args.raw)
    written = dataset.write_cases(args.out, cases)
    ledger_state = dataset.sync_id_ledger(args.ids, cases)

    positives = sum(1 for c in cases if not c.expected.must_abstain)
    negatives = written - positives
    print(f"cases: {written}  (positive {positives} / must_abstain {negatives})")
    print(f"out:   {args.out}")
    print(f"dataset_hash: {dataset.dataset_hash(cases)}")
    print(f"ids:   ledger={args.ids} added={len(ledger_state['added'])}")
    if ledger_state["retired"]:
        print(f"IDS RETIRED (账本保留，不删除): {', '.join(ledger_state['retired'])}")
    return 0


def _prompt_version(args: argparse.Namespace) -> str | None:
    version: str | None = args.prompt_version
    if version:
        return version
    if args.prompt_file:
        return prompt_version_from_file(args.prompt_file)
    return None


def _build_scorers(args: argparse.Namespace, env: dict[str, str], cache):
    from evalrunner.clients.embed import EmbeddingClient
    from evalrunner.clients.judge import JudgeClient
    from evalrunner.scorers.abstain import AbstainScorer
    from evalrunner.scorers.judge import PROMPT_VERSION, JudgeScorer
    from evalrunner.scorers.keyword import KeywordScorer
    from evalrunner.scorers.label import LabelExactScorer
    from evalrunner.scorers.semantic import SemanticScorer

    # 缺省（不传 --scorers）保持原有四件套；显式给了就只跑点名的那些
    wanted: list[str] | None = getattr(args, "scorers", None)

    def wants(name: str) -> bool:
        return wanted is None or name in wanted

    scorers: list[Scorer] = []
    if wants("keyword_hit"):
        scorers.append(KeywordScorer())
    if wants("semantic_sim") and not args.no_embedding:
        envmod.require(env, "SF_API_KEY", "SF_BASE_URL", "EMBED_MODEL")
        scorers.append(
            SemanticScorer(
                EmbeddingClient(
                    api_key=env["SF_API_KEY"],
                    base_url=env["SF_BASE_URL"],
                    model=env["EMBED_MODEL"],
                    cache=cache,
                ),
                threshold=args.threshold,
            )
        )
    if wants("llm_judge") and not args.no_judge:
        envmod.require(env, "GLM_API_KEY", "GLM_BASE_URL")
        scorers.append(
            JudgeScorer(
                JudgeClient(
                    api_key=env["GLM_API_KEY"],
                    base_url=env["GLM_BASE_URL"],
                    model=args.judge_model or env.get("JUDGE_MODEL", "glm-5.3-flash"),
                    cache=cache,
                    prompt_version=PROMPT_VERSION,
                ),
                keyword_first=not args.no_keyword_first,
            )
        )
    if wanted is not None and "label_exact" in wanted:
        scorers.append(LabelExactScorer())
    # 拒答样本只由它判；缺了它，must_abstain 的 10 条就没有任何 scorer 有 valid 值。
    # 它不联网、不花钱，所以无论 --scorers 怎么点都补上。
    scorers.append(AbstainScorer())
    return scorers


def _build_sut(args: argparse.Namespace):
    """按 --sut 组装适配器。两种 SUT 共用同一个 run_one 契约。"""
    if args.sut == "oncall-replay":
        if not args.results:
            print("oncall-replay 需要 --results 指向 oncall --dump-results 的 JSONL", file=sys.stderr)
            return None
        sut = ReplaySUT(args.results, variant=args.variant)
        variants = sut.available_variants()
        if args.variant is not None and args.variant not in variants:
            print(f"dump 里没有档位 {args.variant!r}；可选：{variants}", file=sys.stderr)
            return None
        if args.variant is None and len(variants) > 1:
            print(f"dump 里有多个档位 {variants}，请用 --variant 指定一个", file=sys.stderr)
            return None
        return sut
    if args.sut == "jsonl-replay":
        if not args.results:
            print("jsonl-replay 需要 --results 指向 schema v1 的 dump JSONL", file=sys.stderr)
            return None
        if not args.results.exists():
            print(f"dump 不存在：{args.results}", file=sys.stderr)
            return None
        return JsonlReplaySUT(args.results)
    if args.sut == "oncall-ask-sse":
        return AskSSESUT(
            args.base_url,
            top_n=args.top_n,
            resolve_hits=args.resolve_hits,
            timeout=args.http_timeout,
        )
    print(f"未知 SUT：{args.sut}（可选 oncall-replay / oncall-ask-sse / jsonl-replay）", file=sys.stderr)
    return None


def _cmd_run(args: argparse.Namespace) -> int:
    cases = dataset.load_cases(args.dataset)
    sut = _build_sut(args)
    if sut is None:
        return EXIT_NOT_IMPLEMENTED

    env_files: list[Path] = []
    if args.env_file.exists():
        env_files.append(args.env_file)
    elif args.env_file != DEFAULT_ENV_FILE:
        # 显式指了不存在的文件要报错；缺省的 .secrets/ 不存在是正常情况（CI / 新克隆）
        print(f"env 文件不存在：{args.env_file}", file=sys.stderr)
        return EXIT_NOT_IMPLEMENTED
    if args.oncall_env_file:
        env_files.append(args.oncall_env_file)
    env = envmod.load_env(*env_files)
    judge_model = args.judge_model or env.get("JUDGE_MODEL", "glm-5.3-flash")
    provenance = assemble(
        cases=cases,
        repo=args.repo,
        sidecar=args.sidecar,
        git_sha=args.git_sha,
        model=args.model,
        temperature=args.temperature,
        prompt_version=_prompt_version(args),
        judge_model=judge_model,
    )

    cache = JsonlCache(args.cache)
    outcome = Runner(
        sut,
        _build_scorers(args, env, cache),
        max_workers=args.max_workers,
        retries=args.retries,
        run_id=args.run_id,
    ).run(cases, provenance)

    if args.dump:
        written = write_replay_dump(outcome.outputs, args.dump, variant=args.dump_variant)
        print(f"dump:   {args.dump}  ({written} 行，variant={args.dump_variant})")

    db_path = args.db or (args.out / "eval.db")
    with Store(db_path) as store:
        store.save_run(outcome)

    record = outcome.record
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    record_json = record.model_dump(mode="json")
    report_md = out_dir / "run.md"
    report_json = out_dir / "run.json"
    report_md.write_text(render_run_markdown(record_json), encoding="utf-8")
    report_json.write_text(
        render_run_json(record_json, [s.model_dump(mode="json") for s in outcome.scores]),
        encoding="utf-8",
    )

    print(f"run_id: {record.run_id}")
    print(f"sut:    {record.sut}  variant={args.variant or '-'}  cases={record.n_cases}  errors={record.n_errors}")
    for name in record.scorer_versions:
        print(
            f"  {name:14s} pass_rate={record.totals[f'{name}.pass_rate']:.3f}"
            f"  mean_value={record.totals[f'{name}.mean_value']:.3f}"
            f"  scored={int(record.totals[f'{name}.scored'])}"
        )
    print(f"cost:   ¥{record.cost_cny:.4f}   elapsed={record.totals['elapsed_s']:.1f}s")
    print(f"cache:  {cache.stats()}")
    print(f"db:     {db_path}  report: {report_md.name} / {report_json.name}")
    return 0


def _diff_outputs(out: Path) -> tuple[Path, Path]:
    """--out 既可给目录（写 <dir>/diff.md + diff.json），也可给文件（同名 .json）。

    与 `run` 的 --out 口径对齐：那边是目录，这里以前只认文件，传目录会去写一个同名文件，
    目录已存在时直接 PermissionError。
    """
    if out.is_dir() or out.suffix == "":
        out.mkdir(parents=True, exist_ok=True)
        return out / "diff.md", out / "diff.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    return out, out.with_suffix(".json")


def _cmd_diff(args: argparse.Namespace) -> int:
    implicit = args.candidate is None
    if implicit and args.fail_on_regression:
        # CI 门禁比错基线比不报错更糟：宁可直接拒绝，也不猜"最新那个 run"
        print("error: --fail-on-regression 必须显式传 --candidate（隐式选择容易比错基线）", file=sys.stderr)
        return EXIT_NOT_IMPLEMENTED
    with Store(args.db) as store:
        candidate = args.candidate
        if candidate is None:
            others = [r["run_id"] for r in store.list_runs() if r["run_id"] != args.baseline]
            if not others:
                print("DB 里没有可对比的候选 run，请用 --candidate 指定", file=sys.stderr)
                return EXIT_NOT_IMPLEMENTED
            candidate = others[-1]
            print(
                f"warning: 未指定 --candidate，隐式选了 {candidate}（DB 里最新的另一个 run）；CI 请显式指定",
                file=sys.stderr,
            )
        result = diff_runs(store, args.baseline, candidate)

    md_path, json_path = _diff_outputs(Path(args.out))
    note = "候选 run 为隐式选择（未传 `--candidate`）；CI 请显式指定，避免比错基线。" if implicit else ""
    md_path.write_text(render_diff_markdown(result, candidate_note=note), encoding="utf-8")
    json_path.write_text(render_diff_json(result), encoding="utf-8")

    summary = result["summary"]
    marker = "  [隐式]" if implicit else ""
    print(f"baseline: {args.baseline}  ->  candidate: {candidate}{marker}")
    print(
        f"improved={summary['improved']}  regressed={summary['regressed']}  "
        f"now_scored={summary.get('now_scored', 0)}  unscored={summary['unscored']}  "
        f"broken={summary.get('broken', 0)}  added={summary['added']}  "
        f"removed={summary['removed']}  unchanged={summary['unchanged']}"
    )
    for change in result["changes"]:
        if change["kind"] == "regressed" and change.get("note") != "now_scored":
            print(
                f"  REGRESSED {change['case_id']}  {change['scorer']}"
                f"  {change['baseline_value']} -> {change['candidate_value']}"
            )
    for change in result["changes"]:
        if change.get("broken"):
            print(f"  BROKEN {change['case_id']}  {change['scorer']}  （判定缺失，见报告「判定缺失」一节）")
    print(f"md: {md_path}  json: {json_path}")

    if args.fail_on_regression:
        if summary["regressed"]:
            return EXIT_REGRESSION
        blocked = _unreliable_reasons(result)
        if blocked:
            for reason in blocked:
                print(f"error: {reason}", file=sys.stderr)
            return EXIT_UNRELIABLE
    return 0


def _unreliable_reasons(result: DiffResult) -> list[str]:
    """门禁的第二道判据：这次比较本身是不是可信。

    失真路径比“退化”更隐蔽：scorer 崩了记成不适用、候选少跑了一个 scorer、
    拿错数据集——它们的 regressed 都可能是 0。
    """
    summary = result["summary"]
    reasons: list[str] = []
    if summary.get("broken"):
        reasons.append(f"{summary['broken']} 条判定缺失（scorer 崩溃或 SUT 空输出），不是“不适用”")
    if summary["removed"]:
        reasons.append(f"{summary['removed']} 条判定在 candidate 侧消失（少了 scorer 或少了用例）")
    mismatch = result.get("dataset_mismatch")
    if mismatch:
        reasons.append(
            f"两次运行的数据集不同：{mismatch['baseline_hash'][:12]} → {mismatch['candidate_hash'][:12]}，对比口径已变"
        )
    return reasons


def _parse_thresholds(raw: str | None) -> list[float]:
    """--thresholds 走逗号分隔而不是 argparse nargs：命令行里一眼能看出扫了哪几档。"""
    if not raw:
        return list(DEFAULT_THRESHOLDS)
    values = [float(part.strip()) for part in raw.split(",") if part.strip()]
    if not values:
        raise ValueError(f"--thresholds 解析为空：{raw!r}")
    return values


def _load_labels(path: Path) -> dict[str, str]:
    """标注校对：review_tier 非空则覆盖 tier_pre（空=维持预标），与 docs/D5-标注说明.md §7 的流程一致。"""
    labels: dict[str, str] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            case_id = (row.get("case_id") or "").strip()
            if not case_id:
                continue
            tier = (row.get("review_tier") or "").strip() or (row.get("tier_pre") or "").strip()
            if tier:
                labels[case_id] = tier
    return labels


def _cmd_calibrate(args: argparse.Namespace) -> int:
    """D5：扫语义阈值 + 汇总 judge 重复判定，产出 calibration.md。

    校准只读 DB；不重跑 embedding / judge，所以标注或阈值改了可以反复重算。
    """
    try:
        thresholds = _parse_thresholds(args.thresholds)

        with Store(args.db) as store:
            runs = store.list_runs()
            if args.run_id is None:
                if not runs:
                    print("DB 里没有任何 run，请先跑 evalrunner run 或用 --run-id 指定", file=sys.stderr)
                    return EXIT_NOT_IMPLEMENTED
                run_id = runs[-1]["run_id"]
            else:
                if args.run_id not in {row["run_id"] for row in runs}:
                    print(f"DB 里没有这个 run：{args.run_id}", file=sys.stderr)
                    return EXIT_NOT_IMPLEMENTED
                run_id = args.run_id
            scores = store.scores_for(run_id)

        labels: dict[str, str] | None = None
        if args.labels is not None:
            if not args.labels.exists():
                print(f"labels 文件不存在：{args.labels}", file=sys.stderr)
                return 1
            labels = _load_labels(args.labels)

        stability: dict | None = None
        if args.stability is not None:
            if not args.stability.exists():
                print(f"stability 文件不存在：{args.stability}", file=sys.stderr)
                return 1
            data = json.loads(args.stability.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError(f"stability JSON 顶层必须是对象：{args.stability}")
            stability = judge_stability(data, labels)

        rows = cos_rows(scores)
        sweep = threshold_sweep(rows, thresholds)

        meta: dict = {
            "run_id": run_id,
            "db": str(args.db),
            "n_scores": len(scores),
            "scored": len(rows),
            "default_threshold": DEFAULT_THRESHOLD,
        }
        if args.stability is not None:
            meta["stability_file"] = str(args.stability)
        if args.labels is not None:
            meta["labels_file"] = str(args.labels)

        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_calibration_markdown(sweep, stability, meta), encoding="utf-8")

        print(f"scored={len(rows)}")
        print("sweep: " + " ".join(f"{item['threshold']:.3f}={item['passed']}" for item in sweep))
        if stability is not None:
            print(f"stable={stability['stable']}/{stability['n_cases']}")
        print(f"md: {out}")
        return 0
    except (KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evalrunner",
        description="轻量 LLM 评测/回归：JSONL 用例 → 多 scorer → SQLite → baseline diff",
    )
    parser.add_argument("--version", action="version", version=f"evalrunner {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_convert = sub.add_parser("convert", help="raw JSONL → EvalCase JSONL（D1）")
    p_convert.add_argument("--raw", required=True, type=Path, help="oncall 原始用例 JSONL")
    p_convert.add_argument("--out", required=True, type=Path, help="输出 EvalCase JSONL")
    p_convert.add_argument("--ids", type=Path, default=Path("datasets/case_ids.txt"), help="case_id 账本（只增）")
    p_convert.set_defaults(func=_cmd_convert)

    p_run = sub.add_parser("run", help="跑数据集打分落库（D3）")
    p_run.add_argument("--dataset", required=True, type=Path)
    p_run.add_argument("--sut", required=True, help="适配器名：oncall-replay / oncall-ask-sse / jsonl-replay")
    p_run.add_argument("--results", type=Path, help="replay 用的 dump JSONL（oncall 或 schema v1）")
    p_run.add_argument("--variant", help="dump 里的档位名（bm25/vector/hybrid/hybrid_rerank/full）")
    p_run.add_argument("--base-url", default="http://127.0.0.1:8017", help="oncall-ask-sse 的服务地址")
    p_run.add_argument("--top-n", type=int, help="oncall-ask-sse 的 top_n（缺省按服务端配置）")
    p_run.add_argument(
        "--resolve-hits",
        action="store_true",
        help="oncall-ask-sse：逐条查 /v1/sources 把 hit_chunk_ids 还原成 URL（池级 recall 需要）",
    )
    p_run.add_argument("--http-timeout", type=float, default=180.0, help="oncall-ask-sse 的超时秒数")
    p_run.add_argument("--dump", type=Path, help="把 SUT 输出写成 ReplaySUT 可回放的 JSONL")
    p_run.add_argument("--dump-variant", default="http", help="--dump 写出的 variant 名，回放时用同一名字")
    p_run.add_argument("--out", type=Path, default=Path("runs"), help="输出目录（默认 runs/，DB 放这里）")
    p_run.add_argument("--db", type=Path, help="显式指定 SQLite 路径，默认 <out>/eval.db")
    p_run.add_argument("--cache", type=Path, default=Path(".cache/scorers.jsonl"), help="scorer 缓存 JSONL")
    p_run.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    p_run.add_argument("--oncall-env-file", help="可选：再叠加 oncall 的 env（仅补缺键）")
    p_run.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="语义 scorer 判定阈值")
    p_run.add_argument("--max-workers", type=int, default=4, help="SUT 与打分的并发上限；1 为串行")
    p_run.add_argument("--retries", type=int, default=1)
    p_run.add_argument("--run-id", help="自定义 run_id；默认 <时间戳>-<sut>-<git_sha[:7]>")
    p_run.add_argument("--judge-model")
    p_run.add_argument("--no-judge", action="store_true", help="不跑 judge（省时间，CI 用）")
    p_run.add_argument("--no-embedding", action="store_true", help="不跑语义 scorer")
    p_run.add_argument("--no-keyword-first", action="store_true", help="judge 不使用关键词先判")
    p_run.add_argument(
        "--scorers",
        type=_scorer_list,
        help="只跑点名的 scorer（逗号分隔）；可选 keyword_hit/semantic_sim/llm_judge/label_exact，abstain_guard 总会加上",
    )
    p_run.add_argument("--repo", type=Path, help="被测仓库路径（只读 .git 取 HEAD sha）")
    p_run.add_argument("--sidecar", type=Path, help="oncall 的 report_*.json，取 model/temperature")
    p_run.add_argument("--git-sha")
    p_run.add_argument("--model")
    p_run.add_argument("--temperature", type=float)
    p_run.add_argument("--prompt-version")
    p_run.add_argument("--prompt-file", type=Path, help="对文件内容求 sha256 前 12 位作为 prompt 版本")
    p_run.set_defaults(func=_cmd_run)

    p_diff = sub.add_parser("diff", help="与基线比较出退化清单（D4）")
    p_diff.add_argument("--baseline", required=True, help="基线 run_id")
    p_diff.add_argument(
        "--candidate",
        help="候选 run_id；缺省取 DB 里最新的另一个 run 并打印警示（--fail-on-regression 时必须显式给）",
    )
    p_diff.add_argument("--db", type=Path, default=Path("runs/eval.db"))
    p_diff.add_argument("--out", type=Path, default=Path("diff.md"), help="Markdown 输出；json 同名 .json")
    p_diff.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="有退化时退出码 3（CI 用）",
    )
    p_diff.set_defaults(func=_cmd_diff)

    p_cal = sub.add_parser("calibrate", help="人工标注校准实验（D5）")
    p_cal.add_argument("--db", type=Path, default=Path("runs/eval.db"))
    p_cal.add_argument("--run-id", help="要看哪个 run；缺省取 DB 里最新的一条")
    p_cal.add_argument("--thresholds", help="逗号分隔的阈值，缺省 0.50..0.90 步长 0.05")
    p_cal.add_argument("--stability", type=Path, help="judge 重复判定 JSON")
    p_cal.add_argument("--labels", type=Path, help="人工标注 CSV（review_tier 优先于 tier_pre）")
    p_cal.add_argument("--out", type=Path, default=Path("calibration.md"))
    p_cal.set_defaults(func=_cmd_calibrate)

    return parser


def main(argv: list[str] | None = None) -> int:
    # Windows 控制台默认 cp936：报告里的「¥」和中文会直接 UnicodeEncodeError，先统一成 UTF-8
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (EnvError, ProvenanceError, RunExistsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyError as exc:  # run_id 不存在：给一行提示，别甩 traceback
        print(f"error: {exc.args[0] if exc.args else exc}", file=sys.stderr)
        return 1
