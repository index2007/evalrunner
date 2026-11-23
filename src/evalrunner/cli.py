"""CLI 骨架。D1 只保证 convert 可用与 --help 正常；run/diff/calibrate 为占位，调用即退出码 2。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__, dataset
from . import env as envmod
from .cache import JsonlCache
from .diff import diff_runs
from .env import EnvError
from .models import EvalCase
from .provenance import ProvenanceError, assemble, prompt_version_from_file
from .report import render_diff_json, render_diff_markdown, render_run_json, render_run_markdown
from .runner import Runner
from .store import RunExistsError, Store
from .sut import ReplaySUT

EXIT_NOT_IMPLEMENTED = 2
EXIT_REGRESSION = 3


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


def _cmd_placeholder(name: str) -> int:
    print(f"{name}: 未实现；详见 docs/D1-契约.md §8", file=sys.stderr)
    return EXIT_NOT_IMPLEMENTED


def _prompt_version(args: argparse.Namespace) -> str | None:
    if args.prompt_version:
        return args.prompt_version
    if args.prompt_file:
        return prompt_version_from_file(args.prompt_file)
    return None


def _build_scorers(args: argparse.Namespace, env: dict[str, str], cache):
    from .clients.embed import EmbeddingClient
    from .clients.judge import JudgeClient
    from .scorers.judge import PROMPT_VERSION, JudgeScorer
    from .scorers.keyword import KeywordScorer
    from .scorers.semantic import SemanticScorer

    scorers = [KeywordScorer()]
    if not args.no_embedding:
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
    if not args.no_judge:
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
    return scorers


def _cmd_run(args: argparse.Namespace) -> int:
    cases = dataset.load_cases(args.dataset)
    if args.sut != "oncall-replay":
        print(f"未知 SUT：{args.sut}（当前只有 oncall-replay）", file=sys.stderr)
        return EXIT_NOT_IMPLEMENTED
    if not args.results:
        print("oncall-replay 需要 --results 指向 oncall --dump-results 的 JSONL", file=sys.stderr)
        return EXIT_NOT_IMPLEMENTED

    sut = ReplaySUT(args.results, variant=args.variant)
    variants = sut.available_variants()
    if args.variant is not None and args.variant not in variants:
        print(
            f"dump 里没有档位 {args.variant!r}；可选：{variants}",
            file=sys.stderr,
        )
        return EXIT_NOT_IMPLEMENTED
    if args.variant is None and len(variants) > 1:
        print(
            f"dump 里有多个档位 {variants}，请用 --variant 指定一个",
            file=sys.stderr,
        )
        return EXIT_NOT_IMPLEMENTED

    env = envmod.load_env(*([args.env_file] + ([args.oncall_env_file] if args.oncall_env_file else [])))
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
    print(f"sut:    {record.sut}  variant={args.variant}  cases={record.n_cases}  errors={record.n_errors}")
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


def _cmd_diff(args: argparse.Namespace) -> int:
    with Store(args.db) as store:
        candidate = args.candidate
        if candidate is None:
            others = [r["run_id"] for r in store.list_runs() if r["run_id"] != args.baseline]
            if not others:
                print("DB 里没有可对比的候选 run，请用 --candidate 指定", file=sys.stderr)
                return EXIT_NOT_IMPLEMENTED
            candidate = others[-1]
        result = diff_runs(store, args.baseline, candidate)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json_path = out.with_suffix(".json")
    out.write_text(render_diff_markdown(result), encoding="utf-8")
    json_path.write_text(render_diff_json(result), encoding="utf-8")

    summary = result["summary"]
    print(f"baseline: {args.baseline}  ->  candidate: {candidate}")
    print(
        f"improved={summary['improved']}  regressed={summary['regressed']}  "
        f"added={summary['added']}  removed={summary['removed']}  unchanged={summary['unchanged']}"
    )
    for change in result["changes"]:
        if change["kind"] == "regressed":
            print(
                f"  REGRESSED {change['case_id']}  {change['scorer']}"
                f"  {change['baseline_value']} -> {change['candidate_value']}"
            )
    print(f"md: {out}  json: {json_path}")
    if args.fail_on_regression and summary["regressed"]:
        return EXIT_REGRESSION
    return 0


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
    p_run.add_argument("--sut", required=True, help="适配器名，如 oncall-replay")
    p_run.add_argument("--results", type=Path, help="replay 用的 dump JSONL")
    p_run.add_argument("--variant", help="dump 里的档位名（bm25/vector/hybrid/hybrid_rerank/full）")
    p_run.add_argument("--out", type=Path, default=Path("runs"), help="输出目录（默认 runs/，DB 放这里）")
    p_run.add_argument("--db", type=Path, help="显式指定 SQLite 路径，默认 <out>/eval.db")
    p_run.add_argument("--cache", type=Path, default=Path(".cache/scorers.jsonl"), help="scorer 缓存 JSONL")
    p_run.add_argument("--env-file", type=Path, default=Path(".secrets/evalrunner.env"))
    p_run.add_argument("--oncall-env-file", help="可选：再叠加 oncall 的 env（仅补缺键）")
    p_run.add_argument("--threshold", type=float, default=0.70, help="语义 scorer 判定阈值")
    p_run.add_argument("--max-workers", type=int, default=4)
    p_run.add_argument("--retries", type=int, default=1)
    p_run.add_argument("--run-id", help="自定义 run_id；默认 <时间戳>-<sut>-<git_sha[:7]>")
    p_run.add_argument("--judge-model")
    p_run.add_argument("--no-judge", action="store_true", help="不跑 judge（省时间，CI 用）")
    p_run.add_argument("--no-embedding", action="store_true", help="不跑语义 scorer")
    p_run.add_argument("--no-keyword-first", action="store_true", help="judge 不使用关键词先判")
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
    p_diff.add_argument("--candidate", help="候选 run_id；缺省取 DB 里最新的另一个 run")
    p_diff.add_argument("--db", type=Path, default=Path("runs/eval.db"))
    p_diff.add_argument("--out", type=Path, default=Path("diff.md"), help="Markdown 输出；json 同名 .json")
    p_diff.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="有退化时退出码 3（CI 用）",
    )
    p_diff.set_defaults(func=_cmd_diff)

    p_cal = sub.add_parser("calibrate", help="人工标注校准实验（D5）")
    p_cal.add_argument("--labels", required=True, type=Path)
    p_cal.add_argument("--out", type=Path, default=Path("calibration.md"))
    p_cal.set_defaults(func=lambda a: _cmd_placeholder("calibrate"))

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (EnvError, ProvenanceError, RunExistsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
