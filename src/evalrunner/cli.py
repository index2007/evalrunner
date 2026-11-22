"""CLI 骨架。D1 只保证 convert 可用与 --help 正常；run/diff/calibrate 为占位，调用即退出码 2。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__, dataset
from .models import EvalCase

EXIT_NOT_IMPLEMENTED = 2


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
    print(f"{name}: 未实现（D1 只交付契约层）；详见 docs/D1-契约.md §8", file=sys.stderr)
    return EXIT_NOT_IMPLEMENTED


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
    p_run.add_argument("--out", type=Path, default=Path("runs"))
    p_run.set_defaults(func=lambda a: _cmd_placeholder("run"))

    p_diff = sub.add_parser("diff", help="与基线比较出退化清单（D4）")
    p_diff.add_argument("--baseline", required=True)
    p_diff.add_argument("--candidate")
    p_diff.add_argument("--out", type=Path, default=Path("diff.md"))
    p_diff.set_defaults(func=lambda a: _cmd_placeholder("diff"))

    p_cal = sub.add_parser("calibrate", help="人工标注校准实验（D5）")
    p_cal.add_argument("--labels", required=True, type=Path)
    p_cal.add_argument("--out", type=Path, default=Path("calibration.md"))
    p_cal.set_defaults(func=lambda a: _cmd_placeholder("calibrate"))

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
