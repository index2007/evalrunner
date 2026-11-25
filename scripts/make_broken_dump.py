"""演示/手工验证用：把回放 dump 里某条决策改坏，供 diff 门禁演示。

用法：
    python scripts/make_broken_dump.py \
        --src datasets/ticket/sut_dump_v1.jsonl \
        --dst runs/clean/broken.jsonl \
        --case t001 --category BILLING

只改 ``extra.decision.category``，其余行原样保留；找不到该 case 直接退 2。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    # cp936 终端下中文提示会抛 UnicodeEncodeError（与 cli.main 同处理）
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="把回放 dump 中一条决策改坏")
    parser.add_argument("--src", required=True, type=Path)
    parser.add_argument("--dst", required=True, type=Path)
    parser.add_argument("--case", required=True, help="case_id，如 t001")
    parser.add_argument("--category", required=True, help="改成哪个类别代码，如 BILLING")
    args = parser.parse_args(argv)

    rows = [json.loads(line) for line in args.src.read_text(encoding="utf-8").splitlines() if line.strip()]
    hit = 0
    for row in rows:
        if row.get("case_id") != args.case:
            continue
        decision = (row.get("extra") or {}).get("decision") or {}
        decision["category"] = args.category
        row.setdefault("extra", {})["decision"] = decision
        hit += 1
    if not hit:
        print(f"error: {args.src} 里没有 case_id={args.case}", file=sys.stderr)
        return 2

    args.dst.parent.mkdir(parents=True, exist_ok=True)
    args.dst.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    print(f"broken: {args.case} -> {args.category}  rows={len(rows)}  out={args.dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
