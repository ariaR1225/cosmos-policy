#!/usr/bin/env python3
"""Convert latency_results_all.txt → a markdown table for OPTIMIZATIONS.md.

Reads the orchestrator's output and emits one consolidated table:

| variant | steps | client_ms | server_s | encode_s | denoise_s | decode_s | dit_runs/skips |

Run:  bin/render_results_markdown.py latency_results_all.txt
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

VARIANT_RE = re.compile(r"^===== summary \(means\) — variant=(\S+) =====$")
HEADER_RE = re.compile(r"^steps\s+\|")
SEP_RE = re.compile(r"^-+\+")


def parse(path: Path):
    rows = []
    cur_variant = None
    in_table = False
    with path.open() as f:
        for line in f:
            line = line.rstrip("\n")
            m = VARIANT_RE.match(line)
            if m:
                cur_variant = m.group(1)
                in_table = False
                continue
            if cur_variant and HEADER_RE.match(line):
                in_table = True
                continue
            if in_table and SEP_RE.match(line):
                continue
            if in_table:
                if not line.strip() or "Done." in line:
                    in_table = False
                    continue
                # split on `|`
                parts = [p.strip() for p in line.split("|")]
                if len(parts) < 6:
                    in_table = False
                    continue
                rows.append({
                    "variant": cur_variant,
                    "steps": parts[0],
                    "client_ms": parts[1],
                    "server_s": parts[2],
                    "encode_s": parts[3],
                    "denoise_s": parts[4],
                    "decode_s": parts[5],
                    "dit": parts[6] if len(parts) > 6 else "n/a/n/a",
                })
    return rows


def main():
    if len(sys.argv) != 2:
        print("usage: render_results_markdown.py latency_results_all.txt", file=sys.stderr)
        sys.exit(2)
    path = Path(sys.argv[1])
    rows = parse(path)
    if not rows:
        print("(no rows parsed)", file=sys.stderr)
        sys.exit(1)

    print("| variant | steps | client (ms) | server (s) | encode (s) | denoise (s) | decode (s) | dit runs/skips |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(
            f"| `{r['variant']}` | {r['steps']} | {r['client_ms']} | "
            f"{r['server_s']} | {r['encode_s']} | {r['denoise_s']} | "
            f"{r['decode_s']} | {r['dit']} |"
        )

    # Brief speedup analysis at the bottom: compare each variant's server_s
    # at 10 steps vs baseline's server_s at 10 steps.
    baseline_by_steps = {
        r["steps"]: r["server_s"]
        for r in rows
        if r["variant"] == "baseline"
    }
    print("\n### Speedup vs baseline (server-side, same step count)\n")
    print("| variant | 10 steps | 5 steps | 2 steps | 1 step |")
    print("|---|---|---|---|---|")
    variants = []
    for r in rows:
        if r["variant"] not in variants:
            variants.append(r["variant"])
    for v in variants:
        cells = [f"`{v}`"]
        for s in ("10", "5", "2", "1"):
            base = baseline_by_steps.get(s)
            cur = next((r["server_s"] for r in rows if r["variant"] == v and r["steps"] == s), None)
            if base in (None, "n/a") or cur in (None, "n/a"):
                cells.append("n/a")
                continue
            try:
                speed = float(base) / float(cur)
                cells.append(f"{speed:.2f}×")
            except (TypeError, ValueError):
                cells.append("n/a")
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
