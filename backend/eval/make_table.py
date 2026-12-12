"""Build the ablation table from eval/results/*.json (B3.2).

    python -m eval.make_table --split tune

Writes eval/results/ablation_{split}.md and .csv, one row per config, sorted by config name.
The markdown also has accuracy by question type and by answer kind (numeric vs text gold, B4.2).
A full run supplies every metric; a --retrieval-only run fills Recall@5 and MRR if there is no full run.
Smoke runs made with --limit are skipped.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from eval.run_eval import RESULTS_DIR

COLUMNS = ["config", "n", "accuracy", "abstention_rate", "recall_at_5", "mrr", "faithfulness", "p95_latency_ms",
           "input_tokens", "output_tokens"]
BREAKDOWNS = ["by_question_type", "by_answer_kind"]


def collect(results_dir: Path, split: str) -> list[dict]:
    rows: dict[str, dict] = {}
    # retrieval-only first, so a full run of the same config overwrites its metrics
    files = sorted(results_dir.glob(f"*_{split}*.json"), key=lambda p: not p.stem.endswith("_retrieval"))
    for path in files:
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("split") != split or result.get("limit"):
            continue
        row = rows.setdefault(result["config"], {"config": result["config"]})
        row.update({k: v for k, v in result["metrics"].items() if v is not None})
    return [rows[name] for name in sorted(rows)]


def _cell(v):
    return "" if v is None else f"{v:.3f}" if isinstance(v, float) and v <= 1 else str(v)


def _table(columns: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)] + \
        ["| " + " | ".join(_cell(v) for v in r) + " |" for r in rows]


def to_markdown(rows: list[dict]) -> str:
    lines = _table(COLUMNS, [[r.get(c) for c in COLUMNS] for r in rows])
    groups = sorted({g for r in rows for b in BREAKDOWNS for g in r.get(b, {})})
    with_breakdown = [r for r in rows if any(r.get(b) for b in BREAKDOWNS)]
    if groups and with_breakdown:
        lines += ["", "Accuracy by question type and answer kind (n in brackets):", ""]
        lines += _table(["config", *groups], [
            [r["config"], *[_by(r, g) for g in groups]] for r in with_breakdown])
    return "\n".join(lines) + "\n"


def _by(row: dict, group: str) -> str:
    for b in BREAKDOWNS:
        cell = row.get(b, {}).get(group)
        if cell:
            return f"{_cell(cell['accuracy'])} ({cell['n']})"
    return ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=["tune", "test"])
    args = ap.parse_args(argv)

    rows = collect(RESULTS_DIR, args.split)
    if not rows:
        print(f"no full results for split {args.split!r} in {RESULTS_DIR}", file=sys.stderr)
        return 1

    md = RESULTS_DIR / f"ablation_{args.split}.md"
    md.write_text(to_markdown(rows), encoding="utf-8")
    with open(RESULTS_DIR / f"ablation_{args.split}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(md.read_text(encoding="utf-8"))
    print(f"wrote {md} and .csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
