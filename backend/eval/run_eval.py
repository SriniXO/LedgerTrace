"""Run one eval config on one split (B2.4).

    python -m eval.run_eval --config 00_gold_stub --split tune
    python -m eval.run_eval --config 01_dense_fixed --split tune --retrieval-only   # no LLM calls
    python -m eval.run_eval --config 00_gold_stub --split tune --limit 5            # quick smoke run
    python -m eval.run_eval --config 07_agent --split tune --faithfulness           # + faithfulness (B5.6)

A config with ``agent: true`` answers through the LangGraph agent (B5) instead of one answer call.
Metrics: accuracy, abstention rate, page Recall@5, MRR, p95 latency, LLM tokens, plus accuracy by
question type and by answer kind (numeric vs text gold answer, B4.2) and, with --faithfulness, the
mean faithfulness of the answered questions.
Writes eval/results/{config}_{split}.json (or ..._retrieval.json with --retrieval-only).
Never tune prompts, thresholds or configs on the test split.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import yaml

from app.config import SPLITS_DIR
from app.dataset import load_questions
from app.llm.answer import answer
from eval.retrievers import get_retriever
from eval.scoring import is_numeric_answer, retrieval_metrics, score_answer

EVAL_DIR = Path(__file__).resolve().parent
CONFIGS_DIR = EVAL_DIR / "configs"
RESULTS_DIR = EVAL_DIR / "results"
SPLIT_FILES = {"tune": "tune_50.json", "test": "test_100.json"}


def load_config(name: str) -> dict:
    path = Path(name) if name.endswith(".yaml") else CONFIGS_DIR / f"{name}.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg.setdefault("name", path.stem)
    return cfg


def load_split(split: str) -> list[dict]:
    ids = json.loads((SPLITS_DIR / SPLIT_FILES[split]).read_text(encoding="utf-8"))["ids"]
    by_id = {q["financebench_id"]: q for q in load_questions()}
    return [by_id[i] for i in ids]


def p95(values: list[float]) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return round(s[math.ceil(0.95 * len(s)) - 1], 1)


def mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _retrieved(chunks: list[dict]) -> list[dict]:
    return [{"chunk_id": c.get("chunk_id"), "doc_name": c["doc_name"], "page": c["page"], "score": c.get("score")}
            for c in chunks]


def evaluate_question(q: dict, cfg: dict, retrieve, generate: bool, faithfulness: bool = False) -> dict:
    k = cfg["retrieval"].get("top_k", 5)
    llm = cfg.get("llm", {})
    row = {"id": q["financebench_id"], "question_type": q["question_type"],
           "answer_kind": "numeric" if is_numeric_answer(q["answer"]) else "text"}
    start = time.perf_counter()
    if generate and cfg.get("agent"):
        from app.agent import run_agent  # LangGraph only loads for agent configs

        a = run_agent(q["question"], cfg)
        chunks = a.chunks
        row.update(route=a.kind, parts=a.parts, calcs=a.calcs, retries=a.attempts,
                   unsupported_numbers=a.unsupported, llm_calls=a.llm_calls)
    else:
        chunks = retrieve(q["question"], cfg["retrieval"])[:k]
        a = answer(q["question"], chunks, model=llm.get("model"), max_tokens=llm.get("max_tokens", 2048)) if generate else None
    row["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)  # what a user waits: retrieval + answer
    row.update(retrieved=_retrieved(chunks), **retrieval_metrics(chunks, q["evidence"], k))
    if a is None:
        return row

    s = score_answer(q["question"], q["answer"], a.text, a.abstained, judge_model=llm.get("judge_model"))
    judge_usage = s.pop("judge_usage", {})
    row.update(
        gold=q["answer"],
        prediction=a.text,
        citations=a.citations,
        abstained=a.abstained,
        **s,
        cached=a.cached,
        input_tokens=(a.input_tokens or 0) + judge_usage.get("input_tokens", 0),
        output_tokens=(a.output_tokens or 0) + judge_usage.get("output_tokens", 0),
    )
    if faithfulness and not a.abstained:
        from eval.faithfulness import faithfulness as score_faithfulness

        row["faithfulness"], usage = score_faithfulness(q["question"], a.text, chunks, model=llm.get("judge_model"))
        row["input_tokens"] += usage["input_tokens"]
        row["output_tokens"] += usage["output_tokens"]
    return row


def accuracy_by(rows: list[dict], key: str) -> dict:
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r[key], []).append(r)
    return {g: {"n": len(rs), "accuracy": mean([float(r["correct"]) for r in rs])} for g, rs in sorted(groups.items())}


def summarize(rows: list[dict], generate: bool) -> dict:
    m = {
        "n": len(rows),
        "recall_at_5": mean([r["recall_at_k"] for r in rows]),
        "mrr": mean([r["reciprocal_rank"] for r in rows]),
    }
    if generate:
        fresh = [r["latency_ms"] for r in rows if not r["cached"]]
        m.update(
            accuracy=mean([float(r["correct"]) for r in rows]),
            abstention_rate=mean([float(r["abstained"]) for r in rows]),
            p95_latency_ms=p95(fresh),  # cached answers excluded: they take ~0 ms
            # tokens a fresh run costs (answer + judge); cached rows report their original usage
            input_tokens=sum(r["input_tokens"] for r in rows),
            output_tokens=sum(r["output_tokens"] for r in rows),
            by_question_type=accuracy_by(rows, "question_type"),
            by_answer_kind=accuracy_by(rows, "answer_kind"),
        )
        scored = [r["faithfulness"] for r in rows if r.get("faithfulness") is not None]
        if scored:
            m["faithfulness"] = mean(scored)
    return m


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="config name in eval/configs/ (or a path to a .yaml)")
    ap.add_argument("--split", required=True, choices=SPLIT_FILES)
    ap.add_argument("--retrieval-only", action="store_true", help="only Recall@5 and MRR: no LLM calls")
    ap.add_argument("--limit", type=int, help="only the first N questions (smoke runs)")
    ap.add_argument("--faithfulness", action="store_true", help="also score faithfulness (one more LLM call per answer)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    retrieve = get_retriever(cfg["retriever"])
    questions = load_split(args.split)[: args.limit]
    generate = not args.retrieval_only

    rows = []
    for i, q in enumerate(questions, 1):
        row = evaluate_question(q, cfg, retrieve, generate, args.faithfulness)
        rows.append(row)
        status = f"correct={row['correct']} ({row['method']})" if generate else f"RR={row['reciprocal_rank']:.2f}"
        print(f"[{i}/{len(questions)}] {row['id']} recall={row['recall_at_k']:.2f} {status}", flush=True)

    result = {
        "config": cfg["name"],
        "split": args.split,
        "retrieval_only": args.retrieval_only,
        "limit": args.limit,
        "settings": cfg,
        "metrics": summarize(rows, generate),
        "rows": rows,
    }
    suffix = "_retrieval" if args.retrieval_only else ""
    limit = f"_first{args.limit}" if args.limit else ""
    out = RESULTS_DIR / f"{cfg['name']}_{args.split}{suffix}{limit}.json"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["metrics"], indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
