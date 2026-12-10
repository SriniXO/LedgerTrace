"""Split the 150 FinanceBench questions into 50 tuning / 100 held-out, stratified by question_type.

The split files are committed. Never tune prompts, thresholds or configs on the held-out set.

Usage (from backend/):  python -m scripts.make_splits
"""

import json
import random
import sys
from collections import defaultdict

from app.config import SPLITS_DIR
from app.dataset import load_questions

SEED = 42
TUNE_SIZE = 50


def stratified_split(questions: list[dict], tune_size: int = TUNE_SIZE, seed: int = SEED):
    by_type: dict[str, list[str]] = defaultdict(list)
    for q in questions:
        by_type[q["question_type"]].append(q["financebench_id"])

    rng = random.Random(seed)
    types = sorted(by_type)
    # Allocate tuning slots proportionally; give leftovers to the largest groups.
    quotas = {t: tune_size * len(by_type[t]) // len(questions) for t in types}
    for t in sorted(types, key=lambda t: -len(by_type[t]))[: tune_size - sum(quotas.values())]:
        quotas[t] += 1

    tune, test = [], []
    for t in types:
        ids = sorted(by_type[t])
        rng.shuffle(ids)
        tune += ids[: quotas[t]]
        test += ids[quotas[t] :]
    return sorted(tune), sorted(test)


def main() -> int:
    questions = load_questions()
    tune, test = stratified_split(questions)
    qtype = {q["financebench_id"]: q["question_type"] for q in questions}

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    for name, ids in (("tune_50", tune), ("test_100", test)):
        counts: dict[str, int] = defaultdict(int)
        for i in ids:
            counts[qtype[i]] += 1
        payload = {"seed": SEED, "size": len(ids), "by_question_type": dict(sorted(counts.items())), "ids": ids}
        (SPLITS_DIR / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"{name}: {len(ids)} questions {dict(sorted(counts.items()))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
