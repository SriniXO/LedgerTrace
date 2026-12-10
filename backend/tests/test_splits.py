import json

import pytest

from app.config import QUESTIONS_FILE, SPLITS_DIR
from scripts.make_splits import stratified_split


def _fake_questions():
    types = ["metrics-generated", "domain-relevant", "novel-generated"]
    return [{"financebench_id": f"id_{t}_{i}", "question_type": t} for t in types for i in range(50)]


def test_split_sizes_and_balance():
    tune, test = stratified_split(_fake_questions())
    assert len(tune) == 50 and len(test) == 100
    assert not set(tune) & set(test)
    for t in ["metrics-generated", "domain-relevant", "novel-generated"]:
        assert sum(t in i for i in tune) in (16, 17)


def test_split_is_deterministic():
    assert stratified_split(_fake_questions()) == stratified_split(_fake_questions())


@pytest.mark.data
@pytest.mark.skipif(not (SPLITS_DIR / "test_100.json").exists() or not QUESTIONS_FILE.exists(),
                    reason="run scripts.make_splits first")
def test_committed_splits_match_generator():
    from app.dataset import load_questions

    tune, test = stratified_split(load_questions())
    assert json.loads((SPLITS_DIR / "tune_50.json").read_text())["ids"] == tune
    assert json.loads((SPLITS_DIR / "test_100.json").read_text())["ids"] == test
