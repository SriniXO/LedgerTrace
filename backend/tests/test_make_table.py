import json

from eval.make_table import collect, to_markdown


def _write(d, name, config, metrics, limit=None):
    (d / name).write_text(json.dumps({"config": config, "split": "tune", "limit": limit, "metrics": metrics}))


def test_collect_merges_and_skips_smoke_runs(tmp_path):
    _write(tmp_path, "01_x_tune_retrieval.json", "01_x", {"n": 50, "recall_at_5": 0.5, "mrr": 0.4})
    _write(tmp_path, "02_y_tune_retrieval.json", "02_y", {"n": 50, "recall_at_5": 0.7, "mrr": 0.6})
    _write(tmp_path, "02_y_tune.json", "02_y", {"n": 50, "recall_at_5": 0.7, "mrr": 0.6, "accuracy": 0.5})
    _write(tmp_path, "03_z_tune_first5.json", "03_z", {"n": 5, "accuracy": 1.0}, limit=5)

    rows = collect(tmp_path, "tune")
    assert [r["config"] for r in rows] == ["01_x", "02_y"]
    assert "accuracy" not in rows[0] and rows[1]["accuracy"] == 0.5

    md = to_markdown(rows)
    assert md.splitlines()[0].startswith("| config | n | accuracy")
    assert "| 02_y | 50 | 0.500 |" in md
