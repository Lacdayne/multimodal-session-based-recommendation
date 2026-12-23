"""Cross-check the published summaries against archived logs and catalog counts."""

import csv
import json
import math
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def records(filename):
    with (ROOT / "results" / filename).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class ResearchEvidenceTests(unittest.TestCase):
    def test_training_history_distinguishes_exploration_from_grocery(self):
        runs = records("runs/index.csv")
        sports = [r for r in runs if r["domain"] == "Sports"]
        grocery = [r for r in runs if r["domain"] == "Grocery"]
        self.assertEqual((len(runs), len(sports), len(grocery)), (11, 9, 2))
        self.assertEqual(sum(int(r["epochs"]) for r in sports), 44)
        self.assertEqual({r["experiment"] for r in grocery}, {"Late fusion", "Without image"})
        for run in grocery:
            stem = run["experiment"].lower().replace(" ", "_")
            rows = records(f"runs/{stem}_epoch_metrics.csv")
            self.assertEqual(int(run["epochs"]), len(rows))
            self.assertEqual([int(r["epoch_index"]) for r in rows], list(range(15)))

    def test_all_grocery_metrics_are_valid_percentages(self):
        cutoffs = (1, 5, 10, 20)
        keys = {f"{metric}{k}" for k in cutoffs for metric in ("hit", "mrr", "ndcg")}
        for stem in ("late_fusion", "without_image"):
            for row in records(f"runs/{stem}_epoch_metrics.csv"):
                with self.subTest(run=stem, epoch=row["epoch_index"]):
                    self.assertEqual(set(row), keys | {"epoch_index"})
                    values = {key: float(row[key]) for key in keys}
                    for v in values.values():
                        self.assertTrue(math.isfinite(v) and 0 <= v <= 100)
                    for metric in ("hit", "mrr", "ndcg"):
                        series = [values[f"{metric}{k}"] for k in cutoffs]
                        self.assertEqual(series, sorted(series))
                        self.assertAlmostEqual(series[0], values["hit1"])
                    for k in cutoffs:
                        self.assertLessEqual(values[f"mrr{k}"], values[f"ndcg{k}"])
                        self.assertLessEqual(values[f"ndcg{k}"], values[f"hit{k}"])

    def test_headline_is_one_epoch(self):
        rows = records("runs/late_fusion_epoch_metrics.csv")
        best = max(rows, key=lambda row: float(row["mrr10"]))
        self.assertEqual(best["epoch_index"], "6")
        table = records("tables/literature_comparison_reported.csv")
        thesis = next(row for row in table if row["model"] == "Proposed model")
        for k in (10, 20):
            self.assertEqual(thesis[f"prec{k}_as_labeled_in_thesis"], f"{float(best[f'hit{k}']):.2f}")
            self.assertEqual(thesis[f"mrr{k}"], f"{float(best[f'mrr{k}']):.2f}")
            values = [f"{float(best[f'{key}{k}']):.2f}%" for key in ("hit", "mrr", "ndcg")]
            table_row = "| " + " | ".join([str(k)] + values) + " |"
            self.assertIn(table_row, (ROOT / "README.md").read_text(encoding="utf-8"))

    def test_without_image_row_has_its_own_log(self):
        rows = records("runs/without_image_epoch_metrics.csv")
        report = records("tables/ablation_reported.csv")
        without = next(row for row in report if row["configuration"] == "Without image")
        for key in ("mrr10", "ndcg10", "mrr20", "ndcg20"):
            self.assertEqual(f"{float(rows[6][key]):.2f}", without[key])

    def test_split_counts_and_feature_rows_match(self):
        stats = ROOT / "results" / "dataset"
        before = json.loads((stats / "before_image_filter.json").read_text())
        splits = json.loads((stats / "after_image_filter.json").read_text())
        features = json.loads((stats / "feature_dimensions.json").read_text())
        self.assertEqual(splits["num_items"], features["num_items"])
        self.assertLess(splits["num_items"], before["num_train_items"])
        for name in ("train", "val", "test"):
            self.assertLessEqual(splits[f"num_{name}_examples"], before[f"num_{name}_sessions"])
        count = sum(splits[f"num_{name}_examples"] for name in ("train", "val", "test"))
        self.assertEqual(count, 127214)

    def test_replay_and_documented_rankings_match(self):
        replay = (ROOT / "demo/index.html").read_text(encoding="utf-8")
        notes = (ROOT / "docs/demo.md").read_text(encoding="utf-8")
        block = replay.split('<script id="recordings" type="application/json">', 1)[1]
        cases = json.loads(block.split("</script>", 1)[0])["cases"]
        self.assertEqual(len(cases), 5)
        for case in cases:
            prefix, target, ids = case["prefix"], case["target"], case["ordered"]
            eligible = [i for i in ids if i not in prefix]
            self.assertGreaterEqual(len(eligible), 10)
            self.assertEqual(len(ids), len(set(ids)))
            first = ", ".join(str(i) for i in ids[:5])
            items = " → ".join(map(str, prefix))
            expected = f"| {items} | {target} | {first} | {ids.index(target)+1} | {eligible.index(target)+1} |"
            self.assertIn(expected, notes.replace("**", ""))
