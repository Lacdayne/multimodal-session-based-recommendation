"""Cross-check the published summaries against archived logs and catalog counts."""

import csv
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def records(filename):
    with (ROOT / "results" / filename).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class ResearchEvidenceTests(unittest.TestCase):
    def test_headline_is_one_epoch(self):
        rows = records("late_fusion_epoch_metrics.csv")
        self.assertEqual([int(row["epoch_index"]) for row in rows], list(range(15)))
        best = max(rows, key=lambda row: float(row["mrr10"]))
        self.assertEqual(best["epoch_index"], "6")
        for k in (10, 20):
            values = [f"{float(best[f'{key}{k}']):.2f}%" for key in ("hit", "mrr", "ndcg")]
            table_row = "| " + " | ".join([str(k)] + values) + " |"
            self.assertIn(table_row, (ROOT / "README.md").read_text(encoding="utf-8"))

    def test_without_image_row_has_its_own_log(self):
        rows = records("without_image_epoch_metrics.csv")
        self.assertEqual(len(rows), 15)
        report = records("ablation_reported.csv")
        without = next(row for row in report if row["configuration"] == "Without image")
        for key in ("mrr10", "ndcg10", "mrr20", "ndcg20"):
            self.assertEqual(f"{float(rows[6][key]):.2f}", without[key])

    def test_split_counts_and_feature_rows_match(self):
        stats = ROOT / "docs" / "statistics"
        splits = json.loads((stats / "stats_after_image_filter.json").read_text())
        features = json.loads((stats / "embedding_stats.json").read_text())
        self.assertEqual(splits["num_items"], features["num_items"])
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
