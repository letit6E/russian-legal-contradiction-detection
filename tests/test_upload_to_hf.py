"""Dataset integrity checks; no model weights or network access required."""

import json
from pathlib import Path
import tempfile
import unittest

from scripts.upload_to_hf import prepare_benchmark, prepare_triplets


class DatasetPreparationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        (self.root / "benchmark").mkdir()

    def write_benchmark(self, rows):
        (self.root / "benchmark" / "benchmark.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
        )

    def ruling(self):
        return {
            "id": "bench_1", "code": "ТК", "doc_name": "ТК РФ",
            "gold_article": "349.10", "gold_part": "1.10",
            "cited_article": "349.10", "cited_part": "1.10",
            "is_correct": True, "corruption_type": None,
            "ustanovil": "Факты", "postanovil": "Решение",
        }

    def test_two_blocks_preserve_decimal_identifiers_and_labels(self):
        self.write_benchmark([self.ruling()])
        table, _ = prepare_benchmark(self.root)
        rows = table.to_pylist()
        self.assertEqual([r["block_type"] for r in rows], ["ustanovil", "postanovil"])
        for row in rows:
            self.assertEqual(row["main_article"], "349.10")
            self.assertEqual(row["cited_part"], "1.10")
            self.assertIs(row["is_correct_doc"], True)
            self.assertIsNone(row["corruption_type"])
            self.assertEqual(row["fragment_length"], len(row["fragment"]))

    def test_rejects_ambiguous_labels_and_duplicate_ids(self):
        ruling = self.ruling()
        ruling["is_correct"] = "False"
        self.write_benchmark([ruling])
        with self.assertRaisesRegex(ValueError, "correctness label"):
            prepare_benchmark(self.root)
        self.write_benchmark([self.ruling(), self.ruling()])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            prepare_benchmark(self.root)

    def test_optional_negative_metadata_is_not_lost(self):
        first = {
            "query": "Факты", "positive_id": "ТК РФ|Статья 1|1",
            "negative": "Норма", "negative_id": "ТК РФ|Статья 2|1",
            "query_type": "hard_neg",
        }
        second = {**first, "neg_type": "mined"}
        (self.root / "e5_final_with_tk.jsonl").write_text(
            "\n".join(json.dumps(row) for row in [first, second]), encoding="utf-8"
        )
        table, _ = prepare_triplets(self.root)
        self.assertEqual(table["neg_type"].to_pylist(), [None, "mined"])


if __name__ == "__main__":
    unittest.main()
