"""Run with python -m unittest reproduction.test_reproduction (standard library)."""

import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import full, quick


class ReplayTests(unittest.TestCase):
    def test_floor_and_ties(self):
        valid = {b: dict(hits=100, tail_hits=20) for b in quick.GRID}
        self.assertEqual(quick.select(valid), 0)
        valid[0.1] = dict(hits=94, tail_hits=30)
        valid[0.25] = dict(hits=95, tail_hits=21)
        self.assertEqual(quick.select(valid), 0.25)
        valid[0.5] = valid[1] = dict(hits=96, tail_hits=21)
        self.assertEqual(quick.select(valid), 0.5)

    def test_readme_and_recovery_counts(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            output = Path(tmp)
            quick.report(quick.DATA, output, check=True)
            fixed = quick.read_csv(output / "fixed.csv")
            self.assertEqual(sum(int(x["after"]) > int(x["before"]) for x in fixed), 9)
            qwen = next(x for x in fixed if x["setting"] == "Qwen2.5-3B / Beauty")
            self.assertEqual(
                [qwen[k] for k in ("gained", "lost", "head_delta")], ["26", "3", "-29"]
            )
            search = quick.read_csv(output / "search.csv")
            self.assertEqual(
                [sum(int(x[k]) for x in search) for k in ("retrieved", "gained", "lost")],
                [974, 71, 15],
            )
            bands = quick.read_csv(output / "rank_bands.csv")
            for band, expected in (("11-15", [51, 126]), ("16+", [14, 105])):
                self.assertEqual(
                    [
                        sum(int(x[k]) for x in bands if x["fusion_rank"] == band)
                        for k in ("recovered", "targets")
                    ],
                    expected,
                )

    def test_inconsistent_inputs_fail(self):
        rows = quick.read_csv(quick.DATA / "search.csv")
        ranks = quick.read_csv(quick.DATA / "ranks.csv")
        with self.assertRaises(ValueError):
            quick.trace(ranks[1:], quick.replay(rows))
        with self.assertRaises(ValueError):
            quick.replay(rows + rows[:1])
        with self.assertRaises(ValueError):
            quick.replay(rows[1:])


class PlanTests(unittest.TestCase):
    def test_suite_sizes_and_stages(self):
        recipes = json.loads(full.RECIPES.read_text())
        for suite, expected in {
            "tiger": (6, 0),
            "lm": (4, 0),
            "paper": (10, 3),
            "all": (33, 3),
            "isd": (0, 3),
        }.items():
            runs, search = full.inventory(suite, None, recipes)
            self.assertEqual((len(runs), len(search)), expected)
            self.assertTrue(set(runs) <= recipes.keys())
        runs, search = full.inventory("all", None, recipes)
        jobs = list(full.benchmark(runs, "all", Path("work"), Path("models")))
        self.assertEqual(len(jobs), 32 + 20)
        self.assertEqual(sum("experiments.benchmark.classical" in cmd for _, cmd, _ in jobs), 13)
        self.assertEqual(sum("--legacy-prior" in cmd for _, cmd, _ in jobs), 1)
        jobs = list(full.diagnostics(search, Path("work")))
        self.assertEqual(len(jobs), 6)
        for _, cmd, _ in jobs[1::2]:
            self.assertIn("--selection-source", cmd)
            self.assertEqual(cmd[cmd.index("--test-offset") + 1], "3000")

    def test_fresh_amazon_and_extended_plan(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with patch.multiple(full, ROOT=root, DATA=root / "data", GENREC=root / "genrec"):
                jobs = list(full.preparation({"beauty", "ml1m"}, "encoder"))
                self.assertEqual(len(jobs), 5)
                self.assertEqual(jobs[2][2]["PC_SPLIT"], "beauty")
                self.assertIn("experiments.benchmark.export_data", jobs[3][1])
                self.assertIn("experiments.benchmark.prepare_extended", jobs[4][1])
                self.assertFalse(list(root.iterdir()))


if __name__ == "__main__":
    unittest.main()
