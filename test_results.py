"""Run the small checks with python -m unittest test_results (no downloads needed)."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

import make_waves_figures as plots
from verify_results import compare


class ScorecardTests(unittest.TestCase):
    def test_thresholds(self):
        data = [json.loads((plots.OUT / f"step{i}.json").read_text()) for i in (1, 2, 3, 4, 6)]
        table = plots.scorecard(*data)
        self.assertEqual(plots.format_score("Bell test", table[4][2]["pilot wave"][0]), "2.8115")
        self.assertIsNone(table[5][2]["pilot wave"][1])
        self.assertFalse(table[1][2]["particles only"][1])

        data[-1]["bell"]["chsh"]["pilot_wave"] = 2.2
        data[-1]["double_slit"]["fringe_contrast"]["pilot_wave"] = 0.49
        changed = plots.scorecard(*data)
        self.assertFalse(changed[4][2]["pilot wave"][1])
        self.assertFalse(changed[1][2]["pilot wave"][1])


class ComparisonTests(unittest.TestCase):
    def test_comparison(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            base, new = [Path(temp) / d for d in ("base", "new")]
            self.assertTrue(compare(base, new))
            for root, digit in [(base, "a"), (new, "b")]:
                for d in ("results", "results_fair", "results_waves"):
                    (root / d).mkdir(parents=True)
                audit = {
                    "trials": 1200,
                    "protocol_violations": 0,
                    "all_readouts_locked_before_unblinding": True,
                    "all_commitment_roots_match": True,
                    "all_hmacs_verify": True,
                    "commitment_roots": {"1": digit * 64},
                }
                (root / "results/results.json").write_text(json.dumps({"blinding_audit": audit}))
                np.savez(root / "results_fair/a.npz", x=np.arange(4.0))
                np.savez(root / "results_waves/b.npz", x=np.arange(4.0))
            self.assertFalse(compare(base, new))
            np.savez(new / "results_waves/b.npz", x=np.arange(4.0) + 1e-14)
            self.assertFalse(compare(base, new))
            np.savez(new / "results_fair/a.npz", x=np.arange(4.0) + 1e-14)
            self.assertTrue(compare(base, new))
            np.savez(new / "results_fair/a.npz", x=np.arange(4.0))
            (new / "results/results.json").write_bytes((base / "results/results.json").read_bytes())
            self.assertTrue(compare(base, new))
            (new / "results/results.json").unlink()
            self.assertTrue(compare(base, new))
