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


class IndependentVerificationTests(unittest.TestCase):
    def test_saved_independent_reports(self):
        root = Path(__file__).resolve().parent / "results_independent"
        waves = json.loads((root / "independent_waves.json").read_text())
        self.assertLess(waves["step1"]["max_abs_diff_vs_chebyshev_p_both"], 1e-12)
        self.assertLess(waves["step2"]["max_env_coherence_diff_vs_archive"], 1e-14)
        self.assertTrue(waves["step6"]["double_slit_10seeds"]["all_10_seeds_pass_open_and_marked"])
        self.assertTrue(waves["step6"]["bell_10seeds"]["all_10_seeds_pass_chsh"])
        self.assertAlmostEqual(waves["step4"]["larger_box_n400_dt0.1"]["aligned_fraction"], 0.98663189, places=6)

        obs = json.loads((root / "independent_observer.json").read_text())
        self.assertEqual(obs["exact_vs_adam"]["exp2_exact_vs_adam"]["high_rel_8_misled_exact"], 1578)
        self.assertEqual(obs["exact_vs_adam"]["exp2_exact_vs_adam"]["all_15000_misled_exact"], 0)
        matched = obs["matched_envelope_observers"]
        self.assertEqual(matched["total_blinded_trials"], 24000)
        self.assertTrue(matched["all_audits_passed"])
        self.assertEqual(matched["all10_at_15000"]["misled_of_2000"], 0)



class HeldoutAnalysisTests(unittest.TestCase):
    def test_ideal_observer_is_monotone(self):
        import math
        import heldout_analysis as ha
        etas = np.array([0.1, 0.3, 0.6, 1.0])
        lo = math.log(99)
        err, follow = ha.ideal_tables(8, etas, [lo], samples=4000)
        self.assertTrue(np.all(np.diff(err) <= 1e-12))          # more of the hits detected, fewer errors
        self.assertTrue(np.all(np.diff(follow[lo]) <= 1e-12))   # and a false cue followed less often
        self.assertTrue(np.all(follow[lo] >= err))              # a prior for the cue can only add following

    def test_wilson_interval(self):
        import heldout_analysis as ha
        lo, hi = ha.wilson(0, 200)
        self.assertEqual(lo, 0.0)
        self.assertLess(hi, 0.02)
        lo, hi = ha.wilson(100, 200)
        self.assertAlmostEqual((lo + hi) / 2, 0.5, places=9)

    def test_registered_predictions_parse(self):
        spec = json.loads((Path(__file__).resolve().parent / "preregistration" / "heldout_predictions.json").read_text())
        ids = [p["id"] for p in spec["predictions"]]
        self.assertEqual(ids, [f"H{i}" for i in range(1, 10)] + ["B1", "B2", "B3"])


class ScorecardMarginTests(unittest.TestCase):
    def test_margins_bracket_the_marks_used(self):
        import scorecard_margins as sm
        m = sm.margins()
        bell = m["Bell test"]["interval"]
        self.assertEqual(bell["from"], 2.0)
        self.assertAlmostEqual(bell["below"], 2.8115)
        self.assertTrue(bell["from"] <= 2.2 < bell["below"])
        two = m["Two quanta leave together"]["interval"]
        self.assertTrue(two["from"] <= 0.25 < two["below"])
        fringes = m["Fringes build up"]["interval"]
        self.assertTrue(fringes["above"] < 0.5 <= fringes["up_to"])
