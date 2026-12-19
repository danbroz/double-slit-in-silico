#!/usr/bin/env python3
"""
How far could each pass mark in the wave scorecard move before any verdict changes?

The pass marks in make_waves_figures.py were chosen by the code author and were not
preregistered. This script reads results_waves/scorecard.csv and reports, for each benchmark,
the interval of pass marks that leaves every model's verdict as published. A verdict that
does not depend on the pass mark (the marked-path test also requires fringes before marking)
is left out of the interval and listed separately.

    python scorecard_margins.py      # writes results_robustness/scorecard_margins.json
"""
from __future__ import annotations

import csv
import json
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCORECARD = ROOT / "results_waves" / "scorecard.csv"
OUT = ROOT / "results_robustness" / "scorecard_margins.json"
MODELS = ("quantum wave", "pilot wave", "particles only", "classical wave")
# benchmark -> (pass mark used, direction): "min" passes at or above, "max" passes at or below, "above" passes strictly above
RULES = OrderedDict([
    ("Fringes build up", (0.5, "min")),
    ("Fringes go when the path is marked", (0.1, "max")),
    ("One quantum, never two detectors", (0.5, "max")),
    ("Two quanta leave together", (0.25, "max")),
    ("Bell test", (2.2, "above")),
    ("Straight tracks", (0.8, "min")),
])


def margins():
    rows = {r["benchmark"]: r for r in csv.DictReader(open(SCORECARD, newline=""))}
    out = OrderedDict()
    for bench, (mark, direction) in RULES.items():
        r = rows[bench]
        passes, fails, other = [], [], []
        for model in MODELS:
            verdict, value = r[f"{model} (verdict)"], r[f"{model} (value)"]
            if verdict not in ("pass", "fail"):
                other.append(f"{model}: {verdict}")
                continue
            v = float(value)
            # A marked-path failure caused by missing fringes before marking does not depend on the pass mark.
            if bench == "Fringes go when the path is marked" and verdict == "fail" and v <= mark:
                other.append(f"{model}: fails because there are no fringes before marking")
                continue
            (passes if verdict == "pass" else fails).append((model, v))
        if direction == "min":                  # pass iff value >= mark
            lo = max((v for _, v in fails), default=float("-inf"))
            hi = min(v for _, v in passes)
            interval = {"above": lo, "up_to": hi, "text": f"any mark above {lo:.4g} and at most {hi:.4g}"}
        elif direction == "max":                # pass iff value <= mark
            lo = max(v for _, v in passes)
            hi = min((v for _, v in fails), default=float("inf"))
            text = (f"any mark of at least {lo:.4g}" if hi == float("inf")
                    else f"any mark from {lo:.4g} up to but not including {hi:.4g}")
            interval = {"from": lo, "below": None if hi == float("inf") else hi, "text": text}
        else:                                   # pass iff value > mark
            lo = max((v for _, v in fails), default=float("-inf"))
            hi = min(v for _, v in passes)
            interval = {"from": lo, "below": hi, "text": f"any mark from {lo:.4g} up to but not including {hi:.4g}"}
        out[bench] = OrderedDict(pass_mark=mark, direction=direction, interval=interval,
                                 passes=dict(passes), fails=dict(fails), not_set_by_mark=other)
    return out


def main():
    result = margins()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1))
    for bench, m in result.items():
        print(f"{bench:<38} mark {m['pass_mark']:<5} -> same verdicts for {m['interval']['text']}")
        for note in m["not_set_by_mark"]:
            print(f"{'':<38}    {note}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
