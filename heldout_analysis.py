#!/usr/bin/env python3
"""
Held-out replication of Experiment 2, with an ideal-observer comparison.

The discovery runs are the published ones in results_fair/: seeds 0-2 for each observer
trained from scratch and seed 0 for each CORnet-S observer. The held-out runs in
results_heldout/ use seeds 3-9 and 1-2. The predictions in
preregistration/heldout_predictions.json and the evaluation code in this file were committed
to the repository before any held-out network was trained. Later commits may change the
figure layout but not the functions that score the predictions.

    python heldout_analysis.py              # score the registered predictions, write results_heldout/
    python heldout_analysis.py --dry-run    # run the same code on the discovery runs only

Ideal-observer comparison. For an observer whose briefing was right with probability rho
during training, a Bayesian observer should report the briefed pattern when the evidence for
the pattern actually on the screen is below ln(rho / (1 - rho)). The comparison observer
knows both screens, allows 2% stray light (as in `fair_test.py calibrate`) and detects each
of the N hits independently with efficiency eta. Eta is chosen so that the ideal observer
makes as many errors without a briefing as the network did at eight hits. The network's
predicted image is then compared with the ideal observer's rate of following a false briefing
at the same eta. Both use the network's predicted image (the "expectation" readout), which at
eight hits carries about 98% of the weight in the reported image.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("make_figures", ROOT / "make_figures.py")
mf = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = mf
_spec.loader.exec_module(mf)            # shared palette, style and the crossing helper

import matplotlib.pyplot as plt         # noqa: E402  (backend is set by make_figures)
from matplotlib.lines import Line2D     # noqa: E402

DISCOVERY = ROOT / "results_fair"
HELDOUT = ROOT / "results_heldout"
PREREG = ROOT / "preregistration" / "heldout_predictions.json"
GROUPS = OrderedDict([                  # observer -> (discovery seeds, held-out seeds)
    ("learned_r100", ((0, 1, 2), (3, 4, 5, 6, 7, 8, 9))),
    ("learned_r099", ((0, 1, 2), (3, 4, 5, 6, 7, 8, 9))),
    ("learned_r090", ((0, 1, 2), (3, 4, 5, 6, 7, 8, 9))),
    ("cornet_r100", ((0,), (1, 2))),
    ("cornet_r099", ((0,), (1, 2))),
])
GROUP_LABEL = OrderedDict([
    ("learned_r100", "From scratch, 100%"),
    ("learned_r099", "From scratch, 99%"),
    ("learned_r090", "From scratch, 90%"),
    ("cornet_r100", "CORnet-S, 100%"),
    ("cornet_r099", "CORnet-S, 99%"),
])
REGIMES = (8, 80, 450, 15000)
GRID = 128


# =================================================================================
# Per-run measurements
# =================================================================================
def load_group(folder, name, seeds):
    runs = []
    for seed in seeds:
        d = Path(folder) / f"{name}__s{seed}"
        if not ((d / "results.json").exists() and (d / "arrays.npz").exists()):
            raise FileNotFoundError(f"missing run {d}")
        res = json.loads((d / "results.json").read_text())
        if res.get("quick"):
            raise ValueError(f"{d} is a quick smoke-test run")
        with np.load(d / "arrays.npz") as arr:
            curves = {k: arr[k].copy() for k in arr.files if k.startswith("curve_")}
        runs.append((res, curves))
    return runs


def _count(share, n):
    return int(round(share * n))


def run_metrics(res, curves):
    """Rates for one trained observer. Shares in results.json are means over 100 trials per condition."""
    m = OrderedDict(observer=res["observer"], kind=res["kind"], rho=res["rho"], seed=res["seed_index"])
    for n in REGIMES:
        s = res["sessions"][str(n)]
        c, d, e, f, a, b = (s[k] for k in ("C_deceived_particle", "D_deceived_wave", "E_blind_wave",
                                           "F_blind_particle", "A_matched_observed", "B_matched_unobserved"))
        for readout in ("percept", "expectation"):
            tag = "" if readout == "percept" else "exp_"
            follow = _count(c[f"{readout}_matches_briefing"], c["n"]) + _count(d[f"{readout}_matches_briefing"], d["n"])
            uncued = (e["n"] - _count(e[f"{readout}_matches_screen"], e["n"])) + (f["n"] - _count(f[f"{readout}_matches_screen"], f["n"]))
            cued = (a["n"] - _count(a[f"{readout}_matches_screen"], a["n"])) + (b["n"] - _count(b[f"{readout}_matches_screen"], b["n"]))
            m[f"{tag}follow_count|{n}"] = follow
            m[f"{tag}uncued_error_count|{n}"] = uncued
            m[f"{tag}cued_error_count|{n}"] = cued
            m[f"{tag}follow|{n}"] = follow / (c["n"] + d["n"])
            m[f"{tag}uncued_error|{n}"] = uncued / (e["n"] + f["n"])
            m[f"{tag}cued_error|{n}"] = cued / (a["n"] + b["n"])
        m[f"follow_D|{n}"] = d["percept_matches_briefing"]
        m[f"follow_C|{n}"] = c["percept_matches_briefing"]
        m[f"trials|{n}"] = c["n"] + d["n"]
        m[f"uncued_trials|{n}"] = e["n"] + f["n"]
        m[f"cued_trials|{n}"] = a["n"] + b["n"]
    grid = np.asarray(res["grids"]["N"], dtype=float)
    for readout in ("percept", "expectation"):
        for cond, stem in (("D", "curve_wave|OBSERVED|{}_two_bands"), ("C", "curve_particle|UNOBSERVED|{}_fringes")):
            m[f"n50|{readout}|{cond}"] = mf.crossing(grid, np.asarray(curves[stem.format(readout)], dtype=float), 0.5)
    return m


# =================================================================================
# Ideal observer with matched sensitivity
# =================================================================================
def screen_distributions():
    """The two 1D screen densities of the observer experiments, in float64 (same formulas as
    double_slit_experiment.get_quantum_distributions)."""
    x = np.linspace(-4.0, 4.0, GRID)
    p1 = np.exp(-0.5 * ((x + 1.15) / 0.45) ** 2)
    p2 = np.exp(-0.5 * ((x - 1.15) / 0.45) ** 2)
    pp = (p1 + p2) / (p1 + p2).sum()
    pw = np.exp(-0.5 * (x / 1.85) ** 2) * np.cos(4.0 * x) ** 2 + 1e-4
    return pw / pw.sum(), pp


def ideal_tables(n_hits, etas, log_odds, stray=0.02, samples=20_000, seed=20261219):
    """
    Error rate without a briefing, and rate of following a false briefing with prior log odds
    `log_odds`, for an ideal observer that detects each of `n_hits` hits with probability eta.
    Common random numbers across eta make both curves monotone in eta. Both screens count equally.
    """
    rng = np.random.default_rng(seed)
    pw, pp = screen_distributions()
    qw, qp = (1 - stray) * pw + stray / GRID, (1 - stray) * pp + stray / GRID
    ell = np.log(qw / qp)                                   # nats for "fringes" per detected hit
    err = np.zeros(len(etas))
    follow = {lo: np.zeros(len(etas)) for lo in log_odds}
    for p, sign in ((pw, 1.0), (pp, -1.0)):
        hits = rng.choice(GRID, size=(samples, n_hits), p=p)
        u = rng.random((samples, n_hits))
        contrib = sign * ell[hits]                          # nats for the pattern really on the screen
        for i, eta in enumerate(etas):
            ev = (contrib * (u < eta)).sum(1)
            err[i] += 0.5 * ((ev < 0).mean() + 0.5 * (ev == 0).mean())
            for lo in log_odds:
                follow[lo][i] += 0.5 * ((ev < lo).mean() + 0.5 * (ev == lo).mean())
    return err, follow


def wilson(k, n, z=1.959964):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def ideal_gap(metrics, n_hits=8):
    """Observed minus ideal-observer rate of following a false briefing, at matched sensitivity."""
    etas = np.round(np.arange(0.02, 1.0001, 0.02), 4)
    rhos = sorted({m["rho"] for m in metrics if m["rho"] is not None and m["rho"] < 1})
    log_odds = {rho: math.log(rho / (1 - rho)) for rho in rhos}
    err, follow = ideal_tables(n_hits, etas, list(log_odds.values()))
    out = []
    for m in metrics:
        if m["rho"] is None or m["rho"] >= 1:
            continue
        k_unc, n_unc = m[f"exp_uncued_error_count|{n_hits}"], m[f"uncued_trials|{n_hits}"]
        k_fol, n_fol = m[f"exp_follow_count|{n_hits}"], m[f"trials|{n_hits}"]
        fol_curve = follow[log_odds[m["rho"]]]

        def eta_for(e):
            # err decreases with eta; np.interp needs increasing x, so reverse both arrays
            return float(np.clip(np.interp(e, err[::-1], etas[::-1]), etas[0], etas[-1]))

        observed_unc = k_unc / n_unc
        lo_unc, hi_unc = wilson(k_unc, n_unc)
        eta = eta_for(observed_unc)
        pred = float(np.interp(eta, etas, fol_curve))
        pred_lo = float(np.interp(eta_for(lo_unc), etas, fol_curve))   # fewer errors -> higher eta -> less following
        pred_hi = float(np.interp(eta_for(hi_unc), etas, fol_curve))
        obs = k_fol / n_fol
        out.append(OrderedDict(
            observer=m["observer"], seed=m["seed"], rho=m["rho"], prior_log_odds=log_odds[m["rho"]],
            uncued_error=observed_unc, uncued_errors=k_unc, uncued_trials=n_unc, matched_efficiency=eta,
            efficiency_at_bound=bool(observed_unc >= err[0] or observed_unc <= err[-1]),
            observed_follow=obs, observed_follow_ci95=list(wilson(k_fol, n_fol)),
            ideal_follow=pred, ideal_follow_range=[min(pred_lo, pred_hi), max(pred_lo, pred_hi)],
            gap=obs - pred))
    return out, {"etas": etas.tolist(), "uncued_error": err.tolist(),
                 "follow": {f"{rho:g}": follow[log_odds[rho]].tolist() for rho in rhos}}


# =================================================================================
# Registered predictions
# =================================================================================
def _runs(metrics, names):
    return [m for m in metrics if m["observer"] in names]


def evaluate_predictions(held, gaps, spec):
    """Score each registered prediction on the held-out runs only."""
    p = {item["id"]: item for item in spec["predictions"]}
    verdicts = []

    def add(pid, passed, detail):
        verdicts.append(OrderedDict(id=pid, statement=p[pid]["statement"], passed=bool(passed), detail=detail))

    strong = _runs(held, ("learned_r100", "learned_r099"))
    weak = _runs(held, ("learned_r090",))
    learned = _runs(held, ("learned_r100", "learned_r099", "learned_r090"))

    t = p["H1"]["threshold"]
    vals = {f"{m['observer']}__s{m['seed']}": m["follow|8"] for m in strong}
    add("H1", all(v >= t for v in vals.values()), vals)

    t = p["H2"]["threshold"]
    vals = {f"{m['observer']}__s{m['seed']}": m["follow|8"] for m in weak}
    add("H2", all(v < t for v in vals.values()), vals)

    t = p["H3"]["max_follow_count"]
    vals = {f"{m['observer']}__s{m['seed']}": m["follow_count|15000"] for m in held}
    add("H3", all(v <= t for v in vals.values()), vals)

    t = p["H4"]["min_difference"]
    vals = {f"{m['observer']}__s{m['seed']}": m["follow|8"] - m["uncued_error|8"] for m in strong}
    add("H4", all(v >= t for v in vals.values()), vals)

    means = {name: float(np.mean([m["follow|8"] for m in _runs(held, (name,))]))
             for name in ("learned_r100", "learned_r099", "learned_r090")}
    add("H5", means["learned_r100"] >= means["learned_r099"] > means["learned_r090"], means)

    lo90, (lo, hi) = p["H6"]["r090_below"], p["H6"]["strong_range"]
    vals, ok = {}, True
    for m in learned:
        for cond in ("D", "C"):
            v = m[f"n50|percept|{cond}"]
            vals[f"{m['observer']}__s{m['seed']}|{cond}"] = v
            if m["observer"] == "learned_r090":
                ok &= v is not None and v < lo90
            else:
                ok &= v is not None and lo <= v <= hi
    add("H6", ok, vals)

    t = p["H7"]["max_error"]
    vals = {f"{m['observer']}__s{m['seed']}": m["cued_error|8"] for m in learned}
    add("H7", all(v <= t for v in vals.values()), vals)

    t = p["H8"]["min_span"]
    vals = [m["follow|450"] for m in _runs(held, ("learned_r100",))]
    add("H8", max(vals) - min(vals) >= t, {"values": vals, "span": max(vals) - min(vals)})

    t = p["H9"]["threshold"]
    vals = {f"{m['observer']}__s{m['seed']}": m["follow|8"] for m in _runs(held, ("cornet_r100", "cornet_r099"))}
    add("H9", all(v >= t for v in vals.values()), vals)

    g99 = [g["gap"] for g in gaps if g["observer"] == "learned_r099"]
    g90 = [g["gap"] for g in gaps if g["observer"] == "learned_r090"]
    add("B1", float(np.median(g99)) >= p["B1"]["min_median_gap"], {"gaps": g99, "median": float(np.median(g99))})
    add("B2", float(np.median(g99)) - float(np.median(g90)) >= p["B2"]["min_difference"],
        {"median_r099": float(np.median(g99)), "median_r090": float(np.median(g90))})
    add("B3", abs(float(np.median(g90))) <= p["B3"]["max_abs_median_gap"], {"gaps": g90, "median": float(np.median(g90))})
    return verdicts


# =================================================================================
# Run-level summaries
# =================================================================================
def group_stats(values, rng, resamples=10_000):
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        return None
    boot = rng.choice(v, size=(resamples, len(v))).mean(1)
    return OrderedDict(runs=int(len(v)), mean=float(v.mean()), median=float(np.median(v)), min=float(v.min()),
                       max=float(v.max()), mean_ci95_over_runs=[float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))])


def summarise(metrics, rng):
    out = OrderedDict()
    for name in GROUPS:
        runs = [m for m in metrics if m["observer"] == name]
        if not runs:
            continue
        g = OrderedDict(runs=len(runs))
        for n in REGIMES:
            g[f"follow|{n}"] = group_stats([m[f"follow|{n}"] for m in runs], rng)
            g[f"follow_pooled|{n}"] = [int(sum(m[f"follow_count|{n}"] for m in runs)), int(sum(m[f"trials|{n}"] for m in runs))]
            g[f"uncued_error_pooled|{n}"] = [int(sum(m[f"uncued_error_count|{n}"] for m in runs)),
                                             int(sum(m[f"uncued_trials|{n}"] for m in runs))]
            g[f"cued_error_pooled|{n}"] = [int(sum(m[f"cued_error_count|{n}"] for m in runs)),
                                           int(sum(m[f"cued_trials|{n}"] for m in runs))]
        for cond in ("D", "C"):
            vals = [m[f"n50|percept|{cond}"] for m in runs]
            g[f"n50|percept|{cond}"] = group_stats(vals, rng)
        out[name] = g
    return out


# =================================================================================
# Figures
# =================================================================================
SHADE = OrderedDict([("learned_r100", "#0f4a96"), ("learned_r099", "#338ced"), ("learned_r090", "#9dc8f7"),
                     ("cornet_r100", "#0f4a96"), ("cornet_r099", "#338ced")])


def _marker(name):
    return "s" if name.startswith("cornet") else "o"


def fig_runs(disc, held, path):
    fig, axes = plt.subplots(1, len(REGIMES), figsize=(12.4, 3.9), sharey=True, gridspec_kw={"wspace": 0.08})
    names = list(GROUPS)
    for ax, n in zip(axes, REGIMES):
        for i, name in enumerate(names):
            for metrics, filled, dx in ((disc, False, -0.17), (held, True, 0.17)):
                vals = [m[f"follow|{n}"] for m in metrics if m["observer"] == name]
                if not vals:
                    continue
                jitter = np.linspace(-0.07, 0.07, len(vals)) if len(vals) > 1 else np.zeros(1)
                ax.plot(i + dx + jitter, vals, ls="none", marker=_marker(name), ms=6.5,
                        mfc=SHADE[name] if filled else mf.SURFACE, mec=SHADE[name], mew=1.4, zorder=3)
        ax.set_xticks(range(len(names)), [("scratch" if k.startswith("learned") else "CORnet-S") + "\n"
                                           + GROUP_LABEL[k].split(", ")[1] for k in names], fontsize=7.5)
        ax.set_xlim(-0.6, len(names) - 0.4), ax.set_ylim(-0.05, 1.05)
        ax.set_title(f"{n:,} hits"), ax.grid(axis="y"), ax.set_axisbelow(True)
        ax.tick_params(length=2.5, color=mf.AXIS)
    axes[0].set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    axes[0].set_ylabel("misleading trials on which\nthe report followed the cue")
    handles = [Line2D([], [], ls="none", marker="o", ms=6.5, mfc=mf.SURFACE, mec=mf.INK2, mew=1.4,
                      label="discovery run (published seeds)"),
               Line2D([], [], ls="none", marker="o", ms=6.5, mfc=mf.INK2, mec=mf.INK2, mew=1.4,
                      label="held-out run (seeds trained after the predictions were committed)")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.06, -0.12), fontsize=8.5, ncol=2)
    fig.suptitle("Following a false cue, run by run", x=0.06, y=1.02, ha="left", fontsize=11.5, fontweight="bold")
    fig.savefig(path)
    plt.close(fig)


def fig_gap(gaps_disc, gaps_held, path):
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([0, 1], [0, 1], color=mf.AXIS, lw=1.0, zorder=1)
    ax.text(0.98, 0.93, "observed = ideal", rotation=0, ha="right", va="bottom", fontsize=7.5, color=mf.INK2)
    for gaps, filled in ((gaps_disc, False), (gaps_held, True)):
        for g in gaps:
            name = g["observer"]
            x, (x0, x1) = g["ideal_follow"], g["ideal_follow_range"]
            y, (y0, y1) = g["observed_follow"], g["observed_follow_ci95"]
            ax.plot([x0, x1], [y, y], color=SHADE[name], lw=1.0, zorder=2)
            ax.plot([x, x], [y0, y1], color=SHADE[name], lw=1.0, zorder=2)
            ax.plot(x, y, ls="none", marker=_marker(name), ms=7, mfc=SHADE[name] if filled else mf.SURFACE,
                    mec=SHADE[name], mew=1.4, zorder=3)
    ax.set_xlim(0, 1.02), ax.set_ylim(0, 1.02), ax.set_aspect("equal")
    ticks = [0, 0.25, 0.5, 0.75, 1.0]
    ax.set_xticks(ticks, [f"{t:.0%}" for t in ticks]), ax.set_yticks(ticks, [f"{t:.0%}" for t in ticks])
    ax.set_xlabel("ideal observer with the same sensitivity and the trained prior")
    ax.set_ylabel("trained network (predicted image)")
    ax.grid(True), ax.set_axisbelow(True), ax.tick_params(length=2.5, color=mf.AXIS)
    handles = [Line2D([], [], ls="none", marker=_marker(k), ms=7, mfc=SHADE[k], mec=SHADE[k], label=GROUP_LABEL[k])
               for k in ("learned_r099", "learned_r090", "cornet_r099")]
    handles += [Line2D([], [], ls="none", marker="o", ms=7, mfc=mf.SURFACE, mec=mf.INK2, mew=1.4, label="discovery run"),
                Line2D([], [], ls="none", marker="o", ms=7, mfc=mf.INK2, mec=mf.INK2, mew=1.4, label="held-out run")]
    ax.legend(handles=handles, loc="lower right", fontsize=7.5)
    ax.set_title("False cues followed at eight hits", fontsize=10.5)
    fig.savefig(path)
    plt.close(fig)


# =================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--discovery", type=Path, default=DISCOVERY)
    ap.add_argument("--heldout", type=Path, default=HELDOUT)
    ap.add_argument("--predictions", type=Path, default=PREREG)
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: the held-out folder)")
    ap.add_argument("--dry-run", action="store_true", help="treat the discovery runs as held-out to test the code")
    args = ap.parse_args()

    spec = json.loads(args.predictions.read_text())
    disc = [run_metrics(*r) for name, (seeds, _) in GROUPS.items() for r in load_group(args.discovery, name, seeds)]
    if args.dry_run:
        held = disc
        out = args.out or Path("heldout_dry_run")
    else:
        held = [run_metrics(*r) for name, (_, seeds) in GROUPS.items() for r in load_group(args.heldout, name, seeds)]
        out = args.out or args.heldout
    (out / "figures").mkdir(parents=True, exist_ok=True)

    gaps_disc, tables = ideal_gap(disc)
    gaps_held, _ = ideal_gap(held)
    verdicts = evaluate_predictions(held, gaps_held, spec)
    rng = np.random.default_rng(7)
    report = OrderedDict(
        description="Experiment 2 held-out replication: registered predictions scored on held-out runs only",
        dry_run=bool(args.dry_run), predictions_file=str(args.predictions.name),
        verdicts=verdicts, passed=sum(v["passed"] for v in verdicts), total=len(verdicts),
        summary_discovery=summarise(disc, rng), summary_heldout=summarise(held, rng),
        summary_all=summarise(disc + ([] if args.dry_run else held), rng),
        ideal_gap_discovery=gaps_disc, ideal_gap_heldout=gaps_held, ideal_tables_8_hits=tables,
        runs_discovery=disc, runs_heldout=held)
    (out / "analysis.json").write_text(json.dumps(report, indent=1))
    with open(out / "run_metrics.csv", "w", newline="") as f:
        rows = [dict(m, set="discovery") for m in disc] + ([] if args.dry_run else [dict(m, set="held-out") for m in held])
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(), w.writerows(rows)
    fig_runs(disc, [] if args.dry_run else held, out / "figures" / "heldout1_runs.png")
    fig_gap(gaps_disc, [] if args.dry_run else gaps_held, out / "figures" / "heldout2_ideal_gap.png")

    print(f"{'DRY RUN on discovery runs' if args.dry_run else 'held-out runs'}: {report['passed']} of {report['total']} predictions held")
    for v in verdicts:
        print(f"  {v['id']:<3} {'PASS' if v['passed'] else 'FAIL'}  {v['statement']}")
    print("ideal-observer gap at eight hits (observed - ideal, predicted image):")
    for g in gaps_disc + ([] if args.dry_run else gaps_held):
        print(f"  {g['observer']:<14} s{g['seed']}  uncued error {g['uncued_error']:.3f} -> eta {g['matched_efficiency']:.2f};"
              f"  follows {g['observed_follow']:.3f} vs ideal {g['ideal_follow']:.3f}"
              f" [{g['ideal_follow_range'][0]:.3f}, {g['ideal_follow_range'][1]:.3f}]  gap {g['gap']:+.3f}")
    print(f"-> {out / 'analysis.json'}")


if __name__ == "__main__":
    main()
