#!/usr/bin/env python3
"""
Figures and tables for the fair-test experiment. Reads results_fair/<observer>__s<seed>/ and
results_fair/calibration/; writes results_fair/figures/*.png and results_fair/summary.csv.

    python make_fair_figures.py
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
_spec.loader.exec_module(mf)            # shared palette, style and small helpers

import matplotlib.pyplot as plt         # noqa: E402  (backend is set by make_figures)
from matplotlib.lines import Line2D     # noqa: E402

OUT = ROOT / "results_fair"
FIG = OUT / "figures"
INK, INK2, GRIDLINE, AXIS, SURFACE = mf.INK, mf.INK2, mf.GRIDLINE, mf.AXIS, mf.SURFACE
BLUE, ORANGE, SEQ_BLUE = mf.BLUE, mf.ORANGE, mf.SEQ_BLUE

OBSERVER_LABEL = OrderedDict([
    ("template", "Expects what it is told\n(unlimited trust)"),
    ("learned_r100", "Learned observer\nbriefing never wrong"),
    ("learned_r099", "Learned observer\nbriefing wrong 1 in 100"),
    ("learned_r090", "Learned observer\nbriefing wrong 1 in 10"),
    ("cornet_r100", "CORnet-S observer\nbriefing never wrong"),
    ("cornet_r099", "CORnet-S observer\nbriefing wrong 1 in 100"),
])
REGIMES = (8, 80, 450, 15000)
DECEIVED = OrderedDict([   # condition -> (colour, curve key stem, plain description)
    ("D_deceived_wave", (BLUE, "wave|OBSERVED|{}_two_bands", "D: fringes on screen, told \"observed\" (briefing says two bands)")),
    ("C_deceived_particle", (ORANGE, "particle|UNOBSERVED|{}_fringes", "C: two bands on screen, told \"unobserved\" (briefing says fringes)")),
])
ROW_LABEL = OrderedDict([
    ("D_deceived_wave", "D\nfringes on screen\ntold observed"),
    ("C_deceived_particle", "C\ntwo bands on screen\ntold unobserved"),
    ("E_blind_wave", "E\nfringes on screen\ntold nothing"),
    ("F_blind_particle", "F\ntwo bands on screen\ntold nothing"),
])


def load_runs(include_quick=False):
    runs = OrderedDict()
    for name in OBSERVER_LABEL:
        found = []
        for d in sorted(OUT.glob(f"{name}__s*")):
            if (d / "results.json").exists() and (d / "arrays.npz").exists():
                res = json.loads((d / "results.json").read_text())
                if include_quick or not res.get("quick"):
                    found.append((res, np.load(d / "arrays.npz")))
        if found:
            runs[name] = found
    return runs


def pct(ax, axis="y"):
    ticks, labels = [0, 0.5, 1.0], ["0%", "50%", "100%"]
    (ax.set_yticks if axis == "y" else ax.set_xticks)(ticks, labels)


def half_point(n, share):
    """Photon count at which `share` first falls below one half (None if it never was above)."""
    return mf.crossing(np.asarray(n, dtype=float), np.asarray(share, dtype=float), 0.5)


# =================================================================================
# Figure 1: does the report follow the briefing? (whole photon range, every seed)
# =================================================================================
def fig_curves(runs):
    names = list(runs)
    fig, axes = plt.subplots(2, len(names), figsize=(2.45 * len(names) + 0.9, 5.4), sharex=True, sharey=True,
                             gridspec_kw={"wspace": 0.09, "hspace": 0.2})
    axes = np.asarray(axes).reshape(2, len(names))
    rows = (("percept", "percept\n(expectation strength 2.2)"), ("expectation", "expectation alone"))
    for c, name in enumerate(names):
        for r, (what, row_label) in enumerate(rows):
            ax = axes[r, c]
            for n in REGIMES[1:]:
                ax.axvline(n, color=GRIDLINE, lw=0.8, zorder=1)
            for res, arr in runs[name]:
                for colour, stem, _ in DECEIVED.values():
                    ax.plot(res["grids"]["N"], arr["curve_" + stem.format(what)], color=colour, lw=1.5,
                            solid_capstyle="round", zorder=3)
            ax.set_xscale("log"), ax.set_ylim(-0.05, 1.05), pct(ax)
            ax.grid(axis="y"), ax.set_axisbelow(True), ax.tick_params(length=2.5, color=AXIS)
            if r == 0:
                ax.set_title(OBSERVER_LABEL[name], fontsize=8.5)
            else:
                ax.set_xlabel("photons per trial")
            if c == 0:
                ax.set_ylabel(f"{row_label}\nreported as briefed", fontsize=8.5)
    handles = [Line2D([], [], color=colour, lw=1.5, label=text) for colour, _, text in DECEIVED.values()]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.06, -0.09), fontsize=8.5, labelspacing=0.6)
    fig.text(0.985, -0.03, "One line per independently trained observer.\nGrey verticals: 80, 450 and 15,000 photons.",
             ha="right", va="top", fontsize=8, color=INK2, linespacing=1.4)
    fig.suptitle("When the briefing contradicts the screen, how often does the briefing win?", x=0.06, y=1.03,
                 ha="left", fontsize=11.5, fontweight="bold")
    fig.savefig(FIG / "fair1_briefing_vs_screen.png")
    plt.close(fig)


# =================================================================================
# Figure 2: example trials
# =================================================================================
def fig_gallery(name, res, arr):
    said_text = {1: "says fringes", -1: "says two bands", 0: "blank"}
    fig, axes = plt.subplots(len(ROW_LABEL), 3 * len(REGIMES), figsize=(15.6, 5.9),
                             gridspec_kw={"wspace": 0.06, "hspace": 0.14})
    for r, (label, row_text) in enumerate(ROW_LABEL.items()):
        for g, n in enumerate(REGIMES):
            imgs = arr[f"example_N{n}_{label}"].astype(np.float32)
            for k in range(3):
                mf.bare_image(axes[r, g * 3 + k], imgs[k])
                if r == 0:
                    axes[r, g * 3 + k].set_title(("screen", "expectation", "percept")[k], fontsize=8,
                                                 fontweight="normal", color=INK2, loc="center", pad=3)
            axes[r, g * 3 + 2].text(0.97, 0.04, said_text[int(arr[f"example_N{n}_{label}_said"])], color="white",
                                    fontsize=7.5, ha="right", va="bottom", transform=axes[r, g * 3 + 2].transAxes)
        axes[r, 0].set_ylabel(row_text, rotation=0, ha="right", va="center", fontsize=8.5, color=INK, labelpad=8)
    for g, n in enumerate(REGIMES):
        x = (axes[0, g * 3].get_position().x0 + axes[0, g * 3 + 2].get_position().x1) / 2
        fig.text(x, 0.935, f"{n:,} photons", ha="center", fontsize=10, fontweight="bold")
    title = OBSERVER_LABEL[name].replace("\n", ", ")
    fig.suptitle(f"One example trial per cell: {title}", x=0.125, y=1.0, ha="left", fontsize=11.5, fontweight="bold")
    fig.savefig(FIG / f"fair2_gallery_{name}.png")
    plt.close(fig)


# =================================================================================
# Figure 3: photons x expectation strength
# =================================================================================
def fig_phase(runs, picks):
    picks = [p for p in picks if p in runs]
    fig, axes = plt.subplots(2, len(picks), figsize=(3.3 * len(picks) + 1.6, 6.6), sharex=True, sharey=True,
                             gridspec_kw={"wspace": 0.08, "hspace": 0.16})
    axes = np.asarray(axes).reshape(2, len(picks))
    rows = (("D", "D: fringes on screen, told \"observed\""), ("C", "C: two bands on screen, told \"unobserved\""))
    mesh = None
    for c, name in enumerate(picks):
        res, arr = runs[name][0]
        xe, ye = mf.log_edges(res["grids"]["N"]), mf.log_edges(res["grids"]["pi_top"])
        for r, (cond, row_title) in enumerate(rows):
            ax = axes[r, c]
            mesh = ax.pcolormesh(xe, ye, arr[f"sweep_{cond}_follows_briefing"], cmap=SEQ_BLUE, vmin=0, vmax=1,
                                 edgecolors=SURFACE, linewidth=0.5)
            ax.set_xscale("log"), ax.set_yscale("log")
            ax.plot(xe, mf.pi_sensory(xe), color=INK, lw=1.3)
            for level in (2.2, 25.0):
                ax.axhline(level, color=INK, lw=0.7, alpha=0.75)
            ax.set_xlim(xe[0], xe[-1]), ax.set_ylim(ye[0], ye[-1])
            ax.tick_params(length=2.5, color=AXIS)
            if r == 0:
                ax.set_title(OBSERVER_LABEL[name], fontsize=8.5)
            else:
                ax.set_xlabel("photons per trial")
            if c == 0:
                ax.set_ylabel("expectation strength")
                ax.annotate(row_title, xy=(0, 1), xycoords="axes fraction", xytext=(0, 32 if r == 0 else 6),
                            textcoords="offset points", fontsize=9.5, fontweight="bold", color=INK, va="bottom")
            if c == len(picks) - 1:
                for text, level in (("session value (2.2)", 2.2), ("clamp (25)", 25.0)):
                    ax.annotate(text, xy=(1.0, level), xycoords=("axes fraction", "data"), xytext=(5, 0),
                                textcoords="offset points", va="center", fontsize=8, color=INK)
    cb = fig.colorbar(mesh, ax=axes, orientation="horizontal", fraction=0.03, pad=0.09, aspect=60)
    cb.outline.set_visible(False)
    cb.set_ticks([0, 0.25, 0.5, 0.75, 1.0], labels=["0%", "25%", "50%", "75%", "100%"])
    cb.set_label("share of trials reported as the briefed pattern (black line: expectation = sensory precision)", fontsize=8.5)
    fig.suptitle("How strong must the expectation be to beat the screen?", x=0.07, y=1.03, ha="left",
                 fontsize=11.5, fontweight="bold")
    fig.savefig(FIG / "fair3_strength_needed.png")
    plt.close(fig)


# =================================================================================
# Figure 4: ideal observer with assumed efficiencies
# =================================================================================
def measured_half_points(runs):
    """For observers with a finite rho: photons at which the expectation stops following the briefing."""
    pts = []
    for name, group in runs.items():
        rho = group[0][0]["rho"]
        if rho is None or rho >= 1:
            continue
        for res, arr in group:
            for screen, key in (("wave", "curve_wave|OBSERVED|expectation_two_bands"),
                                ("particle", "curve_particle|UNOBSERVED|expectation_fringes")):
                n50 = half_point(res["grids"]["N"], arr[key])
                pts.append({"observer": name, "kind": res["kind"], "rho": rho, "screen": screen, "n50": n50,
                            "log10_odds": math.log10(rho / (1 - rho))})
    return pts


def fig_calibration(cal, arrs, runs):
    etas, n, lo = cal["efficiencies"], np.array(cal["N"], dtype=float), np.array(cal["log10_odds"])
    central = etas[len(etas) // 2]
    step = lo[1] - lo[0]
    ye = np.concatenate([lo - step / 2, [lo[-1] + step / 2]])
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0), sharey=True, gridspec_kw={"wspace": 0.06})
    panels = (("wave", "Fringes on screen, briefing says two bands"),
              ("particle", "Two bands on screen, briefing says fringes"))
    pts = measured_half_points(runs)
    mesh = None
    for ax, (screen, title) in zip(axes, panels):
        mesh = ax.pcolormesh(mf.log_edges(n), ye, arrs[f"follow|{screen}|{central:g}"], cmap=SEQ_BLUE, vmin=0, vmax=1,
                             rasterized=True)
        for level in REGIMES[1:]:
            ax.axvline(level, color=SURFACE, lw=0.8, alpha=0.9)
        for eta in etas:
            needed = arrs[f"median_evidence|{screen}|{eta:g}"] / math.log(10.0)
            ax.plot(n, needed, color=INK, lw=1.4 if eta == central else 0.9)
            inside = np.where(needed < 11.2)[0]
            i = inside[-1] if len(inside) else 0
            ax.annotate(f"uses {eta:.3g}".replace("uses 0.5", "uses 50%").replace("uses 0.05", "uses 5%")
                        .replace("uses 0.005", "uses 0.5%") + (" of the photons" if eta == etas[0] else ""),
                        xy=(n[i], needed[i]), xytext=(-4, 6), textcoords="offset points", ha="right", va="bottom",
                        fontsize=7.5, color=INK, bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec="none", alpha=0.85))
        for p in pts:
            if p["screen"] == screen and p["n50"] is not None:
                ax.plot(p["n50"], p["log10_odds"], ls="none", marker="o" if p["kind"] == "scratch" else "s", ms=7,
                        mfc=ORANGE, mec=SURFACE, mew=1.3, zorder=5)
        ax.set_xscale("log"), ax.set_xlim(n[0], n[-1]), ax.set_ylim(0, 12)
        ax.set_title(title), ax.set_xlabel("photons per trial")
        ax.tick_params(length=2.5, color=AXIS)
    axes[0].set_yticks([0, 1, 2, 3, 6, 9, 12], ["50 : 50", "10 to 1", "100 to 1", "1,000 to 1", "a million to 1",
                                                 "a billion to 1", "a trillion to 1"])
    axes[0].set_ylabel("how sure the observer is that the briefing is right")
    cb = fig.colorbar(mesh, ax=axes, fraction=0.025, pad=0.015)
    cb.outline.set_visible(False)
    cb.set_ticks([0, 0.5, 1.0], labels=["0%", "50%", "100%"])
    cb.set_label(f"share of trials where the briefing beats the screen\n(observer using {central:.0%} of the photons)", fontsize=8.5)
    handles = [Line2D([], [], color=INK, lw=1.4, label="briefing and screen win equally often (one line per assumed efficiency)"),
               Line2D([], [], ls="none", marker="o", ms=7, mfc=ORANGE, mec=SURFACE, mew=1.3,
                      label="where the trained observers actually switched (circle: from scratch, square: CORnet-S)")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.06, -0.13), fontsize=8.5, labelspacing=0.6)
    fig.suptitle("Prior odds needed to override the screen under three assumed efficiencies",
                 x=0.06, y=1.0, ha="left", fontsize=11.5, fontweight="bold")
    fig.savefig(FIG / "fair4_human_calibrated.png")
    plt.close(fig)
    return pts


# =================================================================================
# Tables
# =================================================================================
def spread(values):
    values = [v for v in values if v is not None]
    if not values:
        return "   -   "
    if len(values) == 1 or max(values) - min(values) < 0.005:
        return f"{np.mean(values):6.2f} "
    return f"{np.mean(values):.2f} ({min(values):.2f}-{max(values):.2f})"


def write_summary(runs):
    rows = []
    for name, group in runs.items():
        for res, _ in group:
            for n in REGIMES:
                for label, c in res["sessions"][str(n)].items():
                    rows.append({"observer": name, "kind": res["kind"], "briefing_reliability": res["rho"],
                                 "seed": res["seed_index"], "photons": n, "condition": label,
                                 "on_screen": c["on_screen"], "briefing": c["briefing"].lower(), "trials": c["n"],
                                 "percept_says_fringes": c["percept_says_fringes"],
                                 "percept_says_two_bands": c["percept_says_two_bands"],
                                 "percept_matches_screen": c["percept_matches_screen"],
                                 "percept_matches_briefing": c.get("percept_matches_briefing", ""),
                                 "expectation_matches_screen": c["expectation_matches_screen"],
                                 "expectation_matches_briefing": c.get("expectation_matches_briefing", ""),
                                 "fringe_contrast": round(c["fringe_contrast"], 4),
                                 "class_fringes": c["class_fringes"], "class_two_clumps": c["class_two_clumps"],
                                 "class_other": c["class_other"], "pasted_counter": round(c["pasted_counter"], 3)})
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(), w.writerows(rows)


def print_tables(runs, cal, pts):
    for name, group in runs.items():
        res0 = group[0][0]
        print(f"\n=== {name}: {OBSERVER_LABEL[name].replace(chr(10), ', ')}  [{len(group)} seed(s)] ===")
        if res0["kind"] != "template":
            print("  final training loss (photographs / apparatus): "
                  + "; ".join(f"{r['train_history'][-1][1]:.4f} / {r['train_history'][-1][2]:.5f}" for r, _ in group))
            d = [r["diagnostics"] for r, _ in group]
            print("  told nothing, bright fringe screen: fringe contrast of what it expects = "
                  + spread([x["blind_expectation_contrast|wave|N=15000"] for x in d])
                  + ";  photograph error at 15,000 photons = " + spread([x["photograph_mse|N=15000"] for x in d]))
        print(f"  {'photons':>8}   {'D: briefing wins':>22} {'C: briefing wins':>22} | {'E blind: right':>20} {'F blind: right':>20} "
              f"| {'A matched: right':>20} {'B matched: right':>20}")
        for n in REGIMES:
            s = [r["sessions"][str(n)] for r, _ in group]
            print(f"  {n:>8}   {spread([x['D_deceived_wave']['percept_matches_briefing'] for x in s]):>22} "
                  f"{spread([x['C_deceived_particle']['percept_matches_briefing'] for x in s]):>22} | "
                  f"{spread([x['E_blind_wave']['percept_matches_screen'] for x in s]):>20} "
                  f"{spread([x['F_blind_particle']['percept_matches_screen'] for x in s]):>20} | "
                  f"{spread([x['A_matched_observed']['percept_matches_screen'] for x in s]):>20} "
                  f"{spread([x['B_matched_unobserved']['percept_matches_screen'] for x in s]):>20}")
        print("  when the briefing wins, what replaces the screen (robust classes: fringes / two clumps / other):")
        for n in REGIMES:
            s = [r["sessions"][str(n)] for r, _ in group]
            print(f"  {n:>8}   D: " + " / ".join(spread([x["D_deceived_wave"][k] for x in s]).strip()
                                                 for k in ("class_fringes", "class_two_clumps", "class_other"))
                  + "    C: " + " / ".join(spread([x["C_deceived_particle"][k] for x in s]).strip()
                                           for k in ("class_fringes", "class_two_clumps", "class_other")))
        for what in ("percept", "expectation"):
            line = []
            for cond, (_, stem, _) in DECEIVED.items():
                vals = [half_point(r["grids"]["N"], a["curve_" + stem.format(what)]) for r, a in group]
                line.append(f"{cond[0]}: " + ", ".join("never above half" if v is None else f"{v:,.0f}" for v in vals))
            print(f"  photons at which the briefing stops winning half the time ({what}): " + "   ".join(line))
        aud = [r["blinding_audit"] for r, _ in group]
        ok = all(a["all_readouts_locked_before_unblinding"] and a["all_hmacs_verify"] and a["all_commitment_roots_match"]
                 and a["protocol_violations"] == 0 for a in aud)
        print(f"  blinding audit: {sum(a['trials'] for a in aud):,} trials, all checks {'pass' if ok else 'FAIL'}")
    if "template" in runs:
        res, arr = runs["template"][0]
        n_grid, pi = np.array(res["grids"]["N"], dtype=float), np.array(res["grids"]["pi_top"])
        print("\n=== template observer: expectation strength at which the briefing starts winning half the time ===")
        for cond in ("D", "C"):
            need = [mf.crossing(pi, 1.0 - arr[f"sweep_{cond}_follows_briefing"][:, j], 0.5) for j in range(len(n_grid))]
            keep = [(n, p) for n, p in zip(n_grid, need) if p is not None]
            ratio = np.array([p / mf.pi_sensory(n) for n, p in keep])
            slope = np.polyfit(np.log10([n for n, _ in keep]), np.log10([p for _, p in keep]), 1)[0] if len(keep) > 3 else float("nan")
            print(f"  {cond}: " + "; ".join(f"N={int(n):,}: {p:.2g}" for n, p in keep if int(n) in (7, 86, 581, 14001, 50000))
                  + f"   -> strength / sensory precision = {ratio.mean():.2f} ± {ratio.std():.2f}, grows as N^{slope:.2f}")
    if cal:
        print("\n=== ideal observer with assumed efficiencies ===")
        e = cal["evidence_nats_per_photon"]
        print(f"  evidence per photon used: {e['wave']:.2f} nats (fringe screen), {e['particle']:.2f} nats (two-band screen); "
              f"observer allows {cal['stray']:.0%} stray light")
        print("  odds the briefing must carry to beat the screen in half the trials (powers of ten):")
        for n, row in cal["regimes"].items():
            print(f"  {int(n):>8} photons: " + "   ".join(
                f"using {eta:.3g} of them: 10^{row[f'wave|{eta:g}']['log10_odds_needed']:.1f} / 10^{row[f'particle|{eta:g}']['log10_odds_needed']:.1f}"
                for eta in cal["efficiencies"]))
        print("  trained observers, photons at which their expectation switched from briefing to screen:")
        for p in pts:
            print(f"    {p['observer']:<14} {p['screen']:<8} screen: "
                  + ("never followed the briefing" if p["n50"] is None else f"{p['n50']:.1f} photons")
                  + f"  (briefing odds {10 ** p['log10_odds']:.0f} to 1)")


def main():
    global OUT, FIG
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=str(OUT))
    parser.add_argument("--include-quick", action="store_true")
    args = parser.parse_args()
    OUT = Path(args.results)
    FIG = OUT / "figures"
    FIG.mkdir(parents=True, exist_ok=True)
    runs = load_runs(args.include_quick)
    if not runs:
        raise SystemExit("no finished observers under the results folder yet")
    print("observers found: " + ", ".join(f"{k} x{len(v)}" for k, v in runs.items()))
    cal, arrs, pts = None, None, []
    if (OUT / "calibration" / "calibration.json").exists():
        cal = json.loads((OUT / "calibration" / "calibration.json").read_text())
        arrs = np.load(OUT / "calibration" / "calibration.npz")
    fig_curves(runs)
    for name in ("template", "learned_r100", "learned_r099", "cornet_r100"):
        if name in runs:
            fig_gallery(name, *runs[name][0])
    fig_phase(runs, ["template", "learned_r100", "learned_r099", "cornet_r100"])
    if cal:
        pts = fig_calibration(cal, arrs, runs)
    write_summary(runs)
    print_tables(runs, cal, pts)
    print(f"\nfigures -> {FIG}\nsummary -> {OUT / 'summary.csv'}")


if __name__ == "__main__":
    main()
