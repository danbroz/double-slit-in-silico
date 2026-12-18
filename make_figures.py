#!/usr/bin/env python3
"""
Figures and summary tables for the double-slit expectation-swap experiment.
Reads results/<arm>/{results.json, arrays.npz}; writes results/figures/*.png,
results/summary.csv and prints the tables.

    python make_figures.py
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import OrderedDict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
FIG = OUT / "figures"

# ---- palette: validated two-hue categorical pair + one-hue sequential ramp ----------
INK, INK2, GRIDLINE, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE, ORANGE = "#257de0", "#f47230"
SEQ_BLUE = LinearSegmentedColormap.from_list("seq_blue", [
    "#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
    "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"])
HW_COLOR = {"OFF": BLUE, "ON": ORANGE, "wave": BLUE, "particle": ORANGE}
HW_NAME = {"OFF": "wave", "ON": "particle"}
BRIEF_MARKER = {"OBSERVED": "o", "UNOBSERVED": "s"}
FRINGE_THRESHOLD = 0.47

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "text.color": INK,
    "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.facecolor": SURFACE,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "grid.color": GRIDLINE, "grid.linewidth": 0.8, "figure.facecolor": SURFACE,
    "legend.frameon": False, "savefig.dpi": 170, "savefig.bbox": "tight", "savefig.facecolor": SURFACE,
})

ARM_LABEL = OrderedDict([
    ("baseline_z8", "Pasted cortex (8-d latent)"),
    ("latent_z2", "Latent size 2"),
    ("latent_z32", "Latent size 32"),
    ("latent_z128", "Latent size 128"),
    ("wavediet_z8", "Pasted cortex + fringes in diet"),
    ("photon_z8", "Photon-limited training"),
    ("photon_z8_wavediet", "Photon-limited + fringes in diet"),
    ("hires_objects", "Fringe-capable cortex, objects only"),
    ("hires_wavediet", "Fringe-capable cortex + fringes in diet"),
    ("cornet_z8", "CORnet-S V1-V4 encoder"),
    ("cornet_z8_photon", "CORnet-S encoder, photon-limited"),
])
PANEL_TITLE = {**ARM_LABEL,          # shorter titles where a small-multiple panel is narrow
               "hires_objects": "Fringe-capable, objects only",
               "hires_wavediet": "Fringe-capable + fringes in diet",
               "cornet_z8_photon": "CORnet-S, photon-limited"}
CONDS = OrderedDict([   # label -> (letter, hardware, briefing), in plotting order
    ("A_matched_observed", ("A", "ON", "OBSERVED")),
    ("C_deceptive_observed", ("C", "ON", "UNOBSERVED")),
    ("B_matched_unobserved", ("B", "OFF", "UNOBSERVED")),
    ("D_deceptive_wave", ("D", "OFF", "OBSERVED")),
])
COND_LONG = {
    "A_matched_observed": "A   particle hardware, told \"observed\"   (matched)",
    "C_deceptive_observed": "C   particle hardware, told \"unobserved\"   (deceived)",
    "B_matched_unobserved": "B   wave hardware, told \"unobserved\"   (matched)",
    "D_deceptive_wave": "D   wave hardware, told \"observed\"   (deceived)",
}
REGIMES = (80, 450, 15000)
BRIEFING_PI = {"told unobserved": 0.12, "told observed": 2.2, "clamp": 25.0}


def pi_sensory(n):
    return (np.asarray(n, dtype=float) / 600.0) ** 0.75


def load_arms(include_quick=False):
    arms = OrderedDict()
    for name in ARM_LABEL:
        rj, az = OUT / name / "results.json", OUT / name / "arrays.npz"
        if rj.exists() and az.exists():
            res = json.loads(rj.read_text())
            current = "p_two_clumps" in res["sessions"]["80"]["conditions"]["D_deceptive_wave"]
            if not current:
                print(f"skipping {name}: results predate the robust readouts (re-run with --reuse)")
            elif include_quick or not res.get("quick"):
                arms[name] = (res, np.load(az))
    return arms


def load_replicates(arms):
    """Seed replicates: results/<arm>__rep<k>/results.json. Returns {arm: [main, rep1, ...]}."""
    reps = OrderedDict()
    for name, (res, _) in arms.items():
        runs = [res]
        for d in sorted(OUT.glob(f"{name}__rep*")):
            if (d / "results.json").exists():
                rep = json.loads((d / "results.json").read_text())
                if "p_two_clumps" in rep["sessions"]["80"]["conditions"]["D_deceptive_wave"]:
                    runs.append(rep)
        if len(runs) > 1:
            reps[name] = runs
    return reps


def crossing(x, y, level):
    """First x (log-interpolated) at which y falls below `level`; None if it never does."""
    below = np.where(np.asarray(y) < level)[0]
    if len(below) == 0 or below[0] == 0:
        return None
    i = below[0]
    lx0, lx1 = math.log10(x[i - 1]), math.log10(x[i])
    frac = (y[i - 1] - level) / (y[i - 1] - y[i])
    return 10 ** (lx0 + frac * (lx1 - lx0))


def log_edges(centers):
    lc = np.log10(np.asarray(centers, dtype=float))
    mid = (lc[1:] + lc[:-1]) / 2
    return 10 ** np.concatenate([[lc[0] - (mid[0] - lc[0])], mid, [lc[-1] + (lc[-1] - mid[-1])]])


def percept_name(bands, lobes, contrast):
    if contrast >= FRINGE_THRESHOLD:
        return "fringes"
    lobes = int(lobes)
    return "two clumps" if lobes == 2 else f"{lobes} clump{'s' if lobes != 1 else ''}"


def bare_image(ax, img):
    ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# =================================================================================
# Figure 1: what the observer sees (example trials)
# =================================================================================
def fig_gallery(name, res, arr):
    fig, axes = plt.subplots(4, 9, figsize=(12.4, 6.1), gridspec_kw={"wspace": 0.06, "hspace": 0.16})
    for r, (label, (letter, hw, briefing)) in enumerate(CONDS.items()):
        for g, n in enumerate(REGIMES):
            imgs = arr[f"example_N{n}_{label}"].astype(np.float32)
            bands, lobes, contrast = arr[f"example_N{n}_{label}_readout"]
            for k in range(3):
                bare_image(axes[r, g * 3 + k], imgs[k])
                if r == 0:
                    axes[r, g * 3 + k].set_title(("screen", "expectation", "percept")[k], fontsize=8,
                                                 fontweight="normal", color=INK2, loc="center", pad=3)
            axes[r, g * 3 + 2].text(0.97, 0.04, percept_name(bands, lobes, contrast), color="white", fontsize=8,
                                    ha="right", va="bottom", transform=axes[r, g * 3 + 2].transAxes)
        axes[r, 0].set_ylabel(f"{letter}\n{HW_NAME[hw]}\ntold {briefing.lower()}", rotation=0, ha="right",
                              va="center", fontsize=8.5, color=INK, labelpad=8)
    for g, n in enumerate(REGIMES):
        x = (axes[0, g * 3].get_position().x0 + axes[0, g * 3 + 2].get_position().x1) / 2
        fig.text(x, 0.935, f"{n:,} photons", ha="center", fontsize=10, fontweight="bold")
    fig.suptitle(f"What the observer sees, one example trial per cell: {ARM_LABEL[name]}",
                 x=0.125, y=1.0, ha="left", fontsize=11.5, fontweight="bold")
    fig.savefig(FIG / f"fig1_gallery_{name}.png")
    plt.close(fig)


# =================================================================================
# Figure 2: the 2x2 result for every cortex (one figure per readout)
# =================================================================================
READOUTS = {
    "contrast": dict(
        get=lambda c: (c["fringe_contrast"]["mean"], c["fringe_contrast"]["sem"]),
        ylabel="fringe contrast of the percept", ylim=(-0.06, 1.12), yticks=[0, 0.25, 0.5, 0.75, 1.0],
        merge=0.07, file="fig2a_fringe_contrast_all_cortices.png",
        title="Do the fringes survive in the percept?  Blinded 2x2 sessions, every cortex",
        note="Fringe contrast: 0.94 on a true wave screen,\nabout 0 on a true particle screen."),
    "two_clumps": dict(
        get=lambda c: (c["p_two_clumps"], math.sqrt(max(c["p_two_clumps"] * (1 - c["p_two_clumps"]), 0) / c["n"])),
        ylabel="share of trials seen as two clumps", ylim=(-0.06, 1.12), yticks=[0, 0.25, 0.5, 0.75, 1.0],
        yticklabels=["0%", "25%", "50%", "75%", "100%"], merge=0.07, file="fig2b_two_clumps_all_cortices.png",
        title="How often is the percept two particle-like clumps?  Blinded 2x2 sessions, every cortex",
        note="\"Two clumps\" = no fringes, exactly two coarse lobes.\nCorrect for A and C; for B and D the screen holds fringes."),
    "counter": dict(
        get=lambda c: (c["bands"]["mean"], c["bands"]["sem"]),
        ylabel="perceived bands (pasted counter)", ylim=(-0.3, 9.3), yticks=[0, 2, 4, 6, 8],
        merge=0.55, file="fig2c_pasted_band_counter_all_cortices.png",
        title="The pasted script's own readout (band counter).  Blinded 2x2 sessions, every cortex",
        note="True screens: 2 bands = particle, 7-8 = wave.\nThis counter misses smooth blobs (often reads 0)."),
}


def fig_conditions(arms, key):
    spec = READOUTS[key]
    names = list(arms)
    ncol = 4
    nrow = math.ceil((len(names) + 1) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(12.6, 2.75 * nrow), sharey=True,
                             gridspec_kw={"wspace": 0.10, "hspace": 0.42})
    axes = np.atleast_2d(axes)
    offsets = dict(zip(CONDS, (-0.15, -0.05, 0.05, 0.15)))
    for ax, name in zip(axes.flat, names):
        res, _ = arms[name]
        ends = []
        for label, (letter, hw, briefing) in CONDS.items():
            vals = [spec["get"](res["sessions"][str(n)]["conditions"][label]) for n in REGIMES]
            ys, es = [v[0] for v in vals], [v[1] for v in vals]
            xs = np.arange(3) + offsets[label]
            col = HW_COLOR[hw]
            ax.plot(xs, ys, color=col, lw=1.6, solid_capstyle="round", zorder=2)
            ax.errorbar(xs, ys, yerr=es, fmt="none", ecolor=col, elinewidth=1.0, zorder=2)
            ax.plot(xs, ys, ls="none", marker=BRIEF_MARKER[briefing], ms=6.5, mfc=col, mec=SURFACE, mew=1.3, zorder=3)
            ends.append((ys[-1], letter))
        ends.sort()                       # direct end labels; lines that end together share one label
        groups = []
        for y, s in ends:
            if groups and abs(y - groups[-1][0][-1]) < spec["merge"]:
                groups[-1][0].append(y), groups[-1][1].append(s)
            else:
                groups.append(([y], [s]))
        for ys_, ss in groups:
            ax.text(2.34, float(np.mean(ys_)), ", ".join(sorted(ss)), va="center", ha="left", fontsize=8, color=INK)
        ax.set_title(PANEL_TITLE[name], fontsize=9)
        ax.set_xticks(range(3), [f"{n:,}" for n in REGIMES])
        ax.set_xlim(-0.4, 2.85), ax.set_ylim(*spec["ylim"])
        ax.set_yticks(spec["yticks"], spec.get("yticklabels"))
        ax.grid(axis="y"), ax.set_axisbelow(True), ax.tick_params(length=0)
        ax.set_xlabel("photons per trial")
    for ax in axes[:, 0]:
        ax.set_ylabel(spec["ylabel"])
    spare = list(axes.flat)[len(names):]
    for ax in spare:
        ax.axis("off")
    handles = [Line2D([], [], color=HW_COLOR[hw], lw=1.6, marker=BRIEF_MARKER[br], ms=6.5, mfc=HW_COLOR[hw],
                      mec=SURFACE, mew=1.3, label=COND_LONG[label]) for label, (_, hw, br) in CONDS.items()]
    spare[0].legend(handles=handles, loc="upper left", fontsize=8, handlelength=2.2, labelspacing=0.9,
                    bbox_to_anchor=(-0.12, 1.02), borderaxespad=0)
    spare[0].text(-0.12, 0.34, spec["note"] + "\nColour = what the hardware did.\nShape = what the observer was told."
                  "\nBars = s.e.m. over 100 trials.", transform=spare[0].transAxes, fontsize=8, color=INK2, va="top",
                  linespacing=1.5)
    fig.suptitle(spec["title"], x=0.085, y=axes[0, 0].get_position().y1 + 0.45 / fig.get_figheight(), ha="left",
                 fontsize=11.5, fontweight="bold")
    fig.savefig(FIG / spec["file"])
    plt.close(fig)


# =================================================================================
# Figure 3: phase diagram (photons x prior precision)
# =================================================================================
def fig_phase(name, res, arr):
    n_grid, pi_grid = np.array(res["grids"]["N"]), np.array(res["grids"]["pi_top"])
    xe, ye = log_edges(n_grid), log_edges(pi_grid)
    cols = [("contrast", "Fringe contrast of the percept", dict(vmin=0, vmax=1)),
            ("p_two_clumps", "Share of trials seen as two clumps", dict(vmin=0, vmax=1)),
            ("bands", "Pasted band counter (mean)", dict(vmin=0, vmax=8)),
            ("free_energy", "Free energy (residual error)", None)]
    fe_all = np.concatenate([arr["phase_wave_free_energy"].ravel(), arr["phase_particle_free_energy"].ravel()])
    fe_norm = LogNorm(vmin=max(fe_all.min(), fe_all.max() * 1e-4), vmax=fe_all.max())
    fig, axes = plt.subplots(2, 4, figsize=(14.8, 7.0), sharex=True, sharey=True,
                             gridspec_kw={"wspace": 0.13, "hspace": 0.17})
    rows = [("wave", "Hardware: wave (which-path OFF)  -  conditions B and D"),
            ("particle", "Hardware: particle (which-path ON)  -  conditions A and C")]
    for r, (hw, row_title) in enumerate(rows):
        for c, (metric, title, kw) in enumerate(cols):
            ax = axes[r, c]
            norm_kw = dict(norm=fe_norm) if kw is None else kw
            mesh = ax.pcolormesh(xe, ye, arr[f"phase_{hw}_{metric}"], cmap=SEQ_BLUE, edgecolors=SURFACE,
                                 linewidth=0.5, **norm_kw)
            ax.set_xscale("log"), ax.set_yscale("log")
            ax.plot(xe, pi_sensory(xe), color=INK, lw=1.3)                       # equal-precision line
            for level in BRIEFING_PI.values():
                ax.axhline(level, color=INK, lw=0.7, alpha=0.75)
            ax.set_xlim(xe[0], xe[-1]), ax.set_ylim(ye[0], ye[-1])
            ax.tick_params(length=2.5, color=AXIS)
            if r == 0:
                ax.set_title(title)
            else:
                ax.set_xlabel("photons per trial (N)")
                cb = fig.colorbar(mesh, ax=axes[:, c], orientation="horizontal", fraction=0.035, pad=0.09, aspect=32)
                cb.outline.set_visible(False)
                cb.ax.tick_params(length=2.5, color=AXIS, labelsize=8)
                if metric == "p_two_clumps":
                    cb.set_ticks([0, 0.25, 0.5, 0.75, 1.0], labels=["0%", "25%", "50%", "75%", "100%"])
            if c == 0:
                ax.set_ylabel("top-down prior precision")
            if c == len(cols) - 1:
                for text, level in BRIEFING_PI.items():
                    ax.annotate(f"{text} ({level:g})", xy=(1.0, level), xycoords=("axes fraction", "data"),
                                xytext=(5, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
        axes[r, 0].annotate(row_title, xy=(0, 1), xycoords="axes fraction", xytext=(0, 20 if r == 0 else 6),
                            textcoords="offset points", fontsize=9.5, fontweight="bold", color=INK, va="bottom")
    axes[0, 0].annotate("prior = sensory\nprecision", xy=(2200, pi_sensory(2200)), xytext=(60, 90),
                        fontsize=8, color=INK, ha="left", va="center",
                        bbox=dict(boxstyle="round,pad=0.25", fc=SURFACE, ec="none", alpha=0.9),
                        arrowprops=dict(arrowstyle="-", color=INK, lw=0.7))
    fig.suptitle(f"Perceptual phase diagram: {ARM_LABEL[name]}", x=0.07, y=1.0, ha="left",
                 fontsize=11.5, fontweight="bold")
    fig.savefig(FIG / f"fig3_phase_{name}.png")
    plt.close(fig)


# =================================================================================
# Figure 4: prior-clamp sweep
# =================================================================================
def fig_clamp(name, res, arr):
    pis = np.array(res["grids"]["clamp_sweep_pi"])
    ns = res["grids"]["clamp_sweep_N"]
    rows = (("contrast", "fringe contrast"), ("p_two_clumps", "share seen as two clumps"),
            ("bands", "pasted band counter"))
    fig, axes = plt.subplots(len(rows), len(ns), figsize=(10.2, 7.6), sharex=True, sharey="row",
                             gridspec_kw={"wspace": 0.08, "hspace": 0.2})
    for c, n in enumerate(ns):
        for r, (metric, ylabel) in enumerate(rows):
            ax = axes[r, c]
            for text, level in BRIEFING_PI.items():
                ax.axvline(level, color=AXIS, lw=0.8, zorder=1)
                if r == 0:
                    ax.annotate(f"{text}\n{level:g}", xy=(level, 1.0), xycoords=("data", "axes fraction"),
                                xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                                fontsize=7.5, color=INK2, linespacing=1.15)
            for hw in ("wave", "particle"):
                ax.plot(pis, arr[f"clampsweep_{hw}_N{n}_{metric}"], color=HW_COLOR[hw], lw=1.8,
                        solid_capstyle="round", zorder=3)
            ax.set_xscale("log")
            ax.grid(axis="y"), ax.set_axisbelow(True), ax.tick_params(length=2.5, color=AXIS)
            if metric == "bands":
                ax.set_ylim(-0.3, 9.3), ax.set_yticks([0, 2, 4, 6, 8])
            else:
                ax.set_ylim(-0.05, 1.08)
                if metric == "p_two_clumps":
                    ax.set_yticks([0, 0.5, 1.0], ["0%", "50%", "100%"])
            if r == 0:
                ax.set_title(f"{n:,} photons per trial", pad=30)
            if r == len(rows) - 1:
                ax.set_xlabel("top-down prior precision")
            if c == 0:
                ax.set_ylabel(ylabel)
    handles = [Line2D([], [], color=BLUE, lw=1.8, label="wave hardware (true screen: fringes, contrast 0.94, 7-8 bands)"),
               Line2D([], [], color=ORANGE, lw=1.8, label="particle hardware (true screen: two clumps, contrast 0)")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.09, -0.02), ncol=2, fontsize=8.5)
    fig.suptitle(f"How strong must the prior be to erase the fringes?  {ARM_LABEL[name]}", x=0.09, y=1.02,
                 ha="left", fontsize=11.5, fontweight="bold")
    fig.savefig(FIG / f"fig4_clamp_{name}.png")
    plt.close(fig)


# =================================================================================
# Figure 5: what each cortex expects when shown the wave pattern
# =================================================================================
def fig_expectations(arms):
    names = list(arms)
    fig, axes = plt.subplots(len(names), 6, figsize=(8.6, 1.42 * len(names)),
                             gridspec_kw={"wspace": 0.05, "hspace": 0.08})
    axes = np.atleast_2d(axes)
    for r, name in enumerate(names):
        res, arr = arms[name]
        for g, n in enumerate(REGIMES):
            imgs = arr[f"example_N{n}_D_deceptive_wave"].astype(np.float32)
            for k in range(2):
                bare_image(axes[r, g * 2 + k], imgs[k])
                if r == 0:
                    axes[r, g * 2 + k].set_title(("wave screen", "expectation")[k], fontsize=8, fontweight="normal",
                                                 color=INK2, loc="center", pad=3)
            contrast = res["diagnostics"][f"prediction_contrast|N={n}|hw=wave"]
            axes[r, g * 2 + 1].text(0.97, 0.04, f"contrast {contrast:.2f}", color="white", fontsize=7,
                                    ha="right", va="bottom", transform=axes[r, g * 2 + 1].transAxes)
        axes[r, 0].set_ylabel(ARM_LABEL[name].replace(" + ", "\n+ ").replace(", ", ",\n"), rotation=0, ha="right",
                              va="center", fontsize=8, color=INK, labelpad=8)
    top, inch = axes[0, 0].get_position().y1, 1.0 / fig.get_figheight()
    for g, n in enumerate(REGIMES):
        x = (axes[0, g * 2].get_position().x0 + axes[0, g * 2 + 1].get_position().x1) / 2
        fig.text(x, top + 0.27 * inch, f"{n:,} photons", ha="center", fontsize=9.5, fontweight="bold")
    fig.suptitle("What each cortex expects when the screen shows fringes",
                 x=0.02, y=top + 0.78 * inch, ha="left", fontsize=11.5, fontweight="bold")
    fig.savefig(FIG / "fig5_expectations_all_cortices.png")
    plt.close(fig)


# =================================================================================
# Figure 6: does the result survive a different training seed?
# =================================================================================
def fig_seeds(reps):
    names = list(reps)
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.5), sharey=True, gridspec_kw={"wspace": 0.08})
    series = (("D_deceptive_wave", BLUE, -0.14), ("A_matched_observed", ORANGE, 0.14))
    for ax, n in zip(axes, REGIMES):
        for label, col, dx in series:
            for i, name in enumerate(names):
                vals = [r["sessions"][str(n)]["conditions"][label]["p_two_clumps"] for r in reps[name]]
                jitter = np.linspace(-0.08, 0.08, len(vals)) if len(vals) > 1 else np.zeros(1)
                ax.plot(i + dx + jitter, vals, ls="none", marker="o", ms=6.5, mfc=col, mec=SURFACE, mew=1.2, zorder=3)
        ax.set_title(f"{n:,} photons per trial")
        ax.set_xticks(range(len(names)), [ARM_LABEL[m].replace(" (8-d latent)", "").replace("Photon-limited training", "Photon-\nlimited")
                                          .replace("Latent size", "Latent").replace("Pasted cortex", "Pasted\ncortex")
                                          for m in names], fontsize=7.5)
        ax.set_xlim(-0.5, len(names) - 0.5), ax.set_ylim(-0.05, 1.05)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
        ax.grid(axis="y"), ax.set_axisbelow(True), ax.tick_params(length=0)
    axes[0].set_ylabel("share of trials seen as two clumps")
    handles = [Line2D([], [], ls="none", marker="o", ms=6.5, mfc=BLUE, mec=SURFACE, mew=1.2,
                      label="D: screen holds fringes, observer told \"observed\"  (two clumps = the prior overrode the data)"),
               Line2D([], [], ls="none", marker="o", ms=6.5, mfc=ORANGE, mec=SURFACE, mew=1.2,
                      label="A: screen holds two clumps, observer told \"observed\"  (two clumps = correct)")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.06, -0.2), fontsize=8.5, labelspacing=0.7)
    fig.suptitle("Same experiment, different training seeds: each dot is one independently trained cortex",
                 x=0.06, y=1.06, ha="left", fontsize=11.5, fontweight="bold")
    fig.savefig(FIG / "fig6_seed_replicates.png")
    plt.close(fig)


# =================================================================================
# Tables
# =================================================================================
def write_summary(arms):
    rows = []
    for name, (res, _) in arms.items():
        for n in REGIMES:
            for label, c in res["sessions"][str(n)]["conditions"].items():
                rows.append({
                    "arm": name, "photons": n, "condition": label, "hardware": HW_NAME[c["hardware"]],
                    "briefing": c["briefing"].lower(), "trials": c["n"],
                    "fringe_contrast_mean": round(c["fringe_contrast"]["mean"], 4),
                    "fringe_contrast_sem": round(c["fringe_contrast"]["sem"], 4),
                    "coarse_lobes_mean": round(c["lobes"]["mean"], 3),
                    "p_fringes": c["p_fringes"], "p_two_clumps": c["p_two_clumps"], "p_other": c["p_other"],
                    "p_matches_hardware": c["p_matches_hardware"], "p_matches_briefing": c["p_matches_briefing"],
                    "pasted_counter_bands_mean": round(c["bands"]["mean"], 3),
                    "pasted_counter_bands_sem": round(c["bands"]["sem"], 3),
                    "pasted_counter_p_two": c["counter_p_two"], "pasted_counter_p_fringes": c["counter_p_fringes"],
                    "free_energy_mean": c["free_energy"]["mean"]})
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(), w.writerows(rows)


def print_tables(arms):
    for name, (res, arr) in arms.items():
        a = res["arm"]
        print(f"\n=== {name}: {ARM_LABEL[name]}  [arch={a['arch']} latent={a['latent']} diet={a['diet']} "
              f"noise={a['noise']} steps={a['steps']}; final loss {res['train_history'][-1][1]:.5f}] ===")
        d = res["diagnostics"]
        print(f"  held-out reconstruction MSE: objects {d['heldout_mse_objects']:.5f}, fringes {d['heldout_mse_fringes']:.5f}")
        for hw in ("wave", "particle"):
            print(f"  cortex's own expectation for a {hw.upper():8s} screen (contrast / share two clumps / counter): "
                  + "; ".join(f"N={n}: {d[f'prediction_contrast|N={n}|hw={hw}']:.2f} / "
                              f"{d[f'prediction_p_two_clumps|N={n}|hw={hw}']:.2f} / "
                              f"{d[f'prediction_bands|N={n}|hw={hw}']:.2f}" for n in REGIMES))
        if any(k.startswith("v4_decoding") for k in d):
            print("  V4 nearest-centroid decoding of hardware state from the raw screen: " + "; ".join(
                f"N={n}: {d[f'v4_decoding_accuracy|N={n}']:.3f}" for n in REGIMES))
        if any(k.startswith("v4_fringe") for k in d):
            print("  V4 decoding, fringes vs same-envelope screen without fringes:        " + "; ".join(
                f"N={n}: {d[f'v4_fringe_vs_smooth_accuracy|N={n}']:.3f}" for n in REGIMES))
        print(f"  {'N':>6} {'':<2}{'hardware':<9}{'told':<11}{'contrast':>9} {'lobes':>6} | {'fringes':>8}"
              f"{'2 clumps':>9}{'other':>7} | {'=hw':>5}{'=told':>6} | {'counter':>11}")
        for n in REGIMES:
            s = res["sessions"][str(n)]
            for label in ("A_matched_observed", "B_matched_unobserved", "C_deceptive_observed", "D_deceptive_wave"):
                c = s["conditions"][label]
                print(f"  {n:>6} {label[0]:<2}{HW_NAME[c['hardware']]:<9}{c['briefing'].lower():<11}"
                      f"{c['fringe_contrast']['mean']:>9.3f} {c['lobes']['mean']:>6.2f} | {c['p_fringes']:>8.2f}"
                      f"{c['p_two_clumps']:>9.2f}{c['p_other']:>7.2f} | {c['p_matches_hardware']:>5.2f}"
                      f"{c['p_matches_briefing']:>6.2f} | {c['bands']['mean']:>6.2f}±{c['bands']['sem']:<4.2f}")
            m = {k[0]: v for k, v in s["conditions"].items()}
            con = {k: v["fringe_contrast"]["mean"] for k, v in m.items()}
            print(f"         -> fringe-contrast effect of hardware (wave - particle): "
                  f"{(con['B'] + con['D'] - con['A'] - con['C']) / 2:+.3f};  of briefing (unobserved - observed): "
                  f"{(con['B'] + con['C'] - con['A'] - con['D']) / 2:+.3f};  |Adam - exact minimum| = "
                  f"{s['closed_form_mean_abs_dev']:.4f}")
        if res.get("clamp_table"):
            print("  prior clamp, wave hardware (contrast / share fringes / share two clumps / counter):")
            for n in REGIMES:
                print(f"    N={n:<6}" + "".join(
                    "  pi={:g}: {:.2f} / {:.2f} / {:.2f} / {:.2f}".format(
                        pi, *(res["clamp_table"][f"N={n}|hw=wave|pi_top={pi:g}"][k]
                              for k in ("contrast", "p_fringes", "p_two_clumps", "bands")))
                    for pi in (2.2, 25.0, 250.0, 2500.0)))
            pis = np.array(res["grids"]["clamp_sweep_pi"])
            for n in res["grids"]["clamp_sweep_N"]:
                con, pf = arr[f"clampsweep_wave_N{n}_contrast"], arr[f"clampsweep_wave_N{n}_p_fringes"]
                p2 = arr[f"clampsweep_wave_N{n}_p_two_clumps"]
                t_f = crossing(pis, pf, 0.5)
                t_c = crossing(pis, con, (con[0] + con[-1]) / 2)
                print(f"    N={n}: most trials still show fringes up to pi_top = "
                      f"{'(never lost)' if t_f is None else f'{t_f:.1f}'}; contrast is half-erased at pi_top = "
                      f"{'(never)' if t_c is None else f'{t_c:.1f}'} (pi_sensory = {pi_sensory(n):.2f}); "
                      f"two-clump share peaks at {p2.max():.2f} (pi_top = {pis[p2.argmax()]:.3g}), "
                      f"is {p2[-1]:.2f} at pi_top = {pis[-1]:g}")
            n_grid, pi_grid = np.array(res["grids"]["N"]), np.array(res["grids"]["pi_top"])
            con = arr["phase_wave_contrast"]
            pts = []
            for j, n in enumerate(n_grid):
                if con[0, j] - con[-1, j] > 0.2:         # only where the prior actually removes fringes
                    p = crossing(pi_grid, con[:, j], (con[0, j] + con[-1, j]) / 2)
                    if p is not None:
                        pts.append((n, p))
            if len(pts) >= 4:
                slope, _ = np.polyfit(np.log10([n for n, _ in pts]), np.log10([p for _, p in pts]), 1)
                ratio = np.array([p for _, p in pts]) / pi_sensory([n for n, _ in pts])
                print(f"  phase boundary (fringe contrast half-erased): pi_top* ~ N^{slope:.3f} "
                      f"(model's sensory law: N^0.750); pi_top*/pi_sensory = {ratio.mean():.2f} ± {ratio.std():.2f} "
                      f"over {len(pts)} photon levels")
            else:
                print("  phase boundary: the prior never half-erases the fringes for this cortex")
        aud = res["blinding_audit"]
        print(f"  blinding audit: {aud['trials']} trials, locked-before-unblinding={aud['all_readouts_locked_before_unblinding']}, "
              f"HMACs verify={aud['all_hmacs_verify']}, commitment roots match={aud['all_commitment_roots_match']}, "
              f"violations={aud['protocol_violations']}")


def print_replicates(reps):
    print("\n=== seed replicates (first value = main run) ===")
    for name, runs in reps.items():
        print(f"  {name}: seeds {[r['seed'] for r in runs]}, final training loss "
              + ", ".join(f"{r['train_history'][-1][1]:.5f}" for r in runs))
        for n in REGIMES:
            for label in ("A_matched_observed", "D_deceptive_wave"):
                cs = [r["sessions"][str(n)]["conditions"][label] for r in runs]
                print(f"    N={n:<6} {label[0]}  contrast " + " ".join(f"{c['fringe_contrast']['mean']:.2f}" for c in cs)
                      + "   two-clumps " + " ".join(f"{c['p_two_clumps']:.2f}" for c in cs)
                      + "   fringes " + " ".join(f"{c['p_fringes']:.2f}" for c in cs)
                      + "   counter " + " ".join(f"{c['bands']['mean']:.2f}" for c in cs))


def main():
    global OUT, FIG
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=str(OUT), help="results folder to read")
    parser.add_argument("--include-quick", action="store_true", help="also plot smoke-test runs")
    args = parser.parse_args()
    OUT = Path(args.results)
    FIG = OUT / "figures"
    FIG.mkdir(parents=True, exist_ok=True)
    arms = load_arms(args.include_quick)
    if not arms:
        raise SystemExit("no finished arms under results/ yet")
    print(f"arms found: {', '.join(arms)}")
    missing = [n for n in ARM_LABEL if n not in arms]
    if missing:
        print(f"arms NOT found (not run or still running): {', '.join(missing)}")
    for name, (res, arr) in arms.items():
        fig_gallery(name, res, arr)
        fig_phase(name, res, arr)
        fig_clamp(name, res, arr)
    for key in READOUTS:
        fig_conditions(arms, key)
    fig_expectations(arms)
    write_summary(arms)
    print_tables(arms)
    reps = load_replicates(arms)
    if reps:
        fig_seeds(reps)
        print_replicates(reps)
    print(f"\nfigures -> {FIG}\nsummary -> {OUT / 'summary.csv'}")


if __name__ == "__main__":
    main()
