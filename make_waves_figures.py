#!/usr/bin/env python3
"""
Figures and scorecard for the waves-only benchmark suite. Reads results_waves/step*.json/.npz;
writes results_waves/figures/*.png, results_waves/scorecard.csv and prints the scorecard.

    python make_waves_figures.py
"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("make_figures", ROOT / "make_figures.py")
mf = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = mf
_spec.loader.exec_module(mf)            # shared palette and style

import matplotlib.pyplot as plt         # noqa: E402
from matplotlib.lines import Line2D     # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

OUT = ROOT / "results_waves"
FIG = OUT / "figures"
INK, INK2, GRIDLINE, AXIS, SURFACE = mf.INK, mf.INK2, mf.GRIDLINE, mf.AXIS, mf.SURFACE
BLUE, ORANGE, AQUA, YELLOW = mf.BLUE, mf.ORANGE, "#00b894", "#f2a600"       # categorical slots 1-4, fixed order
MAGENTA = "#ee7fac"                                                          # slot 5: the collapsing wave
GOOD, CRITICAL = "#0aac23", "#dc3c3d"                                        # status colours (pass / fail only)
RAMP = ["#84b9f3", "#257de0", "#0e3d7e"]                                     # one-hue ordinal ramp
MODEL_COLOR = {"quantum wave": BLUE, "classical wave": ORANGE, "pilot wave": AQUA, "particles only": YELLOW,
               "collapsing wave": MAGENTA}
PASS = {"fringes": 0.5, "which_path": 0.1, "anticorrelation": 0.5, "two_quantum": 0.25, "chsh": 2.2, "tracks": 0.8}


def load(step):
    return json.loads((OUT / f"step{step}.json").read_text()), np.load(OUT / f"step{step}.npz")


def tidy(ax, grid="y"):
    if grid:
        ax.grid(axis=grid)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5, color=AXIS)


def title(fig, text, x=0.06, y=1.0):
    fig.suptitle(text, x=x, y=y, ha="left", fontsize=11.5, fontweight="bold")


# ---------------------------------------------------------------------------------
def fig_step1(s, a):
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.2), gridspec_kw={"wspace": 0.2, "hspace": 0.32})
    zs = s["parameters"]["z_screen"] / 2
    for ax, key, text in ((axes[0, 0], "snapshot_mid", "The wave in flight"),
                          (axes[0, 1], "snapshot_end", "The same wave after it has entered the pixel channels")):
        img = a[key].T
        ax.imshow(img / img.max(), cmap="gray", vmin=0, vmax=0.6, origin="lower", aspect="equal", interpolation="nearest")
        ax.axhline(zs, color=ORANGE, lw=1.0)
        ax.annotate("screen: pixel channels start here", xy=(4, zs), xytext=(0, 4), textcoords="offset points",
                    color="white", fontsize=8, va="bottom")
        ax.annotate("two slits", xy=(a[key].shape[0] / 2, s["parameters"]["z0"] / 2), xytext=(0, -12),
                    textcoords="offset points", color="white", fontsize=8, ha="center")
        ax.set_title(text), ax.set_xticks([]), ax.set_yticks([])
        for sp_ in ax.spines.values():
            sp_.set_visible(False)

    ax = axes[1, 0]
    x = np.arange(a["p_both"].size) - a["p_both"].size / 2
    ref = a["reference"] / a["reference"].sum()
    rec = a["p_both"] / a["p_both"].sum()
    ax.plot(x, ref, color=ORANGE, lw=4.0, alpha=0.55, solid_capstyle="round")
    ax.plot(x, rec, color=BLUE, lw=1.4)
    ax.set_xlim(-300, 300), ax.set_yticks([]), ax.set_xlabel("position across the screen (lattice sites)")
    ax.set_title("Where the quantum is recorded")
    ax.legend(handles=[Line2D([], [], color=BLUE, lw=1.4, label="weight of the wave in each pixel channel"),
                       Line2D([], [], color=ORANGE, lw=4.0, alpha=0.55, label="intensity of the same wave with no screen")],
              loc="upper left", bbox_to_anchor=(0, -0.17), fontsize=8, borderaxespad=0)
    tidy(ax, grid=None)
    ax.spines["left"].set_visible(False)

    ax = axes[1, 1]
    cats = ["none", "exactly_one", "two_or_more"]
    labels = ["no pixel fires", "exactly one fires", "two or more fire"]
    one, wave = s["pixels_fired"]["one_quantum"], s["pixels_fired"]["classical_wave_same_energy"]
    for i, (data, colour, dx) in enumerate(((one, BLUE, -0.19), (wave, ORANGE, 0.19))):
        vals = [data[c] for c in cats]
        ax.bar(np.arange(3) + dx, vals, width=0.34, color=colour, edgecolor=SURFACE, linewidth=2)
        for j, v in enumerate(vals):
            ax.text(j + dx, v + 0.02, f"{v:.0%}" if v >= 0.005 else ("0%" if v == 0 else f"{v:.1%}"), ha="center",
                    fontsize=8, color=INK)
    ax.set_xticks(range(3), labels), ax.set_ylim(0, 1.12), ax.set_yticks([0, 0.5, 1.0], ["0%", "50%", "100%"])
    ax.set_title("How many pixels fire")
    ax.legend(handles=[Line2D([], [], color=BLUE, lw=6, label="one quantum of the field"),
                       Line2D([], [], color=ORANGE, lw=6, label="classical wave carrying the same energy")],
              loc="upper left", bbox_to_anchor=(0, -0.12), fontsize=8, borderaxespad=0, ncol=2)
    tidy(ax)
    title(fig, "Step 1. The detector is part of the wave: no click rule, no random numbers", x=0.09, y=0.96)
    fig.savefig(FIG / "waves1_detector_in_the_wave.png")
    plt.close(fig)


def fig_step2(s, a):
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.6), gridspec_kw={"wspace": 0.22, "hspace": 0.62})
    n = a["patterns"].shape[1]
    x = np.arange(n) - n / 2
    ax = axes[0, 0]
    picks = [(0, "marker knows nothing"), (9, "marker half informed"), (18, "marker knows the path")]
    norm = a["patterns"][0].max()
    for (i, text), colour in zip(picks, RAMP):
        ax.plot(x, a["patterns"][i] / norm, color=colour, lw=1.6, label=text)
    ax.set_xlim(-260, 260), ax.set_yticks([]), ax.set_xlabel("position across the screen")
    ax.set_title("Fringes fade as a marker at the slits learns the path")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.2), borderaxespad=0, ncol=3)
    tidy(ax, grid=None)
    ax.spines["left"].set_visible(False)

    ax = axes[0, 1]
    arc = np.linspace(0, np.pi / 2, 100)
    ax.plot(np.sin(arc), np.cos(arc), color=AXIS, lw=1.2)
    ax.plot(s["marker"]["path_knowledge"], s["marker"]["relative_fringe_contrast"], ls="none", marker="o", ms=6.5,
            mfc=BLUE, mec=SURFACE, mew=1.2)
    ax.annotate("grey arc: contrast² + knowledge² = 1", xy=(0.03, 0.05), fontsize=8, color=INK2)
    ax.set_xlabel("what the marker knows about the path"), ax.set_ylabel("fringe contrast (relative)")
    ax.set_xlim(-0.03, 1.05), ax.set_ylim(-0.03, 1.05), ax.set_aspect("equal")
    ax.set_title("A smooth trade-off, not a switch")
    tidy(ax, grid="both")

    ax = axes[1, 0]
    ax.plot(x, (a["eraser_plus"] + a["eraser_minus"]) / norm, color=INK2, lw=1.2, label="all records (path known): no fringes")
    ax.plot(x, a["eraser_plus"] / norm, color=BLUE, lw=1.6, label="records sorted by marker result +")
    ax.plot(x, a["eraser_minus"] / norm, color=ORANGE, lw=1.6, label="records sorted by marker result −")
    ax.set_xlim(-260, 260), ax.set_yticks([]), ax.set_xlabel("position across the screen")
    ax.set_title("Erasing the path information brings the fringes back")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.2), borderaxespad=0)
    tidy(ax, grid=None)
    ax.spines["left"].set_visible(False)

    ax = axes[1, 1]
    ax.plot(a["env_sizes"], a["env_predicted"], color=AXIS, lw=1.2)
    ax.plot(a["env_sizes"], a["env_visibility"], ls="none", marker="o", ms=6.5, mfc=BLUE, mec=SURFACE, mew=1.2)
    ax.set_yscale("log"), ax.set_xticks(a["env_sizes"][::2])
    ax.set_xlabel("environment spins watching the two pixels"), ax.set_ylabel("interference between the two records")
    ax.set_title("Records stop interfering as the environment grows")
    ax.annotate("grey line: 0.75 per pair of spins", xy=(0.97, 0.9), xycoords="axes fraction", ha="right", fontsize=8, color=INK2)
    tidy(ax)
    title(fig, "Step 2. \"Observing\" is entanglement: nothing switches from wave to particle", x=0.07, y=0.99)
    fig.savefig(FIG / "waves2_marker_and_environment.png")
    plt.close(fig)


def fig_step3(s, a):
    lab = s["lab"]
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.3), gridspec_kw={"wspace": 0.62})

    def rows(ax, items, floor, floor_text, xlabel, xlim, log=False, fmt="{:.2f}"):
        for i, (text, value, err, colour) in enumerate(items[::-1]):
            shown = max(value, xlim[0] * 1.6) if log else value
            ax.errorbar(shown, i, xerr=err, fmt="none", ecolor=INK, elinewidth=1.0, zorder=2)
            ax.plot(shown, i, ls="none", marker="o" if colour != INK else "D", ms=7.5, mfc=colour, mec=SURFACE, mew=1.3, zorder=3)
            ax.annotate(fmt.format(value) if value else "exactly 0", xy=(shown, i), xytext=(0, 8),
                        textcoords="offset points", ha="left" if not value else "center", fontsize=8, color=INK)
        ax.axvline(floor, color=INK, lw=0.9)
        ax.annotate(floor_text, xy=(floor, len(items) - 0.45), xytext=(4, 0), textcoords="offset points", fontsize=8,
                    color=INK, va="center")
        ax.set_yticks(range(len(items)), [t for t, *_ in items[::-1]])
        ax.set_ylim(-0.6, len(items) - 0.1), ax.set_xlim(*xlim), ax.set_xlabel(xlabel)
        if log:
            ax.set_xscale("log")
        tidy(ax, grid="x")

    ac = s["anticorrelation"]
    rows(axes[0], [("quantum wave", ac["one_quantum"], None, BLUE),
                   ("classical wave, steady", ac["classical_steady_wave"]["mean_energy_1"], None, ORANGE),
                   ("classical wave, flickering", ac["classical_flickering_wave"], None, ORANGE),
                   ("lab, 1986", lab["anticorrelation_1986"]["value"], lab["anticorrelation_1986"]["err"], INK),
                   ("lab, 2016", lab["anticorrelation_2016"]["value"], lab["anticorrelation_2016"]["err"], INK)],
         1.0, "classical floor", "both detectors firing together (1 = chance)", (6e-4, 4), log=True, fmt="{:.2g}")
    axes[0].set_title("One quantum at a beam splitter")

    ax = axes[1]
    ax.plot(a["delays"], a["coincidence_quantum"], color=BLUE, lw=1.8, label="quantum wave")
    ax.plot(a["delays"], a["coincidence_classical"], color=ORANGE, lw=1.8, label="classical wave")
    two = lab["two_quantum_coincidence_2016"]
    ax.errorbar(0, two["value"], yerr=two["err"], fmt="none", ecolor=INK, elinewidth=1.0, zorder=4)
    ax.plot(0, two["value"], ls="none", marker="D", ms=7.5, mfc=INK, mec=SURFACE, mew=1.3, zorder=5, label="lab, 2016")
    ax.axhline(0.5, color=INK, lw=0.9)
    ax.annotate("classical floor", xy=(a["delays"][0], 0.5), xytext=(2, 4), textcoords="offset points", fontsize=8, color=INK)
    ax.set_ylim(-0.06, 1.08), ax.set_xlabel("delay between the two quanta"), ax.set_ylabel("one in each output (1 = unrelated quanta)")
    ax.set_title("Two quanta meeting at a beam splitter")
    ax.legend(fontsize=8, loc="lower right")
    tidy(ax)

    bell = s["bell_chsh"]
    rows(axes[2], [("quantum wave", bell["quantum_wave"], None, BLUE),
                   ("classical wave, graded clicks", bell["classical_wave_intensity_clicks"], None, ORANGE),
                   ("classical wave, all-or-nothing", bell["classical_wave_threshold_detectors"], None, ORANGE),
                   ("lab, 1982", lab["chsh_1982"]["value"], lab["chsh_1982"]["err"], INK),
                   ("lab, 2015", lab["chsh_2015"]["value"], lab["chsh_2015"]["err"], INK)],
         2.0, "ceiling for any\nlocal wave", "Bell score", (1.2, 3.05))
    axes[2].set_title("Entangled pairs (Bell test)")
    title(fig, "Step 3. Where a classical wave fails and a quantum wave matches the lab", x=0.09, y=1.04)
    fig.savefig(FIG / "waves3_classical_vs_quantum.png")
    plt.close(fig)


def fig_step4(s, a):
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.6), gridspec_kw={"wspace": 0.3, "width_ratios": [1, 1, 1.25]})
    n = a["seen_all"].shape[0]
    extent = (-n / 2, n / 2, -n / 2, n / 2)
    for ax, key, text, vmax in ((axes[0], "seen_all", "The whole wave: leaves in every direction", 0.5),
                                (axes[1], "seen_after_inner", "The part in which the first atom has fired", 0.5)):
        img = (a[key].T / a[key].max()) ** 0.4          # compressed scale so the faint outer wave stays visible
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, origin="lower", extent=extent, interpolation="nearest")
        ax.plot(a["atoms"][1:, 0], a["atoms"][1:, 1], ls="none", marker="o", ms=3.5, mfc="none", mec=ORANGE, mew=0.9)
        ax.plot(a["atoms"][0, 0], a["atoms"][0, 1], ls="none", marker="o", ms=6, mfc=ORANGE, mec=SURFACE, mew=1.0)
        ax.set_xlim(-130, 130), ax.set_ylim(-130, 130), ax.set_xticks([]), ax.set_yticks([]), ax.set_title(text)
        for sp_ in ax.spines.values():
            sp_.set_visible(False)
    axes[0].annotate("first atom", xy=(a["atoms"][0, 0], a["atoms"][0, 1]), xytext=(4, -12), textcoords="offset points",
                     color="white", fontsize=8)
    axes[0].annotate("ring of 36 atoms", xy=(0, -85), xytext=(0, -14), textcoords="offset points", color="white",
                     fontsize=8, ha="center")

    ax = axes[2]
    ax.plot(a["angles_deg"], a["overall"], color=INK2, lw=1.4, label="chance an outer atom fires, overall")
    ax.plot(a["angles_deg"], a["given_inner"], color=BLUE, lw=1.6, marker="o", ms=5, mfc=BLUE, mec=SURFACE, mew=1.0,
            label="chance it fires, given the first atom fired")
    ax.set_yscale("log"), ax.set_xticks([-180, -90, 0, 90, 180])
    ax.set_xlabel("angle of the outer atom from the line of the first (degrees)")
    ax.set_ylabel("probability"), ax.set_title("The second firing lies on the same line")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.2), borderaxespad=0)
    tidy(ax)
    title(fig, "Step 4. A spherical wave leaves straight tracks", x=0.09, y=1.03)
    fig.savefig(FIG / "waves4_tracks.png")
    plt.close(fig)


def fig_step5(s, a):
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.4), gridspec_kw={"wspace": 0.2, "width_ratios": [1, 1.2]})
    ax = axes[0]
    ax.plot(a["runs"], a["by_weight"], color=BLUE, lw=1.8, marker="o", ms=6.5, mfc=BLUE, mec=SURFACE, mew=1.2,
            label="weighed by the wave's intensity")
    ax.plot(a["runs"], a["by_count"], color=ORANGE, lw=1.8, marker="s", ms=6.5, mfc=ORANGE, mec=SURFACE, mew=1.2,
            label="each record counted once")
    ax.set_xscale("log"), ax.set_ylim(-0.05, 1.08), ax.set_yticks([0, 0.5, 1.0], ["0%", "50%", "100%"])
    ax.set_xlabel("quanta sent through, all recorded inside one wave"), ax.set_ylabel("share of records that show the fringes")
    ax.set_title("Which records show the fringes?")
    ax.legend(fontsize=8, loc="center right")
    tidy(ax)

    ax = axes[1]
    bins = np.arange(a["intensity_bins"].size)
    ax.plot(bins, a["intensity_bins"] / a["intensity_bins"].max(), color=INK2, lw=1.2, label="intensity of the wave")
    for runs, colour in zip((100, 1000, 10000), RAMP):
        rec = a[f"typical_{runs}"].astype(float)
        ax.step(bins, rec / max(rec.max(), 1), where="mid", color=colour, lw=1.5, label=f"heaviest record, {runs:,} quanta")
    ax.set_xlim(12, 68), ax.set_ylim(-0.03, 1.08), ax.set_yticks([]), ax.set_xlabel("pixel group across the screen")
    ax.set_title("The record carrying the most weight is the fringe pattern")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.2), borderaxespad=0, ncol=2)
    tidy(ax, grid=None)
    ax.spines["left"].set_visible(False)
    title(fig, "Step 5. Many runs inside one wave, with nothing sampled", x=0.08, y=1.04)
    fig.savefig(FIG / "waves5_many_runs.png")
    plt.close(fig)


# ---------------------------------------------------------------------------------
def scorecard(s1, s2, s3, s4, s6):
    """Value and verdict for each model on each benchmark. None = not simulated."""
    slit, pair, bell = s6["double_slit"], s6["two_quanta"]["one_quantum_each_side"], s6["bell"]["chsh"]
    two = s3["two_quantum_interference"]["relative_coincidence_at_zero_delay"]
    off, on = slit["fringe_contrast"], slit["fringe_contrast_marker_on"]
    rows = [
        ("Fringes build up", "fringe contrast, at least 0.5", "fringes",
         {"quantum wave": off["quantum_wave"], "pilot wave": off["pilot_wave"], "particles only": off["particles_only"],
          "classical wave": off["quantum_wave"]}, lambda v: v >= PASS["fringes"], "seen"),
        ("Fringes go when the path is marked", "contrast with marker on, at most 0.1 (and fringes without it)", "which_path",
         {"quantum wave": on["quantum_wave"], "pilot wave": on["pilot_wave"], "particles only": None,
          "classical wave": s2["marker"]["contrast_marker_fully_on"]}, lambda v: v <= PASS["which_path"], "seen"),
        ("One quantum, never two detectors", "coincidences relative to chance, at most 0.5", "anticorrelation",
         {"quantum wave": s3["anticorrelation"]["one_quantum"], "pilot wave": 0.0, "particles only": 0.0,
          "classical wave": s3["anticorrelation"]["lowest_value_over_20000_random_classical_waves"]},
         lambda v: v <= PASS["anticorrelation"], "0.0028 to 0.18"),
        ("Two quanta leave together", "one-in-each-output relative to unrelated quanta, at most 0.25", "two_quantum",
         {"quantum wave": two["quantum_wave"], "pilot wave": pair["pilot_wave"] / 0.5, "particles only": 1.0,
          "classical wave": two["classical_wave"]}, lambda v: v <= PASS["two_quantum"], "0.0044"),
        ("Bell test", "score above 2.2 (local ceiling 2)", "chsh",
         {"quantum wave": bell["quantum_wave"], "pilot wave": bell["pilot_wave"], "particles only": bell["particles_only"],
          "classical wave": s3["bell_chsh"]["classical_wave_threshold_detectors"]}, lambda v: v >= PASS["chsh"], "2.42 to 2.70"),
        ("Straight tracks", "share of double firings on one line, at least 0.8", "tracks",
         {"quantum wave": s4["share_of_double_firings_within_one_atom_of_the_line"], "pilot wave": None,
          "particles only": 1.0, "classical wave": s4["share_on_the_line_if_firings_were_independent"]},
         lambda v: v >= PASS["tracks"], "seen"),
    ]
    table = []
    for name, criterion, key, values, ok, lab in rows:
        cells = {}
        for model, v in values.items():
            if key == "which_path" and model == "particles only":
                cells[model] = (on["particles_only"], False)          # no fringes to lose in the first place
            else:
                cells[model] = (v, None if v is None else bool(ok(v)))
        table.append((name, criterion, cells, lab))
    return table


def ablation_panels(ax_paths, ax_hist, a):
    ax = ax_paths
    t = np.linspace(0, 10, a["slit_paths"].shape[0])
    ax.plot(a["slit_paths"], t, color=AQUA, lw=0.6, alpha=0.9)
    ax.set_xlim(-32, 32), ax.set_ylim(0, 10), ax.set_xlabel("position"), ax.set_ylabel("time")
    ax.set_title("Pilot-wave model: particles steered by the wave")
    tidy(ax, grid=None)

    ax = ax_hist
    edges = np.linspace(-32, 32, 129)
    centres = (edges[1:] + edges[:-1]) / 2
    for key, colour, text in (("slit_end_free", YELLOW, "wave deleted: particles only"),
                              ("slit_end_pilot", AQUA, "pilot wave: where its particles land")):
        hist, _ = np.histogram(a[key], bins=edges, density=True)
        ax.step(centres, hist, where="mid", color=colour, lw=1.5, label=text)
    dens = a["slit_wave_open"] / (a["slit_grid"][1] - a["slit_grid"][0])
    ax.plot(a["slit_grid"], dens, color=BLUE, lw=1.6, label="particles deleted: intensity of the wave")
    ax.set_xlim(-32, 32), ax.set_yticks([]), ax.set_xlabel("position at the screen")
    ax.set_title("Delete the particles: nothing changes. Delete the wave: the fringes go")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.2), borderaxespad=0)
    tidy(ax, grid=None)
    ax.spines["left"].set_visible(False)


def fig_ablation(a):
    """The two ablation panels on their own (the scorecard is a table in the write-up)."""
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 4.3), gridspec_kw={"wspace": 0.16})
    ablation_panels(axes[0], axes[1], a)
    title(fig, "Step 6. Deleting the particles, then deleting the wave", x=0.07, y=1.04)
    fig.savefig(FIG / "waves6_ablation.png")
    plt.close(fig)


def fig_step6(s6, a, table):
    fig = plt.figure(figsize=(14.2, 9.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1], hspace=0.5, wspace=0.16)
    ablation_panels(fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), a)

    ax = fig.add_subplot(gs[1, :])
    models = ["quantum wave", "pilot wave", "particles only", "classical wave"]
    ax.set_xlim(-2.9, len(models) + 1.05), ax.set_ylim(len(table) + 1.05, -0.1)
    ax.axis("off")
    for j, model in enumerate(models):
        ax.text(j + 0.5, 0.42, model, ha="center", va="center", fontsize=9.5, fontweight="bold")
    ax.text(len(models) + 0.55, 0.42, "lab", ha="center", va="center", fontsize=9.5, fontweight="bold")
    for i, (name, criterion, cells, lab) in enumerate(table):
        y = i + 1
        ax.text(-2.85, y + 0.36, name, ha="left", va="center", fontsize=9.5, color=INK)
        ax.text(-2.85, y + 0.68, criterion, ha="left", va="center", fontsize=7.5, color=INK2)
        for j, model in enumerate(models):
            value, ok = cells[model]
            face = "#efefef" if ok is None else (GOOD if ok else CRITICAL)
            ax.add_patch(Rectangle((j + 0.04, y + 0.06), 0.92, 0.84, facecolor=face, edgecolor="none"))
            if ok is None:
                ax.text(j + 0.5, y + 0.48, "not simulated", ha="center", va="center", fontsize=8.5, color=INK2)
            else:
                shown = "0" if value == 0 else (f"{value:.2f}" if abs(value) >= 0.1 else f"{value:.3f}")
                ax.text(j + 0.5, y + 0.48, f"{'✓ pass' if ok else '✗ fail'}   {shown}", ha="center", va="center",
                        fontsize=9, color="white")
        ax.text(len(models) + 0.55, y + 0.48, lab, ha="center", va="center", fontsize=9, color=INK)
    ax.set_title("Scorecard: which models reproduce what is observed", pad=2)
    title(fig, "Step 6. Deleting the particles, then deleting the wave", x=0.07, y=0.95)
    fig.savefig(FIG / "waves6_ablation_and_scorecard.png")
    plt.close(fig)


def powers(value):
    """2.5e-12 -> '2.5 × 10⁻¹²' for labels."""
    mantissa, exponent = f"{value:.1e}".split("e")
    sup = str(int(exponent)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{float(mantissa):g} × 10{sup}"


def fig_step7(s, a):
    rec, scan, lab = s["records"], s["size_scan"], s["laboratory"]
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.4), gridspec_kw={"wspace": 0.26, "width_ratios": [1.05, 1.1, 1]})

    ax = axes[0]
    groups = np.arange(a["group_weights"].size)
    ax.bar(groups, a["group_counts"], width=0.72, color=MAGENTA, label=f"where {rec['runs']:,} collapsing runs ended")
    ax.plot(groups, a["group_weights"] * rec["runs"], color=BLUE, lw=1.6, label="intensity of the wave (expected count)")
    ax.set_xlim(12, 68), ax.set_xlabel("pixel group across the screen"), ax.set_ylabel("runs ending on this pixel group")
    ax.set_title("One pixel per run, fringes over many runs")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.2), borderaxespad=0)
    tidy(ax)

    ax = axes[1]
    wave, share = scan["quantum_wave_fringe_contrast"], scan["share_of_flight_that_counts"]
    fine = np.logspace(-3.25, 1.25, 240)
    ax.axhline(wave, color=BLUE, lw=1.8)
    ax.plot(fine, wave * np.exp(-fine * share), color=INK2, lw=1.0)
    ax.errorbar(a["scan_expected_hits"], a["scan_contrast"], yerr=a["scan_contrast_se"], fmt="none", ecolor=INK,
                elinewidth=1.0, zorder=2)
    ax.plot(a["scan_expected_hits"], a["scan_contrast"], ls="none", marker="o", ms=7.5, mfc=MAGENTA, mec=SURFACE, mew=1.3, zorder=3)
    sizes = [r["constituents"] for r in scan["rows"]]
    for hits, value, size in zip(a["scan_expected_hits"], a["scan_contrast"], sizes):
        if size in (1, 100, 10000):
            ax.annotate(f"{size:,}" + (" constituent" if size == 1 else ""), xy=(hits, value),
                        xytext=(-5 if size == 1 else 0, -15), textcoords="offset points",
                        ha="left" if size == 1 else "center", fontsize=8, color=INK)
    ax.annotate("heaviest object interfered so far:\n" + powers(lab["cluster_of_170000_Da"]["expected_hits_in_one_second"])
                + " hits, even in a 1 s flight,\nat the rate proposed for the rule",
                xy=(fine[0], 0.3), xytext=(26, 0), textcoords="offset points", fontsize=8, color=INK, va="center",
                arrowprops={"arrowstyle": "->", "color": INK, "lw": 0.9})
    ax.set_xscale("log"), ax.set_xlim(fine[0], fine[-1]), ax.set_ylim(-0.08, 1.0)
    ax.set_xlabel("collapse hits expected during the flight (constituents × rate × time)"), ax.set_ylabel("fringe contrast")
    ax.set_title("Larger objects lose their fringes")
    ax.legend(handles=[Line2D([], [], color=BLUE, lw=1.8, label="quantum wave, any number of constituents"),
                       Line2D([], [], ls="none", marker="o", ms=7.5, mfc=MAGENTA, mec=SURFACE, mew=1.3,
                              label="collapsing wave, simulated (bars: one standard error)"),
                       Line2D([], [], color=INK2, lw=1.0, label="collapsing wave, exact prediction")],
              fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.2), borderaxespad=0)
    tidy(ax)

    ax = axes[2]
    x = a["pattern_x"]
    dx = x[1] - x[0]
    ax.plot(x, a["pattern_quantum"] / dx, color=BLUE, lw=1.6, label="quantum wave, any size")
    ax.plot(x, a["pattern_1000"] / dx, color=MAGENTA, lw=1.7, label="collapsing wave, 1,000 constituents")
    ax.plot(x, a["pattern_10000"] / dx, color=MAGENTA, lw=1.7, ls=(0, (1.2, 1.4)), label="collapsing wave, 10,000 constituents")
    ax.set_xlim(-32, 32), ax.set_yticks([]), ax.set_xlabel("position at the screen")
    ax.set_title("What the screen shows")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.2), borderaxespad=0)
    tidy(ax, grid=None)
    ax.spines["left"].set_visible(False)
    title(fig, "Step 7. A wave that collapses: one record per run, and fringes that fade with size", x=0.07, y=1.04)
    fig.savefig(FIG / "waves7_collapsing_wave.png")
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    (s1, a1), (s2, a2), (s3, a3), (s4, a4), (s5, a5), (s6, a6) = (load(i) for i in range(1, 7))
    fig_step1(s1, a1)
    fig_step2(s2, a2)
    fig_step3(s3, a3)
    fig_step4(s4, a4)
    fig_step5(s5, a5)
    table = scorecard(s1, s2, s3, s4, s6)
    fig_step6(s6, a6, table)
    fig_ablation(a6)
    fig_step7(*load(7))

    models = ["quantum wave", "pilot wave", "particles only", "classical wave"]
    with open(OUT / "scorecard.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["benchmark", "pass mark"] + [f"{m} ({x})" for m in models for x in ("value", "verdict")] + ["lab"])
        for name, criterion, cells, lab in table:
            row = [name, criterion]
            for m in models:
                value, ok = cells[m]
                row += ["" if value is None else f"{value:.4g}", "not simulated" if ok is None else ("pass" if ok else "fail")]
            w.writerow(row + [lab])
    print(f"{'benchmark':<36}" + "".join(f"{m:>24}" for m in models) + f"{'lab':>16}")
    for name, _, cells, lab in table:
        line = f"{name:<36}"
        for m in models:
            value, ok = cells[m]
            line += f"{'not simulated' if ok is None else ('pass' if ok else 'FAIL') + f' {value:.3g}':>24}"
        print(line + f"{lab:>16}")
    for m in models:
        done = [cells[m][1] for _, _, cells, _ in table if cells[m][1] is not None]
        print(f"  {m}: {sum(done)} of {len(done)} simulated benchmarks passed")
    print(f"\nfigures -> {FIG}")


if __name__ == "__main__":
    main()
