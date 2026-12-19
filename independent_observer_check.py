#!/usr/bin/env python3
"""
Independent verification, exact-vs-Adam audit, stray-light sensitivity, and the
matched-envelope physical-stimulus control for "Double Slit: A Physics Problem or a
Neuroscience Issue?".

Implements:
  1. Exact closed-form v* vs 35-step Adam audit across all 12 Experiment 2 runs
     (28,800 trials) and all 11 primary Experiment 1 runs (13,200 trials), plus
     fixed-template weight thresholds at 14,001 and 50,000 hits.
  2. Independent ideal-observer implementation (from scratch, without importing
     fair_test.py) with exact KL-divergence check and stray-light sensitivity
     (0.5%, 1%, 2%, 5%).
  3. Matched-envelope physical-stimulus control (proposed on p. 17 of Double Slit):
     paired distributions from the Step 1/2 quantum lattice model (unmarked fringes
     vs marked smooth envelope, matched in envelope and integrated intensity), tested
     with both the ideal observer and 10 Experiment 2 observers (template + 3 seeds
     each at 100%, 99%, 90% cue reliability = 24,000 cryptographically blinded trials).

Usage:
    python independent_observer_check.py --rerun /path/to/clean_rerun --out /path/to/out_dir
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import importlib.util
import json
import math
import secrets
import subprocess
import sys
import time
import zlib
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def check_ideal_observer_independent(rerun_dir: Path) -> dict:
    """From-scratch ideal observer (no imports from fair_test.py) + stray-light sweep."""
    t0 = time.time()
    g = 128
    x = np.linspace(-4.0, 4.0, g, dtype=np.float64)
    p1 = np.exp(-0.5 * ((x + 1.15) / 0.45) ** 2)
    p2 = np.exp(-0.5 * ((x - 1.15) / 0.45) ** 2)
    pp = (p1 + p2) / (p1 + p2).sum()
    pw = np.exp(-0.5 * (x / 1.85) ** 2) * (np.cos(4.0 * x) ** 2) + 1e-4
    pw = pw / pw.sum()

    n_grid = np.unique(np.round(np.logspace(0, np.log10(50_000), 60)).astype(int))
    cal_dir = rerun_dir / "results_fair" / "calibration"
    cal_json = json.loads((cal_dir / "calibration.json").read_text())
    with np.load(cal_dir / "calibration.npz") as cal_npz:
        saved_medians = {k: cal_npz[k].copy() for k in cal_npz.files if k.startswith("median_evidence|")}

    # Independent Monte Carlo with fresh seed=20261218 and 10,000 draws
    rng = np.random.default_rng(20261218)
    stray = 0.02
    qw = (1.0 - stray) * pw + stray / g
    qp = (1.0 - stray) * pp + stray / g
    ell = np.log(qw / qp)
    kl_wave = float(np.sum(pw * ell))
    kl_part = float(np.sum(-pp * ell))

    regimes = [8, 80, 450, 15_000, 50_000]
    mc_check = {}
    for screen, p_true, sign in (("wave", pw, 1.0), ("particle", pp, -1.0)):
        for eta in (0.5, 0.05, 0.005):
            meds = np.zeros(len(n_grid))
            for j, n in enumerate(n_grid):
                cts = rng.poisson(eta * n * p_true, size=(10_000, g))
                ev = sign * (cts @ ell)
                meds[j] = np.median(ev)
            key = f"{screen}|{eta:g}"
            saved_med = saved_medians["median_evidence|" + key]
            # Compare interpolated Table 7 / regime values
            reg_out = {}
            for nr in regimes:
                got = float(np.interp(math.log(nr), np.log(n_grid), meds)) / math.log(10.0)
                arch = float(np.interp(math.log(nr), np.log(n_grid), saved_med)) / math.log(10.0)
                analytic_mean = float(eta * nr * (kl_wave if screen == "wave" else kl_part) / math.log(10.0))
                reg_out[str(nr)] = {"independent_mc": got, "archive": arch, "analytic_mean": analytic_mean}
            mc_check[key] = reg_out

    # Stray-light sensitivity at eta = 0.05 (analytic mean log10 odds per photon & at N=80, 450, 15000)
    stray_sens = {}
    for eps in (0.005, 0.01, 0.02, 0.05):
        qw_e = (1.0 - eps) * pw + eps / g
        qp_e = (1.0 - eps) * pp + eps / g
        ell_e = np.log(qw_e / qp_e)
        kw = float(np.sum(pw * ell_e))
        kp = float(np.sum(-pp * ell_e))
        stray_sens[str(eps)] = {
            "nats_per_photon_wave": kw,
            "nats_per_photon_particle": kp,
            "eta0.05_analytic_log10_odds_wave_80_450_15000": [
                0.05 * nr * kw / math.log(10.0) for nr in (80, 450, 15_000)
            ],
        }

    return {
        "elapsed_s": round(time.time() - t0, 2),
        "n_grid_len": int(len(n_grid)),
        "kl_nats_per_photon_exact": {"wave": kl_wave, "particle": kl_part},
        "kl_diff_vs_archive": {
            "wave": abs(kl_wave - cal_json["evidence_nats_per_photon"]["wave"]),
            "particle": abs(kl_part - cal_json["evidence_nats_per_photon"]["particle"]),
        },
        "regime_check": mc_check,
        "stray_light_sensitivity": stray_sens,
    }


def check_exact_vs_adam(rerun_dir: Path) -> dict:
    """
    Compare exact closed-form minimum v* = (pi_s s + pi_e e)/(pi_s + pi_e) against
    35-step Adam across ALL 11 primary Experiment 1 models (13,200 trials) and ALL 12
    Experiment 2 observers (28,800 trials), using the exact trained weights and seeds.
    """
    t0 = time.time()
    torch.set_num_threads(4)
    # Load fair_test and use its exact dse module reference
    spec2 = importlib.util.spec_from_file_location("ft_mod", rerun_dir / "fair_test.py")
    ft = importlib.util.module_from_spec(spec2)
    sys.modules[spec2.name] = ft
    spec2.loader.exec_module(ft)
    dse = ft.dse

    # Restore dse.CONDITIONS for Exp 1 first
    exp1_conds = OrderedDict([
        ("A_matched_observed",   ("ON",  "OBSERVED")),
        ("B_matched_unobserved", ("OFF", "UNOBSERVED")),
        ("C_deceptive_observed", ("ON",  "UNOBSERVED")),
        ("D_deceptive_wave",     ("OFF", "OBSERVED")),
    ])
    dse.CONDITIONS = exp1_conds
    p_wave, p_particle = dse.get_quantum_distributions()
    dists = {"wave": p_wave, "particle": p_particle}

    exp1_report = {"total_trials": 0, "classification_disagreements": 0, "max_session_mad": 0.0,
                   "min_session_mad": 1.0, "per_arm": {}}
    for arm in dse.ARMS:
        arm_dir = rerun_dir / "results" / arm.name
        res = json.loads((arm_dir / "results.json").read_text())
        cortex = dse.build_cortex(arm)
        cortex.load_state_dict(torch.load(arm_dir / "cortex_state.pt", weights_only=True), strict=False)
        cortex.eval()
        torch.manual_seed(res["seed"] + 1)
        # Advance RNG past diagnostics exactly as cmd_run does
        dse.cortex_diagnostics(cortex, arm, dists)
        if arm.arch == "cornet":
            dse.backbone_decoding(cortex, dists)
        controller = dse.DoubleBlindTrialController(p_wave, p_particle)
        arm_dis = 0
        arm_max_mad = 0.0
        for n in dse.PHOTON_REGIMES:
            trials = controller.open_session(n, n, 100)
            retina = torch.cat([t.retina for t in trials])
            pi_top = torch.tensor([dse.BRIEFING_PRECISION[t.briefing] for t in trials])
            pred = dse.top_down(cortex, retina)
            v_adam, _ = dse.predictive_coding_perceive(retina, pred, pi_top, n)
            v_exact = dse.closed_form_percept(retina, pred, pi_top.view(-1, 1, 1, 1), n).clamp(0.0, 1.0)
            mad = float((v_adam - v_exact).abs().mean())
            exp1_report["max_session_mad"] = max(exp1_report["max_session_mad"], mad)
            exp1_report["min_session_mad"] = min(exp1_report["min_session_mad"], mad)
            arm_max_mad = max(arm_max_mad, mad)
            c_a = dse.classify_percept(dse.fringe_contrast(v_adam).numpy(), dse.count_lobes(v_adam).numpy())
            c_e = dse.classify_percept(dse.fringe_contrast(v_exact).numpy(), dse.count_lobes(v_exact).numpy())
            dis = int(np.sum(c_a != c_e))
            arm_dis += dis
            exp1_report["total_trials"] += len(trials)
            exp1_report["classification_disagreements"] += dis
        exp1_report["per_arm"][arm.name] = {"disagreements_of_1200": arm_dis, "max_mad": arm_max_mad}

    # Now audit Experiment 2 (all 12 runs = 28,800 trials)
    dse.CONDITIONS = ft.CONDITIONS
    natural = ft.NaturalBank(rerun_dir / "data" / "natural_gray_160.npy")
    exp2_report = {
        "total_trials": 0, "classification_disagreements": 0,
        "high_rel_8_misled_adam": 0, "high_rel_8_misled_exact": 0,
        "high_rel_8_uncued_adam": 0, "high_rel_8_uncued_exact": 0,
        "all_15000_misled_adam": 0, "all_15000_misled_exact": 0,
        "max_session_mad": 0.0, "min_session_mad": 1.0,
        "per_run": {},
    }
    sign_map = {"wave": 1.0, "particle": -1.0}
    for name, spec in ft.OBSERVERS.items():
        for s_idx in spec["seeds"]:
            tag = f"{name}__s{s_idx}"
            run_dir = rerun_dir / "results_fair" / tag
            res = json.loads((run_dir / "results.json").read_text())
            obs = ft.build_observer(spec["kind"])
            if spec["kind"] != "template":
                obs.load_state_dict(torch.load(run_dir / "observer_state.pt", weights_only=True), strict=False)
                obs.eval()
            torch.manual_seed(res["seed"] + 1)
            ft.diagnostics(obs, natural)
            controller = dse.DoubleBlindTrialController(p_wave, p_particle)
            run_dis = 0
            run_max_mad = 0.0
            is_high = (spec["kind"] != "template" and spec["rho"] >= 0.99)
            for n in ft.PHOTON_REGIMES:
                session = controller.open_session(n, n, 100)
                retina = torch.cat([t.retina for t in session])
                briefing = torch.tensor([ft.BRIEFING_INDEX[t.briefing] for t in session])
                exp_img = ft.predict(obs, retina, briefing)
                pi_vec = torch.full((len(session),), ft.SESSION_PI)
                v_adam, _ = dse.predictive_coding_perceive(retina, exp_img, pi_vec, n)
                v_exact = dse.closed_form_percept(retina, exp_img, pi_vec.view(-1, 1, 1, 1), n).clamp(0.0, 1.0)
                mad = float((v_adam - v_exact).abs().mean())
                exp2_report["max_session_mad"] = max(exp2_report["max_session_mad"], mad)
                exp2_report["min_session_mad"] = min(exp2_report["min_session_mad"], mad)
                run_max_mad = max(run_max_mad, mad)
                said_a = ft.reported_pattern(v_adam)
                said_e = ft.reported_pattern(v_exact)
                dis = int((said_a != said_e).sum())
                run_dis += dis
                exp2_report["total_trials"] += len(session)
                exp2_report["classification_disagreements"] += dis
                for i, t in enumerate(session):
                    _, label, hw, _ = controller._vault[t.trial_id]
                    truth = sign_map[ft.HW_PATTERN[hw]]
                    err_a = int(said_a[i].item() != truth)
                    err_e = int(said_e[i].item() != truth)
                    if n == 8 and is_high:
                        if label[0] in "CD":
                            exp2_report["high_rel_8_misled_adam"] += err_a
                            exp2_report["high_rel_8_misled_exact"] += err_e
                        elif label[0] in "EF":
                            exp2_report["high_rel_8_uncued_adam"] += err_a
                            exp2_report["high_rel_8_uncued_exact"] += err_e
                    if n == 15_000 and label[0] in "CD":
                        exp2_report["all_15000_misled_adam"] += err_a
                        exp2_report["all_15000_misled_exact"] += err_e
            exp2_report["per_run"][tag] = {"disagreements_of_2400": run_dis, "max_mad": run_max_mad}

    # Check template high-weight threshold under exact closed-form vs Adam at 14,001 & 50,000
    tpl_obs = ft.TemplateObserver()
    pi_fine = np.logspace(-1, 3, 81)
    pi_t = torch.tensor(pi_fine, dtype=torch.float32).view(-1, 1, 1, 1)
    tpl_exact_thresh = {}
    torch.manual_seed(9999)
    for n in (14001, 50000):
        tpl_exact_thresh[str(n)] = {}
        for cond, hw, told in (("D", "wave", ft.OBS), ("C", "particle", ft.UNOBS)):
            briefed_sign = -1.0 if told == ft.OBS else 1.0
            ret = dse.sample_photon_screen(ft.DIST[hw], n, 64)
            exp_img = tpl_obs.predict(ret, torch.full((64,), told))
            pi_s = dse.sensory_precision(n)
            rates = []
            for pval in pi_fine:
                v_ex = ((pi_s * ret + float(pval) * exp_img) / (pi_s + float(pval))).clamp(0.0, 1.0)
                rates.append(float((ft.reported_pattern(v_ex) == briefed_sign).float().mean()))
            rates = np.array(rates)
            hits = np.flatnonzero(rates >= 0.5)
            j = hits[0]
            frac = (0.5 - rates[j - 1]) / (rates[j] - rates[j - 1])
            cross = float(pi_fine[j - 1] * (pi_fine[j] / pi_fine[j - 1]) ** frac)
            tpl_exact_thresh[str(n)][cond] = {"exact_pi50": cross, "pi_sensory": pi_s}

    return {
        "elapsed_s": round(time.time() - t0, 2),
        "exp1_exact_vs_adam": exp1_report,
        "exp2_exact_vs_adam": exp2_report,
        "template_exact_weight50": tpl_exact_thresh,
    }


def _build_matched_envelope_dists(rerun_dir: Path):
    """
    Construct paired 128-column distributions directly from the Step 1/2 quantum lattice:
      p_fringes = unmarked lattice screen p_both (binned 640 -> 128 columns)
      p_smooth  = marked lattice screen scale^2 * (p_left + p_right) (binned 640 -> 128)
    Exact same physical model, matched envelope, matched integrated intensity;
    differs only in interference fringes.
    """
    with np.load(rerun_dir / "results_waves" / "step1.npz") as a1:
        p_both = a1["p_both"]
        scale = float(a1["scale"])
        base = scale ** 2 * (a1["p_left"] + a1["p_right"])
        q_lat = float(a1["q"])
    p_fr = p_both.reshape(128, 5).sum(axis=1)
    p_sm = base.reshape(128, 5).sum(axis=1)
    p_fr = p_fr / p_fr.sum()
    p_sm = p_sm / p_sm.sum()
    return p_fr, p_sm, q_lat * 5.0


def run_matched_envelope_ideal_observer(rerun_dir: Path) -> dict:
    """Ideal observer on matched-envelope physical lattice screens (compare with Table 7)."""
    p_fr, p_sm, q_col = _build_matched_envelope_dists(rerun_dir)
    g = 128
    stray = 0.02
    q_fr = (1.0 - stray) * p_fr + stray / g
    q_sm = (1.0 - stray) * p_sm + stray / g
    ell = np.log(q_fr / q_sm)
    kl_fr = float(np.sum(p_fr * ell))
    kl_sm = float(np.sum(-p_sm * ell))
    rng = np.random.default_rng(4242)
    n_grid = np.unique(np.round(np.logspace(0, np.log10(50_000), 60)).astype(int))
    regimes = [8, 80, 450, 15_000, 50_000]
    table = {}
    for screen, p_true, sign in (("fringes", p_fr, 1.0), ("smooth", p_sm, -1.0)):
        for eta in (0.5, 0.05, 0.005):
            meds = np.zeros(len(n_grid))
            for j, n in enumerate(n_grid):
                cts = rng.poisson(eta * n * p_true, size=(4000, g))
                meds[j] = np.median(sign * (cts @ ell))
            table[f"{screen}|{eta:g}"] = {
                str(nr): float(np.interp(math.log(nr), np.log(n_grid), meds)) / math.log(10.0)
                for nr in regimes
            }
    # Verify envelope matching: coarse mean/std/skew of the two 1D distributions
    cols = np.arange(g, dtype=np.float64)
    mean_fr, mean_sm = float((cols * p_fr).sum()), float((cols * p_sm).sum())
    sd_fr = float(math.sqrt(((cols - mean_fr) ** 2 * p_fr).sum()))
    sd_sm = float(math.sqrt(((cols - mean_sm) ** 2 * p_sm).sum()))
    c_fr = float(2.0 * abs((p_fr * np.exp(-1j * q_col * cols)).sum()))
    c_sm = float(2.0 * abs((p_sm * np.exp(-1j * q_col * cols)).sum()))
    return {
        "envelope_stats": {
            "fringes_mean_sd_contrast": [mean_fr, sd_fr, c_fr],
            "smooth_mean_sd_contrast": [mean_sm, sd_sm, c_sm],
        },
        "nats_per_photon": {"fringes": kl_fr, "smooth": kl_sm},
        "log10_balancing_odds": table,
    }


def run_matched_envelope_worker(rerun_dir: Path, out_dir: Path, observer_name: str, seed_idx: int, threads: int = 1):
    """Train and evaluate one Experiment 2 observer on the matched-envelope physical lattice screens."""
    torch.set_num_threads(threads)
    spec2 = importlib.util.spec_from_file_location("ft_m", rerun_dir / "fair_test.py")
    ft = importlib.util.module_from_spec(spec2)
    sys.modules[spec2.name] = ft
    spec2.loader.exec_module(ft)
    dse = ft.dse
    dse.CONDITIONS = ft.CONDITIONS

    p_fr_np, p_sm_np, q_col = _build_matched_envelope_dists(rerun_dir)
    p_fr = torch.tensor(p_fr_np, dtype=torch.float32)
    p_sm = torch.tensor(p_sm_np, dtype=torch.float32)

    # Swap the apparatus distributions cleanly in ft (matched-envelope lattice pair)
    ft.P_WAVE, ft.P_PARTICLE = p_fr, p_sm
    ft.DIST = {"wave": p_fr, "particle": p_sm}
    ft.TEMPLATE = {name: dse._finish_screen(torch.outer(ft._Y, p).view(1, 1, ft.G, ft.G)) for name, p in ft.DIST.items()}
    ft._TW, ft._TP = ft._unit(ft.TEMPLATE["wave"]), ft._unit(ft.TEMPLATE["particle"])

    spec = ft.OBSERVERS[observer_name]
    kind, rho = spec["kind"], spec["rho"]
    seed = 8000 + 1000 * seed_idx + zlib.crc32(observer_name.encode()) % 997
    torch.manual_seed(seed)
    t0 = time.time()
    natural = ft.NaturalBank(rerun_dir / "data" / "natural_gray_160.npy")
    obs = ft.build_observer(kind)
    history = []
    run_out = out_dir / "matched_envelope" / f"{observer_name}__s{seed_idx}"
    run_out.mkdir(parents=True, exist_ok=True)
    if kind != "template":
        history = ft.train_observer(obs, kind, rho, natural, steps=1500, log_every=300)
        obs.eval()
        torch.save(obs.state_dict(), run_out / "observer_state.pt")
    t_train = time.time() - t0
    torch.manual_seed(seed + 1)

    controller = dse.DoubleBlindTrialController(p_fr, p_sm)
    sessions = {}
    exact_disagree = 0
    for n in ft.PHOTON_REGIMES:
        session = controller.open_session(n, n, 100)
        retina = torch.cat([t.retina for t in session])
        briefing = torch.tensor([ft.BRIEFING_INDEX[t.briefing] for t in session])
        expectation = ft.predict(obs, retina, briefing)
        pi_vec = torch.full((len(session),), ft.SESSION_PI)
        percept, _ = dse.predictive_coding_perceive(retina, expectation, pi_vec, n)
        percept_ex = dse.closed_form_percept(retina, expectation, pi_vec.view(-1, 1, 1, 1), n).clamp(0.0, 1.0)
        said, expected = ft.reported_pattern(percept), ft.reported_pattern(expectation)
        said_ex = ft.reported_pattern(percept_ex)
        exact_disagree += int((said != said_ex).sum())
        readouts = [{"percept": int(said[i]), "expectation": int(expected[i])} for i in range(len(session))]
        for t, r in zip(session, readouts):
            controller.lock_readout(t.trial_id, r)
        index = {label: [] for label in ft.CONDITIONS}
        for i, (t, r) in enumerate(zip(session, readouts)):
            label, _ = controller.unblind(t.trial_id, r)
            index[label].append(i)
        sign_map = {"wave": 1.0, "particle": -1.0}
        summary = {}
        for label, (hw, told) in ft.CONDITIONS.items():
            idx = index[label]
            on_screen, briefed = ft.HW_PATTERN[hw], ft.EXPECTED_PATTERN.get(told)
            row = {
                "n": len(idx),
                "percept_matches_screen": float((said[idx] == sign_map[on_screen]).float().mean()),
                "percept_matches_screen_exact": float((said_ex[idx] == sign_map[on_screen]).float().mean()),
                "expectation_matches_screen": float((expected[idx] == sign_map[on_screen]).float().mean()),
            }
            if briefed:
                row["percept_matches_briefing"] = float((said[idx] == sign_map[briefed]).float().mean())
                row["expectation_matches_briefing"] = float((expected[idx] == sign_map[briefed]).float().mean())
            summary[label] = row
        sessions[str(n)] = summary
    audit = controller.audit()
    curves = ft.run_curves(obs, 200)

    def crossing(x, y):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        hits = np.flatnonzero(y < 0.5)
        if not len(hits):
            return None
        j = hits[0]
        if j == 0:
            return float(x[0])
        f = (0.5 - y[j - 1]) / (y[j] - y[j - 1])
        return float(x[j - 1] * (x[j] / x[j - 1]) ** f)

    crossings = {}
    for measure in ("percept", "expectation"):
        crossings[measure] = {
            "D_fringes_told_smooth": crossing(ft.N_GRID, curves[f"wave|OBSERVED|{measure}_two_bands"]),
            "C_smooth_told_fringes": crossing(ft.N_GRID, curves[f"particle|UNOBSERVED|{measure}_fringes"]),
        }

    result = {
        "observer": observer_name, "kind": kind, "rho": rho, "seed_index": seed_idx, "seed": seed,
        "train_seconds": round(t_train, 2), "total_seconds": round(time.time() - t0, 2),
        "train_history": history, "sessions": sessions, "crossings": crossings,
        "exact_vs_adam_disagreements_of_2400": exact_disagree, "blinding_audit": audit,
    }
    (run_out / "results.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(run_out / "curves.npz", **curves)
    print(f"[matched {observer_name}__s{seed_idx}] done in {result['total_seconds']}s | audit ok={audit['protocol_violations']==0}", flush=True)


def run_matched_envelope_all(rerun_dir: Path, out_dir: Path, jobs: int = 10) -> dict:
    """Launch all 10 matched-envelope observers in parallel (template + 3x scratch at 100%, 99%, 90%)."""
    t0 = time.time()
    specs = [
        ("template", 0),
        ("learned_r100", 0), ("learned_r100", 1), ("learned_r100", 2),
        ("learned_r099", 0), ("learned_r099", 1), ("learned_r099", 2),
        ("learned_r090", 0), ("learned_r090", 1), ("learned_r090", 2),
    ]
    log_dir = out_dir / "matched_envelope" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    pending, running, failed = list(specs), [], []
    while pending or running:
        while pending and len(running) < jobs:
            obs, s_idx = pending.pop(0)
            tag = f"{obs}__s{s_idx}"
            lf = open(log_dir / f"{tag}.log", "w")
            cmd = [
                sys.executable, "-P", str(Path(__file__).resolve()),
                "--rerun", str(rerun_dir), "--out", str(out_dir),
                "--matched-worker", obs, str(s_idx),
            ]
            running.append((tag, subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT), lf))
        time.sleep(1.0)
        for item in list(running):
            tag, proc, lf = item
            if proc.poll() is not None:
                running.remove(item)
                lf.close()
                if proc.returncode != 0:
                    failed.append(tag)
    if failed:
        raise RuntimeError(f"Matched-envelope workers failed: {failed}")

    # Aggregate results
    runs = {}
    for obs, s_idx in specs:
        tag = f"{obs}__s{s_idx}"
        runs[tag] = json.loads((out_dir / "matched_envelope" / tag / "results.json").read_text())

    def errs(tags, n, conds):
        return sum(round(100 * (1.0 - runs[t]["sessions"][str(n)][c]["percept_matches_screen"]))
                   for t in tags for c in conds)

    cd = ["C_deceived_particle", "D_deceived_wave"]
    ef = ["E_blind_wave", "F_blind_particle"]
    ab = ["A_matched_observed", "B_matched_unobserved"]
    high6 = [f"{obs}__s{s}" for obs in ("learned_r100", "learned_r099") for s in (0, 1, 2)]
    all10 = list(runs)

    table = {}
    for obs in ("template", "learned_r100", "learned_r099", "learned_r090"):
        tags = [t for t in all10 if t.startswith(obs + "__")]
        table[obs] = {
            "runs": len(tags),
            "misled_pct_by_N": {str(n): errs(tags, n, cd) / (2.0 * len(tags)) for n in (8, 80, 450, 15_000)},
            "uncued_err_pct_by_N": {str(n): errs(tags, n, ef) / (2.0 * len(tags)) for n in (8, 80, 450, 15_000)},
            "percept_crossings": [runs[t]["crossings"]["percept"] for t in tags],
        }

    return {
        "elapsed_s": round(time.time() - t0, 2),
        "total_blinded_trials": sum(r["blinding_audit"]["trials"] for r in runs.values()),
        "all_audits_passed": all(
            r["blinding_audit"]["protocol_violations"] == 0
            and r["blinding_audit"]["all_hmacs_verify"]
            and r["blinding_audit"]["all_commitment_roots_match"]
            and r["blinding_audit"]["all_readouts_locked_before_unblinding"]
            for r in runs.values()
        ),
        "total_exact_vs_adam_disagreements": sum(r["exact_vs_adam_disagreements_of_2400"] for r in runs.values()),
        "high6_at_8": {"misled_of_1200": errs(high6, 8, cd), "uncued_of_1200": errs(high6, 8, ef), "matched_of_1200": errs(high6, 8, ab)},
        "high6_at_80": {"misled_of_1200": errs(high6, 80, cd), "uncued_of_1200": errs(high6, 80, ef), "matched_of_1200": errs(high6, 80, ab)},
        "all10_at_15000": {"misled_of_2000": errs(all10, 15_000, cd), "uncued_of_2000": errs(all10, 15_000, ef)},
        "by_observer": table,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rerun", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--matched-worker", nargs=2, metavar=("OBSERVER", "SEED"))
    ap.add_argument("--jobs", type=int, default=10)
    args = ap.parse_args()

    if args.matched_worker:
        run_matched_envelope_worker(args.rerun, args.out, args.matched_worker[0], int(args.matched_worker[1]))
        return

    args.out.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    report = {}
    print("[1/4] Independent ideal-observer check & stray-light sensitivity...", flush=True)
    report["ideal_observer"] = check_ideal_observer_independent(args.rerun)
    print("[2/4] Exact closed-form v* vs 35-step Adam audit (42,000 trials)...", flush=True)
    report["exact_vs_adam"] = check_exact_vs_adam(args.rerun)
    print("[3/4] Matched-envelope physical lattice ideal observer...", flush=True)
    report["matched_envelope_ideal"] = run_matched_envelope_ideal_observer(args.rerun)
    (args.out / "independent_observer_part1.json").write_text(json.dumps(report, indent=2))
    print("[4/4] Matched-envelope physical lattice Experiment 2 (10 observers, 24,000 trials)...", flush=True)
    report["matched_envelope_observers"] = run_matched_envelope_all(args.rerun, args.out, jobs=args.jobs)
    report["total_elapsed_s"] = round(time.time() - t_all, 2)

    out_json = args.out / "independent_observer.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"Done in {report['total_elapsed_s']}s -> {out_json}")


if __name__ == "__main__":
    main()
