#!/usr/bin/env python3
"""
Independent verification, numerical convergence, and multi-seed robustness suite for
"Wave Goodbye to Particles" (companion to waves_only.py).

Does NOT import waves_only.py. Re-implements the core physics and statistical calculations
from scratch using alternative numerical methods where applicable, tests spatial/temporal
discretization convergence, and quantifies Monte Carlo variability across independent seeds.

Usage:
    python independent_waves_check.py --archive /path/to/results_waves --out independent_waves.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy import fft as sfft
from scipy.sparse.linalg import expm_multiply
from scipy.stats import binom, chi2, chisquare, kstest


def check_step1_expm_multiply(archive: Path) -> dict:
    """Independent Step 1 lattice propagation via Al-Mohy & Higham expm_multiply (not Chebyshev)."""
    t0 = time.time()
    nx, nz, z0, zs = 640, 520, 40, 320
    kz, sx, sz, sep, depth_in = math.pi / 4, 2.0, 10.0, 64, 90
    t_end = (zs - z0 + depth_in) / (2.0 * math.sin(kz))

    # Build tight-binding Hamiltonian independently using COO format
    idx = np.arange(nx * nz, dtype=np.int64).reshape(nx, nz)
    z_a, z_b = idx[:, :-1].ravel(), idx[:, 1:].ravel()
    x_a, x_b = idx[:-1, :zs].ravel(), idx[1:, :zs].ravel()
    rows = np.concatenate([z_a, z_b, x_a, x_b])
    cols = np.concatenate([z_b, z_a, x_b, x_a])
    vals = np.full(rows.size, -1.0, dtype=np.float64)
    diag = np.zeros((nx, nz), dtype=np.float64)
    diag[:, zs:] = -2.0
    H = (sp.coo_matrix((vals, (rows, cols)), shape=(nx * nz, nx * nz)).tocsc()
         + sp.diags(diag.ravel(), format="csc"))

    centre = (nx - 1) / 2.0
    x, z = np.arange(nx)[:, None], np.arange(nz)[None, :]

    def packet(x0):
        psi = np.exp(-(x - x0) ** 2 / (4.0 * sx ** 2) - (z - z0) ** 2 / (4.0 * sz ** 2) + 1j * kz * z)
        return (psi / np.linalg.norm(psi)).ravel()

    psi_l0 = packet(centre - sep / 2.0)
    psi_r0 = packet(centre + sep / 2.0)
    scale = 1.0 / math.sqrt(2.0 * (1.0 + np.vdot(psi_l0, psi_r0).real))
    psi_both0 = scale * (psi_l0 + psi_r0)

    # Alternative propagator: expm_multiply (scaling-and-squaring Taylor series)
    psi_both = expm_multiply(-1j * t_end * H, psi_both0).reshape(nx, nz)
    p_both = (np.abs(psi_both[:, zs:]) ** 2).sum(axis=1)
    norm_drift = float(abs(np.linalg.norm(psi_both) - 1.0))

    with np.load(archive / "step1.npz") as a1:
        ref_p_both = a1["p_both"]
        q = float(a1["q"])
    max_diff = float(np.max(np.abs(p_both - ref_p_both)))
    tv_diff = float(0.5 * np.sum(np.abs(p_both / p_both.sum() - ref_p_both / ref_p_both.sum())))

    # Exact infinite-dimensional coherent-state 4-mode check (no Fock cutoff)
    weights = np.array([0.7, 1.0, 0.5])
    mu = weights ** 2 / (weights ** 2).sum()
    p0_exact = math.exp(-mu.sum())
    p1_exact = float(sum((1.0 - math.exp(-m)) * math.exp(-(mu.sum() - m)) for m in mu))
    p2_exact = 1.0 - p0_exact - p1_exact
    s1 = json.loads((archive / "step1.json").read_text())
    fock_trunc_err = abs(s1["fock_space_check"]["classical_wave_same_energy"]["two_or_more"] - p2_exact)

    vis = float(2.0 * abs((p_both * np.exp(-1j * q * np.arange(nx))).sum()) / p_both.sum())
    return {
        "elapsed_s": round(time.time() - t0, 2),
        "norm_drift_expm_multiply": norm_drift,
        "screen_occupancy": float(p_both.sum()),
        "fringe_contrast": vis,
        "max_abs_diff_vs_chebyshev_p_both": max_diff,
        "tv_diff_vs_chebyshev": tv_diff,
        "fock_4mode_exact_two_or_more": p2_exact,
        "fock_4mode_cutoff9_truncation_error": fock_trunc_err,
    }


def check_step2_analytic(archive: Path) -> dict:
    """Independent Step 2 partial-trace calculation (analytic Kraus channel, no 2^21 statevector)."""
    s2 = json.loads((archive / "step2.json").read_text())
    theta = math.pi / 3.0
    overlap_per_spin = math.cos(theta / 2.0)  # <0|Rx(theta)|0> = cos(theta/2)
    env_sizes = [2 * k for k in range(11)]
    coherence = [overlap_per_spin ** (2 * k) for k in range(11)]  # 0.75^k
    max_env_err = max(abs(a - b) for a, b in zip(coherence, s2["environment"]["interference_between_records"]))

    with np.load(archive / "step1.npz") as a1:
        p_l, p_r = a1["p_left"], a1["p_right"]
        cross_re = a1["cross_re"]
        scale = float(a1["scale"])
        q = float(a1["q"])
    x = np.arange(p_l.size)
    exp_q = np.exp(-1j * q * x)

    def vis(pat):
        return float(2.0 * abs((pat * exp_q).sum()) / pat.sum())

    base = scale ** 2 * (p_l + p_r)
    alphas = np.linspace(0.0, math.pi / 2.0, 19)
    v_vals = np.array([vis(base + 2.0 * scale ** 2 * math.cos(a) * cross_re) for a in alphas])
    v_rel = v_vals / v_vals[0]
    d_vals = np.sin(alphas)
    max_v2_d2_err = float(np.max(np.abs(v_rel ** 2 + d_vals ** 2 - 1.0)))
    return {
        "max_env_coherence_diff_vs_archive": float(max_env_err),
        "coherence_at_20_spins": coherence[-1],
        "contrast_off": float(v_vals[0]),
        "contrast_on": float(v_vals[-1]),
        "max_v2_plus_d2_minus_1": max_v2_d2_err,
        "eraser_plus_contrast": vis(0.5 * (base + 2.0 * scale ** 2 * cross_re)),
        "eraser_minus_contrast": vis(0.5 * (base - 2.0 * scale ** 2 * cross_re)),
    }


def _calibrate_and_hom(n: int, dx: float, dt: float) -> dict:
    """Independent 1D split-operator barrier calibration and zero-delay HOM dip."""
    k0, sigma, x0, width = 1.0, 7.0, 36.0, 0.2
    x = (np.arange(n) - n // 2) * dx
    k = 2.0 * math.pi * np.fft.fftfreq(n, dx)

    def packet(xc, kp):
        psi = np.exp(-(x - xc) ** 2 / (4.0 * sigma ** 2) + 1j * kp * x)
        return psi / math.sqrt((np.abs(psi) ** 2).sum())

    def propagate(psi, v_pot, steps):
        half_v = np.exp(-0.5j * v_pot * dt)
        kin = np.exp(-0.5j * k ** 2 * dt)
        for _ in range(steps):
            psi = half_v * np.fft.ifft(kin * np.fft.fft(half_v * psi))
        return psi

    cal_steps = int(round(2.0 * x0 / k0 / dt))
    start_u = packet(-x0, k0)
    gauss = np.exp(-x ** 2 / (2.0 * width ** 2))
    lo, hi = 0.0, 3.0
    for _ in range(42):
        mid = 0.5 * (lo + hi)
        psi = propagate(start_u, mid * gauss, cal_steps)
        tr = float((np.abs(psi[x > 0]) ** 2).sum())
        if tr > 0.5:
            lo = mid
        else:
            hi = mid
    v0 = 0.5 * (lo + hi)
    pot = v0 * gauss
    u = propagate(start_u, pot, cal_steps)
    start_w = packet(x0, -k0)
    w = propagate(start_w, pot, cal_steps)
    left, right = x < 0, x > 0
    ul, ur = float((np.abs(u[left]) ** 2).sum()), float((np.abs(u[right]) ** 2).sum())
    wl, wr = float((np.abs(w[left]) ** 2).sum()), float((np.abs(w[right]) ** 2).sum())
    cl = np.vdot(u[left], w[left])
    cr = np.vdot(u[right], w[right])
    norm = 1.0 + abs(np.vdot(start_u, start_w)) ** 2
    unrelated = ul * wr + wl * ur
    q_zero = float((unrelated + 2.0 * (cl * cr.conj()).real) / norm / unrelated)
    return {
        "n": n, "dx": dx, "dt": dt,
        "barrier_height": v0,
        "single_transmission": ur,
        "hom_quantum_zero_delay": q_zero,
        "hom_classical_zero_delay": 0.5 * (1.0 + q_zero),
    }


def check_step3_convergence(archive: Path) -> dict:
    """Independent Step 3 analytic checks + 2x finer grid / 4x finer dt HOM convergence."""
    t0 = time.time()
    # Exact analytic thermal state anticorrelation at nbar=1, eta=0.5 (no Fock truncation)
    a = 0.5 * 1.0 / 2.0
    alpha_thermal_exact = 2.0 * (1.0 + a) / (1.0 + 2.0 * a)  # 5/3
    s3 = json.loads((archive / "step3.json").read_text())
    thermal_trunc_err = abs(s3["anticorrelation"]["classical_flickering_wave"] - alpha_thermal_exact)

    # HOM convergence: original resolution vs finer grid/dt
    coarse = _calibrate_and_hom(n=1024, dx=0.4, dt=0.04)
    fine = _calibrate_and_hom(n=2048, dx=0.2, dt=0.01)

    # Exact Bell CHSH
    local_max = max(
        abs(a0 * b0 - a0 * b1 + a1 * b0 + a1 * b1)
        for a0, a1, b0, b1 in itertools.product((-1, 1), repeat=4)
    )
    return {
        "elapsed_s": round(time.time() - t0, 2),
        "thermal_exact": alpha_thermal_exact,
        "thermal_fock24_trunc_err": thermal_trunc_err,
        "hom_archived_quantum": s3["two_quantum_interference"]["relative_coincidence_at_zero_delay"]["quantum_wave"],
        "hom_coarse_dx0.4_dt0.04": coarse,
        "hom_fine_dx0.2_dt0.01": fine,
        "bell_quantum_exact": 2.0 * math.sqrt(2.0),
        "bell_local_max": local_max,
    }


def _run_mott(n: int, dt: float, workers: int = 8) -> dict:
    """Independent 2D split-operator Mott track simulation."""
    t0 = time.time()
    k0, r0, sr, atom_size, coupling, gap = 1.2, 14.0, 4.0, 4.0, 0.05, 0.05
    r_inner, r_outer, n_outer, t_end = 40.0, 85.0, 36, 78.0
    axis = np.arange(n) - n // 2
    xg, yg = np.meshgrid(axis, axis, indexing="ij")
    r = np.hypot(xg, yg)
    kx = 2.0 * math.pi * np.fft.fftfreq(n)
    kinetic = np.exp(-0.5j * (kx[:, None] ** 2 + kx[None, :] ** 2) * dt)

    comps = np.zeros((2 + 2 * n_outer, n, n), dtype=np.complex128)
    shell = np.exp(-(r - r0) ** 2 / (4.0 * sr ** 2) + 1j * k0 * r)
    comps[0] = shell / np.linalg.norm(shell)
    excited = np.array([0, 1] + [1] * n_outer + [2] * n_outer)
    phase = np.exp(-1j * gap * excited * dt)[:, None, None]

    def make_patch(cx, cy):
        half = int(4 * atom_size)
        ix, iy = int(round(cx)) + n // 2, int(round(cy)) + n // 2
        sl = (slice(ix - half, ix + half + 1), slice(iy - half, iy + half + 1))
        prof = np.exp(-((xg[sl] - cx) ** 2 + (yg[sl] - cy) ** 2) / (2.0 * atom_size ** 2))
        return sl, prof

    inner = make_patch(r_inner, 0.0)
    angles = 2.0 * math.pi * np.arange(n_outer) / n_outer
    outer = [make_patch(r_outer * math.cos(t), r_outer * math.sin(t)) for t in angles]

    # Precompute trig tables for speed
    def trig(patch, h):
        sl, prof = patch
        return sl, np.cos(coupling * prof * h), np.sin(coupling * prof * h)

    in_half = trig(inner, 0.5 * dt)
    out_half = [trig(o, 0.5 * dt) for o in outer]

    def rot(i, j, sl, c, s):
        a, b = comps[i][sl].copy(), comps[j][sl].copy()
        comps[i][sl] = c * a - 1j * s * b
        comps[j][sl] = c * b - 1j * s * a

    def interact_half():
        sl, c, s = in_half
        rot(0, 1, sl, c, s)
        for j in range(n_outer):
            rot(2 + j, 2 + n_outer + j, sl, c, s)
        for j, (sl, c, s) in enumerate(out_half):
            rot(0, 2 + j, sl, c, s)
            rot(1, 2 + n_outer + j, sl, c, s)

    steps = int(round(t_end / dt))
    for _ in range(steps):
        interact_half()
        comps = sfft.ifft2(kinetic * sfft.fft2(comps, axes=(1, 2), workers=workers), axes=(1, 2), workers=workers) * phase
        interact_half()

    dens_total = (np.abs(comps) ** 2).sum(axis=0)
    # Check probability density within 4 grid cells of periodic boundary
    border_mask = np.zeros((n, n), dtype=bool)
    border_mask[:4, :] = border_mask[-4:, :] = border_mask[:, :4] = border_mask[:, -4:] = True
    boundary_prob = float(dens_total[border_mask].sum())

    weight = (np.abs(comps) ** 2).sum(axis=(1, 2))
    p_inner = float(weight[1] + weight[2 + n_outer:].sum())
    p_outer = weight[2:2 + n_outer]
    p_both = weight[2 + n_outer:]
    given_inner = p_both / p_inner
    overall = p_outer + p_both
    return {
        "n": n, "dt": dt, "elapsed_s": round(time.time() - t0, 2),
        "norm": float(weight.sum()),
        "boundary_prob_4px": boundary_prob,
        "p_inner": p_inner,
        "p_outer_on_line_overall": float(overall[0]),
        "p_outer_on_line_given_inner": float(given_inner[0]),
        "enhancement_on_line": float(given_inner[0] / overall[0]),
        "aligned_fraction": float(p_both[[0, 1, -1]].sum() / p_both.sum()),
    }


def check_step4_convergence(archive: Path, workers: int = 8) -> dict:
    """Step 4 Mott numerical convergence: finer dt=0.05 and larger periodic box n=400."""
    s4 = json.loads((archive / "step4.json").read_text())
    fine_dt = _run_mott(n=320, dt=0.05, workers=workers)
    bigger_box = _run_mott(n=400, dt=0.1, workers=workers)
    return {
        "archived_n320_dt0.1": {
            "aligned_fraction": s4["share_of_double_firings_within_one_atom_of_the_line"],
            "enhancement_on_line": s4["enhancement_on_the_line"],
            "p_outer_on_line_given_inner": s4["p_outer_given_inner"]["on_the_line"],
        },
        "fine_dt_n320_dt0.05": fine_dt,
        "larger_box_n400_dt0.1": bigger_box,
    }


def check_step6_multiseed_and_convergence(n_seeds: int = 10, workers: int = 8) -> dict:
    """
    Independent Step 6 pilot-wave multi-seed check (10 seeds) AND finer-grid two-quanta
    barrier check to test whether the archived 11/2000 split pairs (0.011 normalized)
    reflects sampling variance or bilinear-interpolation / barrier discretization error.
    """
    t0 = time.time()
    # 1. Double slit (10 seeds x 4000 particles)
    sigma, sep, t_end, dt, n_pts = 0.5, 10.0, 10.0, 0.005, 4000
    half = sep / 2.0
    tau = t_end / (2.0 * sigma ** 2)
    q = sep * tau / (2.0 * sigma ** 2 * (1.0 + tau ** 2))
    grid = np.linspace(-80.0, 80.0, 8001)

    def pkt(x, t, x0):
        s = sigma * (1.0 + 1j * t / (2.0 * sigma ** 2))
        g = (1.0 + 1j * t / (2.0 * sigma ** 2)) ** -0.5 * np.exp(-(x - x0) ** 2 / (4.0 * sigma * s))
        return g, -(x - x0) / (2.0 * sigma * s) * g

    gl_g, _ = pkt(grid, t_end, -half)
    gr_g, _ = pkt(grid, t_end, half)
    w_open = np.abs(gl_g + gr_g) ** 2
    w_open /= w_open.sum()
    w_marked = np.abs(gl_g) ** 2 + np.abs(gr_g) ** 2
    w_marked /= w_marked.sum()
    cdf_open = np.cumsum(w_open)
    cdf_marked = np.cumsum(w_marked)

    def rk4(f, x, t, h):
        k1 = f(x, t)
        k2 = f(x + 0.5 * h * k1, t + 0.5 * h)
        k3 = f(x + 0.5 * h * k2, t + 0.5 * h)
        k4 = f(x + h * k3, t + h)
        return x + h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0

    def v_open(x, t):
        (gl, dl), (gr, dr) = pkt(x, t, -half), pkt(x, t, half)
        return ((dl + dr) / (gl + gr)).imag

    def v_marked(x, t):
        (gl, dl), (gr, dr) = pkt(x, t, -half), pkt(x, t, half)
        return ((gl.conj() * dl).imag + (gr.conj() * dr).imag) / (np.abs(gl) ** 2 + np.abs(gr) ** 2)

    steps_slit = int(round(t_end / dt))
    slit_open_c, slit_marked_c, slit_free_c, ks_open, ks_marked = [], [], [], [], []
    for seed in range(100, 100 + n_seeds):
        rng = np.random.default_rng(seed)
        x0 = rng.normal(0.0, sigma, n_pts) + np.where(rng.random(n_pts) < 0.5, -half, half)
        xo, xm = x0.copy(), x0.copy()
        for i in range(steps_slit):
            t_cur = i * dt
            xo = rk4(v_open, xo, t_cur, dt)
            xm = rk4(v_marked, xm, t_cur, dt)
        xf = x0 + rng.normal(0.0, 1.0 / (2.0 * sigma), n_pts) * t_end
        slit_open_c.append(float(2.0 * abs(np.exp(-1j * q * xo).mean())))
        slit_marked_c.append(float(2.0 * abs(np.exp(-1j * q * xm).mean())))
        slit_free_c.append(float(2.0 * abs(np.exp(-1j * q * xf).mean())))
        ks_open.append(float(kstest(xo, lambda z: np.interp(z, grid, cdf_open)).pvalue))
        ks_marked.append(float(kstest(xm, lambda z: np.interp(z, grid, cdf_marked)).pvalue))

    # 2. Pilot-wave Bell CHSH (10 seeds x 4000 pairs/setting)
    def run_bell_seed(seed):
        rng = np.random.default_rng(seed)
        sig_b, kick, tend_b, dt_b, nb = 1.0, 3.0, 4.0, 0.01, 4000
        settings = {"a": 0.0, "a2": math.pi / 2.0, "b": math.pi / 4.0, "b2": 3.0 * math.pi / 4.0}

        def evolve_sg(ta, tb, z1, z2):
            delta = ta - tb
            same = 0.5 * math.sin(delta / 2.0) ** 2
            opp = 0.5 * math.cos(delta / 2.0) ** 2
            wt = {(1, 1): same, (-1, -1): same, (1, -1): opp, (-1, 1): opp}

            def flow(z, t):
                tau_b = t / (2.0 * sig_b ** 2)
                var = sig_b ** 2 * (1.0 + tau_b ** 2)
                spr = tau_b / (1.0 + tau_b ** 2) / (2.0 * sig_b ** 2)
                rho = {s: np.exp(-(z - s * kick * t) ** 2 / (2.0 * var)) for s in (1, -1)}
                vel = {s: s * kick + (z - s * kick * t) * spr for s in (1, -1)}
                num, den = np.zeros_like(z), np.zeros(z.shape[1])
                for (s1, s2), w in wt.items():
                    jnt = w * rho[s1][0] * rho[s2][1]
                    num[0] += jnt * vel[s1][0]
                    num[1] += jnt * vel[s2][1]
                    den += jnt
                return num / (den + 1e-300)

            z = np.array([z1, z2])
            for i in range(int(round(tend_b / dt_b))):
                z = rk4(flow, z, i * dt_b, dt_b)
            return np.sign(z[0]), np.sign(z[1])

        corr = {}
        for sa in ("a", "a2"):
            for sb in ("b", "b2"):
                o1, o2 = evolve_sg(settings[sa], settings[sb], rng.normal(0.0, sig_b, nb), rng.normal(0.0, sig_b, nb))
                corr[f"{sa},{sb}"] = float(np.mean(o1 * o2))
        s_val = abs(corr["a,b"] - corr["a,b2"] + corr["a2,b"] + corr["a2,b2"])
        z1, z2 = rng.normal(0.0, sig_b, nb), rng.normal(0.0, sig_b, nb)
        flip = float(np.mean(evolve_sg(settings["a"], settings["b"], z1, z2)[0] != evolve_sg(settings["a"], settings["b2"], z1, z2)[0]))
        return s_val, flip

    bell_s, bell_flip = [], []
    for seed in range(200, 200 + n_seeds):
        sv, fl = run_bell_seed(seed)
        bell_s.append(sv)
        bell_flip.append(fl)

    # 3. Pilot-wave two quanta at barrier: 10 seeds at original grid (n=512, dx=0.4, dt=0.04)
    #    AND 3 seeds at 2x finer grid + 2x finer dt (n=1024, dx=0.2, dt=0.02)
    def run_two_quanta(n_grid, dx_b, dt_b, seeds, n_pairs=2000):
        k0, sig_p, x0_p, w_b = 1.0, 7.0, 36.0, 0.2
        x = (np.arange(n_grid) - n_grid // 2) * dx_b
        k = 2.0 * math.pi * np.fft.fftfreq(n_grid, dx_b)
        steps_b = int(round(2.0 * x0_p / k0 / dt_b))
        gauss = np.exp(-x ** 2 / (2.0 * w_b ** 2))

        def pkt1(xc, kp):
            psi = np.exp(-(x - xc) ** 2 / (4.0 * sig_p ** 2) + 1j * kp * x)
            return psi / math.sqrt((np.abs(psi) ** 2).sum())

        # Calibrate barrier height on this grid
        start1 = pkt1(-x0_p, k0)
        kin1 = np.exp(-0.5j * k ** 2 * dt_b)
        lo, hi = 0.0, 3.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            hv = np.exp(-0.5j * mid * gauss * dt_b)
            p = start1.copy()
            for _ in range(steps_b):
                p = hv * np.fft.ifft(kin1 * np.fft.fft(hv * p))
            if (np.abs(p[x > 0]) ** 2).sum() > 0.5:
                lo = mid
            else:
                hi = mid
        v0 = 0.5 * (lo + hi)
        bar = v0 * gauss

        gl, gr = pkt1(-x0_p, k0), pkt1(x0_p, -k0)
        psi = (np.outer(gl, gr) + np.outer(gr, gl)) / math.sqrt(2.0)
        half_v = np.exp(-0.5j * (bar[:, None] + bar[None, :]) * dt_b)
        kin2 = np.exp(-0.5j * (k[:, None] ** 2 + k[None, :] ** 2) * dt_b)

        def bilin(field, px, py):
            i0 = np.clip(np.floor(px).astype(int), 0, n_grid - 2)
            j0 = np.clip(np.floor(py).astype(int), 0, n_grid - 2)
            fx, fy = px - i0, py - j0
            return (field[i0, j0] * (1 - fx) * (1 - fy) + field[i0 + 1, j0] * fx * (1 - fy)
                    + field[i0, j0 + 1] * (1 - fx) * fy + field[i0 + 1, j0 + 1] * fx * fy)

        def vfields(w):
            sp2 = sfft.fft2(w, workers=workers)
            d1 = sfft.ifft2(1j * k[:, None] * sp2, workers=workers)
            d2 = sfft.ifft2(1j * k[None, :] * sp2, workers=workers)
            return w, d1, d2

        def vel(flds, p1, p2):
            w, d1, d2 = (bilin(f, (p1 - x[0]) / dx_b, (p2 - x[0]) / dx_b) for f in flds)
            dens = np.abs(w) ** 2 + 1e-300
            return (w.conj() * d1).imag / dens, (w.conj() * d2).imag / dens

        # Evolve ALL seeds together in one single wave evolution pass!
        p1_all, p2_all = [], []
        for s in seeds:
            rng = np.random.default_rng(s)
            swap = rng.random(n_pairs) < 0.5
            xl, xr = rng.normal(-x0_p, sig_p, n_pairs), rng.normal(x0_p, sig_p, n_pairs)
            p1_all.append(np.where(swap, xr, xl))
            p2_all.append(np.where(swap, xl, xr))
        p1 = np.concatenate(p1_all)
        p2 = np.concatenate(p2_all)

        flds = vfields(psi)
        for _ in range(steps_b):
            va1, va2 = vel(flds, p1, p2)
            psi = half_v * sfft.ifft2(kin2 * sfft.fft2(half_v * psi, workers=workers), workers=workers)
            flds = vfields(psi)
            vb1, vb2 = vel(flds, p1 + dt_b * va1, p2 + dt_b * va2)
            p1 = p1 + 0.5 * dt_b * (va1 + vb1)
            p2 = p2 + 0.5 * dt_b * (va2 + vb2)

        dens = np.abs(psi) ** 2
        left, right = x < 0, x > 0
        wave_split = float(dens[np.ix_(left, right)].sum() + dens[np.ix_(right, left)].sum())
        split_counts = []
        for idx_s in range(len(seeds)):
            sl = slice(idx_s * n_pairs, (idx_s + 1) * n_pairs)
            split_counts.append(int(np.count_nonzero((p1[sl] < 0) != (p2[sl] < 0))))
        total_pairs = len(seeds) * n_pairs
        total_splits = sum(split_counts)
        return {
            "n_grid": n_grid, "dx": dx_b, "dt": dt_b, "barrier_height": v0,
            "seeds": len(seeds), "pairs_per_seed": n_pairs, "total_pairs": total_pairs,
            "wave_split_prob": wave_split,
            "wave_normalized": wave_split / 0.5,
            "pilot_split_counts": split_counts,
            "pilot_mean_split_prob": total_splits / total_pairs,
            "pilot_normalized_mean": (total_splits / total_pairs) / 0.5,
            "pilot_normalized_per_seed": [c / n_pairs / 0.5 for c in split_counts],
            "expected_splits_per_2000_from_wave": wave_split * n_pairs,
        }

    two_q_orig = run_two_quanta(512, 0.4, 0.04, list(range(300, 300 + n_seeds)), n_pairs=2000)
    two_q_fine = run_two_quanta(1024, 0.2, 0.02, list(range(400, 400 + 3)), n_pairs=2000)

    return {
        "elapsed_s": round(time.time() - t0, 2),
        "double_slit_10seeds": {
            "open_contrast_mean_sd_range": [float(np.mean(slit_open_c)), float(np.std(slit_open_c, ddof=1)), float(min(slit_open_c)), float(max(slit_open_c))],
            "marked_contrast_mean_sd_range": [float(np.mean(slit_marked_c)), float(np.std(slit_marked_c, ddof=1)), float(min(slit_marked_c)), float(max(slit_marked_c))],
            "free_contrast_mean_sd_range": [float(np.mean(slit_free_c)), float(np.std(slit_free_c, ddof=1)), float(min(slit_free_c)), float(max(slit_free_c))],
            "ks_open_p_values": ks_open,
            "ks_marked_p_values": ks_marked,
            "all_10_seeds_pass_open_and_marked": all(o >= 0.5 and m <= 0.1 for o, m in zip(slit_open_c, slit_marked_c)),
        },
        "bell_10seeds": {
            "chsh_values": bell_s,
            "chsh_mean_sd_range": [float(np.mean(bell_s)), float(np.std(bell_s, ddof=1)), float(min(bell_s)), float(max(bell_s))],
            "flip_share_mean_sd": [float(np.mean(bell_flip)), float(np.std(bell_flip, ddof=1))],
            "all_10_seeds_pass_chsh": all(s > 2.2 for s in bell_s),
        },
        "two_quanta_orig_grid_10seeds": two_q_orig,
        "two_quanta_fine_grid_3seeds": two_q_fine,
    }


def check_step7_multiseed_and_convergence(archive: Path, workers: int = 8) -> dict:
    """
    Independent Step 7 GRW check:
    - 10 independent seeds for the 80-pointer collapse (20,000 runs each)
    - 5 independent seeds for the 7-size double-slit scan + unbiased cosine-projection contrast
    - 2x finer time step (steps=200 vs 100) convergence test at N in {100, 1000, 10000}
    """
    t0 = time.time()
    with np.load(archive / "step1.npz") as a1:
        groups = a1["p_both"].reshape(-1, 8).sum(axis=1)
    weights = groups / groups.sum()

    # 1. Pointer collapse across 10 seeds
    ptr_tvs, ptr_ps, ptr_meds, ptr_p90s = [], [], [], []
    runs, disp, settled = 20000, 2.0, 1.0 - 1e-9
    k_ptr = weights.size
    for seed in range(500, 510):
        rng = np.random.default_rng(seed)
        w = np.tile(weights, (runs, 1))
        hits = np.zeros(runs, dtype=np.int64)
        active = np.arange(runs)
        while active.size:
            wa = w[active]
            rows = np.arange(active.size)
            j = rng.integers(0, k_ptr, active.size)
            moved = rng.random(active.size) < wa[rows, j]
            centre = np.where(moved, disp, 0.0) + rng.normal(0.0, math.sqrt(0.5), active.size)
            kept = wa[rows, j] * np.exp(-(disp - centre) ** 2)
            wa *= np.exp(-centre ** 2)[:, None]
            wa[rows, j] = kept
            wa /= wa.sum(axis=1, keepdims=True)
            w[active] = wa
            hits[active] += 1
            active = active[wa.max(axis=1) < settled]
        counts = np.bincount(w.argmax(axis=1), minlength=k_ptr)
        tv = float(0.5 * np.abs(counts / runs - weights).sum())
        pv = float(chisquare(counts, runs * weights).pvalue)
        ptr_tvs.append(tv)
        ptr_ps.append(pv)
        ptr_meds.append(float(np.median(hits)))
        ptr_p90s.append(float(np.percentile(hits, 90)))

    # 2. GRW double-slit size scan: 5 seeds at steps=100 + 2x finer dt (steps=200)
    sigma, sep, t_end = 0.5, 10.0, 10.0
    half = sep / 2.0
    tau = t_end / (2.0 * sigma ** 2)
    q = sep * tau / (2.0 * sigma ** 2 * (1.0 + tau ** 2))
    rate, r_c, n_x, dx = 1e-4, 2.5, 1024, 0.2
    x = (np.arange(n_x) - n_x // 2) * dx
    k = 2.0 * math.pi * np.fft.fftfreq(n_x, dx)

    def pkt0(x0):
        return np.exp(-(x - x0) ** 2 / (4.0 * sigma ** 2))

    start = pkt0(-half) + pkt0(half)
    start = (start / math.sqrt((np.abs(start) ** 2).sum())).astype(np.complex128)
    grid_fine = np.linspace(-80.0, 80.0, 8001)
    s_f = sigma * (1.0 + 1j * t_end / (2.0 * sigma ** 2))
    wf = (np.abs(np.exp(-(grid_fine + half) ** 2 / (4.0 * sigma * s_f))
                 + np.exp(-(grid_fine - half) ** 2 / (4.0 * sigma * s_f))) ** 2)
    wf /= wf.sum()
    u_contrast = float(2.0 * abs((wf * np.exp(-1j * q * grid_fine)).sum()))
    time_w = t_end - math.sqrt(math.pi) * r_c / q * math.erf(q * t_end / (2.0 * r_c))

    def run_grw_scan(seed, sizes, steps, trajectories=20000, batch=4000):
        rng = np.random.default_rng(seed)
        dt = t_end / steps
        kin_h, kin_f = np.exp(-0.25j * k ** 2 * dt), np.exp(-0.5j * k ** 2 * dt)

        def free(wave, ph):
            return sfft.ifft(ph * sfft.fft(wave, axis=-1, workers=workers), axis=-1, workers=workers)

        def en(wave):
            sp1 = np.abs(sfft.fft(wave, axis=-1, workers=workers)) ** 2
            return (sp1 * 0.5 * k ** 2).sum(axis=-1) / sp1.sum(axis=-1)

        e0 = float(en(start[None])[0])
        out_rows = []
        for n_c in sizes:
            chi_list, gain_list = [], []
            for _ in range(trajectories // batch):
                psi = free(np.tile(start, (batch, 1)), kin_h)
                for st in range(steps):
                    cts = rng.poisson(n_c * rate * dt, batch)
                    while cts.any():
                        idx = np.nonzero(cts)[0]
                        dens = np.abs(psi[idx]) ** 2
                        cdf = np.cumsum(dens, axis=1)
                        cell = np.minimum((cdf < (rng.random(idx.size) * cdf[:, -1])[:, None]).sum(axis=1), n_x - 1)
                        centre = x[cell] + (rng.random(idx.size) - 0.5) * dx + rng.normal(0.0, r_c / math.sqrt(2.0), idx.size)
                        hit = psi[idx] * np.exp(-(x[None, :] - centre[:, None]) ** 2 / (2.0 * r_c ** 2))
                        psi[idx] = hit / np.sqrt((np.abs(hit) ** 2).sum(axis=1, keepdims=True))
                        cts[idx] -= 1
                    psi = free(psi, kin_f if st < steps - 1 else kin_h)
                dens = np.abs(psi) ** 2
                chi_list.append((dens * np.exp(-1j * q * x)).sum(axis=1))
                gain_list.append(en(psi) - e0)
            chi = np.concatenate(chi_list)
            gain = np.concatenate(gain_list)
            pred = u_contrast * math.exp(-n_c * rate * time_w)
            pred_e = n_c * rate * t_end / (4.0 * r_c ** 2)
            # Both magnitude contrast (as in waves_only.py) and unbiased phase-aligned cosine contrast
            c_mag = float(2.0 * abs(chi.mean()))
            c_cos = float(2.0 * chi.real.mean())
            c_cos_se = float(2.0 * chi.real.std(ddof=1) / math.sqrt(trajectories))
            out_rows.append({
                "constituents": n_c,
                "predicted_contrast": pred,
                "contrast_mag": c_mag,
                "contrast_cos_unbiased": c_cos,
                "contrast_cos_se": c_cos_se,
                "z_unbiased": (c_cos - pred) / max(c_cos_se, 1e-12),
                "energy_gain": float(gain.mean()),
                "energy_gain_se": float(gain.std(ddof=1) / math.sqrt(trajectories)),
                "predicted_energy_gain": pred_e,
            })
        chi2_val = sum(r["z_unbiased"] ** 2 for r in out_rows)
        return {"rows": out_rows, "chi2_unbiased_p": float(chi2.sf(chi2_val, len(out_rows)))}

    sizes_full = [1, 10, 100, 300, 1000, 3000, 10000]
    seed_scans = [run_grw_scan(s, sizes_full, steps=100) for s in range(600, 605)]
    fine_dt_scan = run_grw_scan(700, [100, 1000, 10000], steps=200)

    # Aggregate 5-seed summary per size
    per_size = {}
    for idx_sz, sz in enumerate(sizes_full):
        mags = [sc["rows"][idx_sz]["contrast_mag"] for sc in seed_scans]
        coss = [sc["rows"][idx_sz]["contrast_cos_unbiased"] for sc in seed_scans]
        engs = [sc["rows"][idx_sz]["energy_gain"] for sc in seed_scans]
        per_size[str(sz)] = {
            "predicted_contrast": seed_scans[0]["rows"][idx_sz]["predicted_contrast"],
            "contrast_mag_mean_sd": [float(np.mean(mags)), float(np.std(mags, ddof=1))],
            "contrast_cos_mean_sd": [float(np.mean(coss)), float(np.std(coss, ddof=1))],
            "energy_gain_mean_sd": [float(np.mean(engs)), float(np.std(engs, ddof=1))],
            "predicted_energy_gain": seed_scans[0]["rows"][idx_sz]["predicted_energy_gain"],
        }

    return {
        "elapsed_s": round(time.time() - t0, 2),
        "pointer_10seeds": {
            "tv_values": ptr_tvs,
            "tv_mean_sd_range": [float(np.mean(ptr_tvs)), float(np.std(ptr_tvs, ddof=1)), float(min(ptr_tvs)), float(max(ptr_tvs))],
            "chi2_p_values": ptr_ps,
            "median_hits_range": [float(min(ptr_meds)), float(max(ptr_meds))],
            "p90_hits_range": [float(min(ptr_p90s)), float(max(ptr_p90s))],
        },
        "size_scan_5seeds": {
            "chi2_unbiased_p_values": [sc["chi2_unbiased_p"] for sc in seed_scans],
            "per_size": per_size,
        },
        "size_scan_fine_dt_steps200": fine_dt_scan,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, required=True, help="Path to results_waves directory")
    ap.add_argument("--out", type=Path, required=True, help="Output JSON report path")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t_all = time.time()
    report = {}
    print("[1/5] Step 1 independent expm_multiply & exact Fock check...", flush=True)
    report["step1"] = check_step1_expm_multiply(args.archive)
    print("[2/5] Step 2 analytic partial trace check...", flush=True)
    report["step2"] = check_step2_analytic(args.archive)
    print("[3/5] Step 3 analytic thermal + HOM fine-grid convergence...", flush=True)
    report["step3"] = check_step3_convergence(args.archive)
    print("[4/5] Step 4 Mott dt=0.05 & n=400 convergence...", flush=True)
    report["step4"] = check_step4_convergence(args.archive, workers=args.workers)
    print("[5/5] Step 6 (10 seeds + fine barrier) & Step 7 (10/5 seeds + fine dt)...", flush=True)
    report["step6"] = check_step6_multiseed_and_convergence(n_seeds=10, workers=args.workers)
    report["step7"] = check_step7_multiseed_and_convergence(args.archive, workers=args.workers)
    report["total_elapsed_s"] = round(time.time() - t_all, 2)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"Done in {report['total_elapsed_s']}s -> {args.out}")


if __name__ == "__main__":
    main()
