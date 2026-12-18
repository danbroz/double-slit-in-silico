#!/usr/bin/env python3
"""
Waves-only benchmark suite: can a model that contains nothing but waves reproduce the
observations usually taken as evidence for particles?

Four models are compared on six benchmarks:
    quantum wave      a quantized field / wave function, detectors included, no particles
    pilot wave        the same wave plus particles it guides (de Broglie-Bohm)
    particles only    the pilot-wave model with the wave deleted
    classical wave    an ordinary wave plus a rule that detectors click with a probability
                      set by the local intensity
A fifth model, a wave that collapses spontaneously, is compared with the quantum wave in step 7.

Steps
    1  The detector is part of the wave: one quantum from two slits reaches an array of
       pixel channels by wave evolution alone (no click rule, no random numbers).
    2  Which-path marker and environment: fringes fade smoothly as the marker learns the
       path; records in different pixels stop interfering as their environment grows.
    3  Beam-splitter anticorrelation, two-quantum interference, Bell test: quantum wave
       against classical wave, scored against published lab values.
    4  Tracks: a spherical matter wave passing two-level atoms (Mott's problem).
    5  Many runs inside one wave: which records carry the wave's weight?
    6  Pilot-wave ablation: delete the particles, then delete the wave.
    7  A wave that collapses (Ghirardi-Rimini-Weber): one record per run, and the size at
       which interference fades.

    python waves_only.py run                 # all seven steps
    python waves_only.py run --steps 4       # one step
    python make_waves_figures.py             # figures + scorecard

Units: hbar = m = 1 throughout; lattice hopping J = 1.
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
from scipy.linalg import eigh_tridiagonal, expm
from scipy.sparse.linalg import expm_multiply
from scipy.special import gammaln, jv
from scipy.stats import chi2, chisquare, kstest

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_waves"
WORKERS = 8

# Published laboratory values used for scoring (sources in the write-up).
LAB = {
    "anticorrelation_1986": {"value": 0.18, "err": 0.06, "note": "alpha = 0.18 +- 0.06 against a classical floor of 1 (Grangier, Roger & Aspect 1986)"},
    "anticorrelation_2016": {"value": 0.0028, "err": 0.0012, "note": "g2(0), quantum-dot source (Somaschi et al. 2016)"},
    "two_quantum_coincidence_2016": {"value": 1 - 0.9956, "err": 0.0045, "note": "1 - indistinguishability 0.9956 (Somaschi et al. 2016)"},
    "chsh_1982": {"value": 2.697, "err": 0.015, "note": "Aspect, Grangier & Roger 1982"},
    "chsh_2015": {"value": 2.42, "err": 0.20, "note": "loophole-free, Hensen et al. 2015"},
}
# Pass marks, fixed before the runs. Classical bounds: anticorrelation >= 1, two-quantum
# coincidence >= 0.5 of the plateau, CHSH <= 2.
PASS = {"fringes": 0.5, "which_path": 0.1, "anticorrelation": 0.5, "two_quantum": 0.25, "chsh": 2.2, "tracks": 0.8}


def save(step, summary, arrays):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"step{step}.json").write_text(json.dumps(summary, indent=1))
    np.savez_compressed(OUT / f"step{step}.npz", **arrays)


def visibility(pattern, q):
    """Fringe contrast of a pattern at spatial frequency q: 2 |Fourier amplitude| / mean."""
    x = np.arange(pattern.size)
    return float(2 * abs((pattern * np.exp(-1j * q * x)).sum()) / pattern.sum())


# =================================================================================
# Step 1: the detector is part of the wave
# =================================================================================
STEP1 = dict(nx=640, nz=520, z0=40, z_screen=320, kz=math.pi / 4, sx=2.0, sz=10.0, slit_sep=64, depth_in=90)


def lattice_hamiltonian(nx, nz, z_screen):
    """
    Tight-binding lattice. In front of the screen the wave spreads in both directions.
    From z_screen on, the columns no longer talk to each other: each column is one pixel
    channel that carries off whatever enters it (on-site -2 keeps the energy matched).
    """
    ids = np.arange(nx * nz).reshape(nx, nz)
    za, zb = ids[:, :-1].ravel(), ids[:, 1:].ravel()
    xa, xb = ids[:-1, :z_screen].ravel(), ids[1:, :z_screen].ravel()
    rows, cols = np.concatenate([za, zb, xa, xb]), np.concatenate([zb, za, xb, xa])
    onsite = np.zeros((nx, nz))
    onsite[:, z_screen:] = -2.0
    return (sp.csr_matrix((-np.ones(rows.size), (rows, cols)), shape=(nx * nz, nx * nz)) + sp.diags(onsite.ravel())).tocsr()


def chebyshev_evolve(H, psi, t, half_width):
    """exp(-i H t) psi for Hermitian H with spectrum inside [-half_width, half_width]."""
    a = half_width * t
    terms = int(a + 12 * a ** (1 / 3) + 30)
    hs = H / half_width
    t0, t1 = psi, hs @ psi
    out = jv(0, a) * t0 + 2 * (-1j) * jv(1, a) * t1
    for n in range(2, terms):
        t0, t1 = t1, 2 * (hs @ t1) - t0
        out += 2 * (-1j) ** n * jv(n, a) * t1
    return out


def gaussian_packet(nx, nz, x0, z0, sx, sz, kz):
    x, z = np.arange(nx)[:, None], np.arange(nz)[None, :]
    psi = np.exp(-(x - x0) ** 2 / (4 * sx ** 2) - (z - z0) ** 2 / (4 * sz ** 2) + 1j * kz * z)
    return psi / np.linalg.norm(psi)


def fock_check():
    """
    Explicit Fock-space run of one source mode feeding three pixel modes through a
    number-conserving coupling. One quantum never excites two pixels; a classical wave of
    the same energy (a coherent state) often does.
    """
    cutoff, modes = 9, 4
    a = sp.diags(np.sqrt(np.arange(1, cutoff)), 1)
    ops = []
    for m in range(modes):
        mats = [sp.identity(cutoff)] * modes
        mats[m] = a
        op = mats[0]
        for mat in mats[1:]:
            op = sp.kron(op, mat)
        ops.append(op.tocsr())
    weights = np.array([0.7, 1.0, 0.5])
    H = sum(w * (ops[0].T @ ops[i + 1] + ops[i + 1].T @ ops[0]) for i, w in enumerate(weights))
    t = math.pi / (2 * np.linalg.norm(weights))          # complete transfer out of the source mode
    occ = np.array(np.unravel_index(np.arange(cutoff ** modes), (cutoff,) * modes))   # [modes, dim]
    fired = occ[1:] > 0
    two_or_more = fired.sum(0) >= 2

    def run(source_amplitudes):
        psi0 = np.zeros(cutoff ** modes, dtype=complex)
        for n, amp in enumerate(source_amplitudes):
            psi0[np.ravel_multi_index((n, 0, 0, 0), (cutoff,) * modes)] = amp
        psi = expm_multiply(-1j * H.tocsc() * t, psi0 / np.linalg.norm(psi0))
        prob = abs(psi) ** 2
        return {"none": float(prob[fired.sum(0) == 0].sum()), "exactly_one": float(prob[fired.sum(0) == 1].sum()),
                "two_or_more": float(prob[two_or_more].sum())}

    one = run([0.0, 1.0])
    alpha = 1.0
    coherent = run([math.exp(-alpha ** 2 / 2) * alpha ** n / math.sqrt(math.factorial(n)) for n in range(cutoff)])
    mu = alpha ** 2 * weights ** 2 / (weights ** 2).sum()                 # independent Poisson means
    p0 = math.exp(-mu.sum())
    p1 = sum((1 - math.exp(-m)) * math.exp(-(mu.sum() - m)) for m in mu)
    return {"one_quantum": one, "classical_wave_same_energy": coherent,
            "classical_wave_predicted_by_independent_clicks": {"none": p0, "exactly_one": p1, "two_or_more": 1 - p0 - p1}}


def step1():
    p = STEP1
    nx, nz, zs = p["nx"], p["nz"], p["z_screen"]
    H = lattice_hamiltonian(nx, nz, zs)
    t_end = (zs - p["z0"] + p["depth_in"]) / (2 * math.sin(p["kz"]))
    centre = (nx - 1) / 2
    start = {s: gaussian_packet(nx, nz, centre + sign * p["slit_sep"] / 2, p["z0"], p["sx"], p["sz"], p["kz"])
             for s, sign in (("L", -1), ("R", 1))}
    final = {s: chebyshev_evolve(H, psi.ravel(), t_end, 4.05).reshape(nx, nz) for s, psi in start.items()}
    norm_drift = max(abs(np.linalg.norm(v) - 1) for v in final.values())
    scale = 1 / math.sqrt(2 * (1 + np.vdot(start["L"], start["R"]).real))
    both = scale * (final["L"] + final["R"])

    pix = {s: v[:, zs:] for s, v in final.items()}
    p_left, p_right = (abs(pix["L"]) ** 2).sum(1), (abs(pix["R"]) ** 2).sum(1)
    cross = (pix["L"].conj() * pix["R"]).sum(1)
    p_both = (abs(both[:, zs:]) ** 2).sum(1)

    # Reference: the same wave with no screen at all. In free space the two directions
    # separate exactly, so the light crossing the screen plane is a product of two 1D waves.
    ex, vx = eigh_tridiagonal(np.zeros(nx), -np.ones(nx - 1))
    nzl = 1000
    ez, vz = eigh_tridiagonal(np.zeros(nzl), -np.ones(nzl - 1))
    x = np.arange(nx)
    phi0 = sum(np.exp(-(x - centre - sign * p["slit_sep"] / 2) ** 2 / (4 * p["sx"] ** 2)) for sign in (-1, 1))
    z = np.arange(nzl)
    chi0 = np.exp(-(z - p["z0"]) ** 2 / (4 * p["sz"] ** 2) + 1j * p["kz"] * z)
    cx, cz = vx.T @ (phi0 / np.linalg.norm(phi0)), vz.T @ (chi0 / np.linalg.norm(chi0))
    dt, reference = 0.25, np.zeros(nx)
    for t in np.arange(dt / 2, t_end, dt):
        phi = vx @ (np.exp(-1j * ex * t) * cx)
        chi = vz[zs - 1:zs + 1] @ (np.exp(-1j * ez * t) * cz)
        reference += 2 * (chi[0].conj() * chi[1]).imag * abs(phi) ** 2 * dt

    interference = p_both - scale ** 2 * (p_left + p_right)
    spectrum = abs(np.fft.rfft(interference))
    q = 2 * math.pi * (spectrum[3:].argmax() + 3) / nx
    pn, rn = p_both / p_both.sum(), reference / reference.sum()

    bins = p_both.reshape(-1, 8).sum(1)                      # 80 pixel groups
    mu = bins                                                # classical wave carrying one quantum of energy
    c0 = math.exp(-mu.sum())
    c1 = float(((1 - np.exp(-mu)) * np.exp(-(mu.sum() - mu))).sum())
    mid = chebyshev_evolve(H, (scale * (start["L"] + start["R"])).ravel(), 0.6 * t_end, 4.05).reshape(nx, nz)

    summary = {
        "parameters": p, "t_end": t_end, "norm_drift": norm_drift,
        "share_of_wave_inside_pixel_channels": float(p_both.sum()),
        "share_still_in_front_of_screen": float((abs(both[:, :zs]) ** 2).sum()),
        "fringe_period_sites": 2 * math.pi / q,
        "fringe_contrast_pixel_records": visibility(p_both, q),
        "fringe_contrast_free_wave": visibility(reference, q),
        "pixel_records_vs_free_wave": {"total_variation_distance": float(0.5 * abs(pn - rn).sum()),
                                       "correlation": float(np.corrcoef(pn, rn)[0, 1])},
        "pixels_fired": {
            "one_quantum": {"none": float(1 - bins.sum()), "exactly_one": float(bins.sum()), "two_or_more": 0.0},
            "classical_wave_same_energy": {"none": c0, "exactly_one": c1, "two_or_more": 1 - c0 - c1}},
        "fock_space_check": fock_check(),
    }
    arrays = {"p_both": p_both, "p_left": p_left, "p_right": p_right, "cross_re": cross.real, "cross_im": cross.imag,
              "reference": reference, "scale": scale, "q": q,
              "snapshot_mid": (abs(mid) ** 2).reshape(nx // 2, 2, nz // 2, 2).sum((1, 3)).astype(np.float32),
              "snapshot_end": (abs(both) ** 2).reshape(nx // 2, 2, nz // 2, 2).sum((1, 3)).astype(np.float32)}
    return summary, arrays


# =================================================================================
# Step 2: which-path marker, eraser, and the environment
# =================================================================================
def controlled_rotation(state, control, value, target, theta):
    """Rotate qubit `target` about x by theta, only where qubit `control` equals `value`."""
    index = [slice(None)] * state.ndim
    index[control] = value
    sub = state[tuple(index)]
    axis = target - (1 if target > control else 0)
    a, b = np.take(sub, 0, axis=axis).copy(), np.take(sub, 1, axis=axis).copy()
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    idx0, idx1 = [slice(None)] * sub.ndim, [slice(None)] * sub.ndim
    idx0[axis], idx1[axis] = 0, 1
    sub[tuple(idx0)] = c * a - 1j * s * b
    sub[tuple(idx1)] = c * b - 1j * s * a


def step2():
    s1 = np.load(OUT / "step1.npz")
    p_left, p_right, scale, q = s1["p_left"], s1["p_right"], float(s1["scale"]), float(s1["q"])
    cross = s1["cross_re"] + 1j * s1["cross_im"]
    base = scale ** 2 * (p_left + p_right)

    # (a) A marker at the slits whose two states overlap by cos(alpha).
    alphas = np.linspace(0, math.pi / 2, 19)
    patterns = np.array([base + 2 * scale ** 2 * math.cos(a) * cross.real for a in alphas])
    contrast = np.array([visibility(pat, q) for pat in patterns])
    v = contrast / contrast[0]
    d = np.sin(alphas)
    # Quantum eraser: with the marker fully informative, sort the records by a marker
    # measurement that cannot tell the paths apart.
    eraser_plus, eraser_minus = 0.5 * (base + 2 * scale ** 2 * cross.real), 0.5 * (base - 2 * scale ** 2 * cross.real)

    # (b) Two pixel channels holding the quantum in superposition, each watched by K spins.
    theta, phases = math.pi / 3, np.linspace(0, 2 * math.pi, 64, endpoint=False)
    sizes, measured, predicted, weight_a = [], [], [], []
    for k in range(0, 11):
        state = np.zeros((2,) * (1 + 2 * k), dtype=complex)
        state[(0,) * (1 + 2 * k)] = 1 / math.sqrt(2)
        state[(1,) + (0,) * (2 * k)] = 1 / math.sqrt(2)
        for j in range(k):
            controlled_rotation(state, 0, 0, 1 + j, theta)          # channel A marks its own spins
            controlled_rotation(state, 0, 1, 1 + k + j, theta)      # channel B marks its own spins
        port = np.array([(abs(state[0] + np.exp(1j * ph) * state[1]) ** 2).sum() / 2 for ph in phases])
        sizes.append(2 * k)
        measured.append(float((port.max() - port.min()) / (port.max() + port.min())))
        predicted.append(math.cos(theta / 2) ** (2 * k))
        weight_a.append(float((abs(state[0]) ** 2).sum()))

    summary = {
        "marker": {"alpha": alphas.tolist(), "relative_fringe_contrast": v.tolist(), "path_knowledge": d.tolist(),
                   "max_deviation_from_V2_plus_D2_equals_1": float(abs(v ** 2 + d ** 2 - 1).max()),
                   "contrast_marker_off": float(contrast[0]), "contrast_marker_fully_on": float(contrast[-1]),
                   "eraser_contrast_plus": visibility(eraser_plus, q), "eraser_contrast_minus": visibility(eraser_minus, q)},
        "environment": {"spins_per_rotation_angle": theta, "environment_spins": sizes,
                        "interference_between_records": measured, "predicted": predicted,
                        "weight_of_record_A": weight_a},
    }
    arrays = {"alphas": alphas, "patterns": patterns, "eraser_plus": eraser_plus, "eraser_minus": eraser_minus,
              "env_sizes": np.array(sizes), "env_visibility": np.array(measured), "env_predicted": np.array(predicted)}
    return summary, arrays


# =================================================================================
# Shared 1D / 2D wave-packet machinery (steps 3 and 6)
# =================================================================================
# A barrier one grid point wide splits evenly across the whole packet (a wider one is energy-selective).
BARRIER = dict(n=512, dx=0.4, k0=1.0, sigma=7.0, x0=36.0, width=0.2, dt=0.04)


def grid_1d(n, dx):
    x = (np.arange(n) - n // 2) * dx
    return x, 2 * math.pi * np.fft.fftfreq(n, dx)


def packet_1d(x, x0, k0, sigma):
    psi = np.exp(-(x - x0) ** 2 / (4 * sigma ** 2) + 1j * k0 * x)
    return psi / math.sqrt((abs(psi) ** 2).sum())


def evolve_1d(psi, potential, k, dt, steps):
    half, kin = np.exp(-0.5j * potential * dt), np.exp(-0.5j * k ** 2 * dt)
    for _ in range(steps):
        psi = half * np.fft.ifft(kin * np.fft.fft(half * psi))
    return psi


def calibrate_barrier():
    """Height of a thin barrier that splits the packet 50/50 (the beam splitter)."""
    b = BARRIER
    x, k = grid_1d(b["n"], b["dx"])
    steps = int(round(2 * b["x0"] / b["k0"] / b["dt"]))
    start = packet_1d(x, -b["x0"], b["k0"], b["sigma"])

    def transmitted(v0):
        psi = evolve_1d(start, v0 * np.exp(-x ** 2 / (2 * b["width"] ** 2)), k, b["dt"], steps)
        return (abs(psi[x > 0]) ** 2).sum()

    lo, hi = 0.0, 3.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if transmitted(mid) > 0.5 else (lo, mid)
    v0 = (lo + hi) / 2
    return v0, float(transmitted(v0)), steps


# =================================================================================
# Step 3: quantum wave against classical wave, scored against the lab
# =================================================================================
def step3():
    # ---- (i) one quantum at a beam splitter, a detector at each output ---------------
    cutoff, eta = 24, 0.5
    a = np.diag(np.sqrt(np.arange(1, cutoff)), 1)
    a1, a2 = np.kron(a, np.eye(cutoff)), np.kron(np.eye(cutoff), a)
    splitter = expm((math.pi / 4) * (a1.T @ a2 - a1 @ a2.T))
    n1, n2 = np.divmod(np.arange(cutoff ** 2), cutoff)
    click1, click2 = 1 - (1 - eta) ** n1, 1 - (1 - eta) ** n2

    def ratio(probabilities):
        return float((probabilities * click1 * click2).sum() / ((probabilities * click1).sum() * (probabilities * click2).sum()))

    def through(amplitudes):                                  # source amplitudes in mode 1, vacuum in mode 2
        psi = np.zeros(cutoff ** 2, dtype=complex)
        psi[np.arange(len(amplitudes)) * cutoff] = amplitudes
        return abs(splitter @ (psi / np.linalg.norm(psi))) ** 2

    def coherent(nbar):
        n = np.arange(cutoff)
        return np.exp(-nbar / 2 + n * math.log(math.sqrt(nbar)) - 0.5 * gammaln(n + 1))

    thermal = sum((1.0 ** n / 2.0 ** (n + 1)) * through(np.eye(cutoff)[n]) for n in range(cutoff - 6))
    anticorrelation = {"one_quantum": ratio(through(np.eye(cutoff)[1])),
                       "classical_steady_wave": {f"mean_energy_{nb:g}": ratio(through(coherent(nb))) for nb in (0.01, 0.1, 1.0)},
                       "classical_flickering_wave": ratio(thermal / thermal.sum())}
    rng = np.random.default_rng(1)                            # any classical intensity distribution at all
    lowest = math.inf
    for _ in range(20000):
        m = rng.integers(1, 7)
        intensity, weight = rng.exponential(rng.uniform(0.01, 5), m), rng.dirichlet(np.ones(m))
        click = 1 - np.exp(-eta * intensity / 2)
        lowest = min(lowest, float((weight * click ** 2).sum() / (weight * click).sum() ** 2))
    anticorrelation["lowest_value_over_20000_random_classical_waves"] = lowest

    # ---- (ii) two quanta meeting at a 50/50 barrier ----------------------------------
    b = BARRIER
    v0, split, steps = calibrate_barrier()
    x, k = grid_1d(2048, b["dx"])                 # a longer line than the calibration grid, same spacing
    barrier = v0 * np.exp(-x ** 2 / (2 * b["width"] ** 2))
    half_delays = np.linspace(0, 56, 29)          # the curve is symmetric in the delay
    total = steps + int(round(half_delays[-1] / b["k0"] / b["dt"]))
    start_u = packet_1d(x, -b["x0"], b["k0"], b["sigma"])
    u = evolve_1d(start_u, barrier, k, b["dt"], total)
    left, right = x < 0, x > 0
    relative, plateaus = [], []
    for delay in half_delays:
        start_w = packet_1d(x, b["x0"] + delay, -b["k0"], b["sigma"])
        w = evolve_1d(start_w, barrier, k, b["dt"], total)
        ul, ur, wl, wr = [(abs(f[m]) ** 2).sum() for f in (u, w) for m in (left, right)]
        cl, cr = np.vdot(u[left], w[left]), np.vdot(u[right], w[right])
        norm = 1 + abs(np.vdot(start_u, start_w)) ** 2
        unrelated = ul * wr + wl * ur             # what two unrelated quanta would give
        relative.append((unrelated + 2 * (cl * cr.conj()).real) / norm / unrelated)
        plateaus.append(unrelated)
    delays = np.concatenate([-half_delays[:0:-1], half_delays])
    quantum = np.concatenate([relative[:0:-1], relative])
    plateau = float(np.mean(plateaus))
    classical = 0.5 * (1 + quantum)              # two classical pulses of random relative phase
    centre = len(delays) // 2
    two_quantum = {"barrier_height": v0, "barrier_transmission": split, "plateau_coincidence": plateau,
                   "relative_coincidence_at_zero_delay": {"quantum_wave": float(quantum[centre]),
                                                          "classical_wave": float(classical[centre]),
                                                          "independent_particles": 1.0}}

    # ---- (iii) Bell test (CHSH) -------------------------------------------------------
    def chsh(correlation, a0, a1_, b0, b1):
        return abs(correlation(a0, b0) - correlation(a0, b1) + correlation(a1_, b0) + correlation(a1_, b1))

    pair = np.array([1, 0, 0, 1]) / math.sqrt(2)             # polarisation-entangled field state

    def quantum_correlation(ta, tb):
        def analyser(t):
            c, s = math.cos(t), math.sin(t)
            return np.array([[c * c - s * s, 2 * c * s], [2 * c * s, s * s - c * c]])
        return float(pair @ np.kron(analyser(ta), analyser(tb)) @ pair)

    lam = np.linspace(0, math.pi, 20000, endpoint=False)

    def wave_correlation(ta, tb):                             # shared polarisation, Malus's law, intensity-proportional clicks
        return float(np.mean(np.cos(2 * (ta - lam)) * np.cos(2 * (tb - lam))))

    def threshold_correlation(ta, tb):                        # same wave, all-or-nothing detectors
        return float(np.mean(np.sign(np.cos(2 * (ta - lam))) * np.sign(np.cos(2 * (tb - lam)))))

    angles = (0.0, math.pi / 4, math.pi / 8, 3 * math.pi / 8)
    local_best = max(abs(a_ * b_ - a_ * b2 + a2 * b_ + a2 * b2) for a_, a2, b_, b2 in itertools.product((-1, 1), repeat=4))
    bell = {"quantum_wave": chsh(quantum_correlation, *angles),
            "classical_wave_intensity_clicks": chsh(wave_correlation, *angles),
            "classical_wave_threshold_detectors": chsh(threshold_correlation, *angles),
            "best_of_all_16_local_deterministic_rules": float(local_best)}

    summary = {"anticorrelation": anticorrelation, "two_quantum_interference": two_quantum, "bell_chsh": bell, "lab": LAB}
    arrays = {"delays": delays, "coincidence_quantum": quantum, "coincidence_classical": classical}
    return summary, arrays


# =================================================================================
# Step 4: tracks (Mott's problem)
# =================================================================================
MOTT = dict(n=320, k0=1.2, r0=14.0, sr=4.0, atom_size=4.0, coupling=0.05, gap=0.05, r_inner=40.0, r_outer=85.0,
            n_outer=36, dt=0.1, t_end=78.0)


def step4():
    p = MOTT
    n, n_out = p["n"], p["n_outer"]
    axis = np.arange(n) - n // 2
    xg, yg = np.meshgrid(axis, axis, indexing="ij")
    r = np.hypot(xg, yg)
    kx = 2 * math.pi * np.fft.fftfreq(n)
    kinetic = np.exp(-0.5j * (kx[:, None] ** 2 + kx[None, :] ** 2) * p["dt"])

    # Components of the one wave: 0 = no atom excited, 1 = inner atom excited,
    # 2..2+N-1 = outer atom j excited, 2+N.. = inner and outer atom j both excited.
    comps = np.zeros((2 + 2 * n_out, n, n), dtype=complex)
    shell = np.exp(-(r - p["r0"]) ** 2 / (4 * p["sr"] ** 2) + 1j * p["k0"] * r)
    comps[0] = shell / np.linalg.norm(shell)
    excited = np.array([0, 1] + [1] * n_out + [2] * n_out)
    phase = np.exp(-1j * p["gap"] * excited * p["dt"])[:, None, None]

    def patch(cx, cy):
        half = int(4 * p["atom_size"])
        ix, iy = int(round(cx)) + n // 2, int(round(cy)) + n // 2
        sl = (slice(ix - half, ix + half + 1), slice(iy - half, iy + half + 1))
        return sl, np.exp(-((xg[sl] - cx) ** 2 + (yg[sl] - cy) ** 2) / (2 * p["atom_size"] ** 2))

    inner = patch(p["r_inner"], 0.0)
    angles = 2 * math.pi * np.arange(n_out) / n_out
    outer = [patch(p["r_outer"] * math.cos(t), p["r_outer"] * math.sin(t)) for t in angles]

    def rotate(i, j, sl, profile, h):
        c, s = np.cos(p["coupling"] * profile * h), np.sin(p["coupling"] * profile * h)
        a, b = comps[i][sl].copy(), comps[j][sl].copy()
        comps[i][sl], comps[j][sl] = c * a - 1j * s * b, c * b - 1j * s * a

    def interact(h):
        sl, profile = inner
        rotate(0, 1, sl, profile, h)
        for j in range(n_out):
            rotate(2 + j, 2 + n_out + j, sl, profile, h)
        for j, (sl, profile) in enumerate(outer):
            rotate(0, 2 + j, sl, profile, h)
            rotate(1, 2 + n_out + j, sl, profile, h)

    steps = int(round(p["t_end"] / p["dt"]))
    seen_all, seen_after_inner = np.zeros((n, n)), np.zeros((n, n))
    for step in range(steps):
        interact(p["dt"] / 2)
        comps = sfft.ifft2(kinetic * sfft.fft2(comps, axes=(1, 2), workers=WORKERS), axes=(1, 2), workers=WORKERS) * phase
        interact(p["dt"] / 2)
        if step % 5 == 0:
            seen_all += (abs(comps) ** 2).sum(0)
            seen_after_inner += abs(comps[1]) ** 2 + (abs(comps[2 + n_out:]) ** 2).sum(0)

    weight = (abs(comps) ** 2).sum((1, 2))
    p_inner_only, p_outer, p_both = weight[1], weight[2:2 + n_out], weight[2 + n_out:]
    p_inner = p_inner_only + p_both.sum()
    given_inner = p_both / p_inner                         # chance outer atom j fired, given the inner one did
    overall = p_outer + p_both                             # chance outer atom j fired at all
    order = np.argsort((angles + math.pi) % (2 * math.pi))
    summary = {
        "parameters": p, "norm": float(weight.sum()), "p_inner_fired": float(p_inner),
        "p_each_outer_fired_mean": float(overall.mean()), "p_each_outer_fired_spread": float(overall.std()),
        "p_outer_given_inner": {"on_the_line": float(given_inner[0]), "next_to_the_line": float(given_inner[[1, -1]].mean()),
                                "everywhere_else_mean": float(given_inner[2:-1].mean())},
        "enhancement_on_the_line": float(given_inner[0] / overall[0]),
        "share_of_double_firings_within_one_atom_of_the_line": float(p_both[[0, 1, -1]].sum() / p_both.sum()),
        "share_on_the_line_if_firings_were_independent": 3 / n_out,
    }
    arrays = {"angles_deg": np.degrees((angles + math.pi) % (2 * math.pi) - math.pi)[order],
              "given_inner": given_inner[order], "overall": overall[order],
              "seen_all": seen_all.astype(np.float32), "seen_after_inner": seen_after_inner.astype(np.float32),
              "atoms": np.array([[p["r_inner"], 0.0]] + [[p["r_outer"] * math.cos(t), p["r_outer"] * math.sin(t)] for t in angles])}
    return summary, arrays


# =================================================================================
# Step 5: many runs inside one wave
# =================================================================================
def log_binomial_tail(m, prob, threshold):
    """log of sum_{k >= threshold} C(m, k) prob^k (1 - prob)^(m - k), exactly."""
    k = np.arange(math.ceil(threshold), m + 1)
    logs = gammaln(m + 1) - gammaln(k + 1) - gammaln(m - k + 1) + k * math.log(prob) + (m - k) * math.log1p(-prob)
    top = logs.max()
    return float(top + np.log(np.exp(logs - top).sum()))


def step5():
    s1 = np.load(OUT / "step1.npz")
    p_both, scale = s1["p_both"], float(s1["scale"])
    interference = p_both - scale ** 2 * (s1["p_left"] + s1["p_right"])
    lit = np.abs(p_both) > 1e-6 * p_both.max()
    bright = (interference > 0) & lit
    p_bright = float(p_both[bright].sum() / p_both[lit].sum())      # share of the intensity on bright fringes
    area_bright = float(bright.sum() / lit.sum())                   # share of the pixels that are bright fringes
    line = (p_bright + area_bright) / 2                             # a record "shows the fringes" above this

    # Explicit check for 16 runs: build the whole wave of records and add up its weight.
    amp = np.array([math.sqrt(1 - p_bright), math.sqrt(p_bright)])
    wave = amp
    for _ in range(15):
        wave = np.kron(wave, amp)
    ones = np.array([bin(i).count("1") for i in range(wave.size)])
    explicit = float((wave[ones >= line * 16] ** 2).sum())
    exact16 = math.exp(log_binomial_tail(16, p_bright, line * 16))

    runs = [10, 30, 100, 300, 1000, 3000, 10000]
    by_weight = [min(1.0, math.exp(log_binomial_tail(m, p_bright, line * m))) for m in runs]
    by_count = [math.exp(log_binomial_tail(m, area_bright, line * m)) for m in runs]
    log10_count = [log_binomial_tail(m, area_bright, line * m) / math.log(10) for m in runs]
    # Legacy rounded expectations. Their totals can differ from m, so they are not sample records.
    typical = {str(m): np.round(m * p_both.reshape(-1, 8).sum(1) / p_both.sum()).astype(int) for m in (100, 1000, 10000)}
    summary = {
        "share_of_intensity_on_bright_fringes": p_bright, "share_of_pixels_that_are_bright_fringes": area_bright,
        "a_record_shows_fringes_if_bright_share_exceeds": line,
        "check_16_runs": {"explicit_sum_over_65536_records": explicit, "formula": exact16},
        "runs": runs, "share_of_records_showing_fringes_by_weight": by_weight,
        "share_of_records_showing_fringes_by_count": by_count, "log10_share_by_count": log10_count,
    }
    arrays = {"runs": np.array(runs), "by_weight": np.array(by_weight), "by_count": np.array(by_count),
              "log10_count": np.array(log10_count), **{f"typical_{m}": v for m, v in typical.items()},
              "intensity_bins": p_both.reshape(-1, 8).sum(1) / p_both.sum()}
    return summary, arrays


# =================================================================================
# Step 6: pilot-wave ablation
# =================================================================================
# Narrow slits and a long flight, so the two packets overlap fully before they are read out.
SLIT = dict(sigma=0.5, sep=10.0, t_end=10.0, dt=0.005, n=4000)


def slit_packet(x, t, x0, sigma):
    s = sigma * (1 + 1j * t / (2 * sigma ** 2))
    g = (1 + 1j * t / (2 * sigma ** 2)) ** -0.5 * np.exp(-(x - x0) ** 2 / (4 * sigma * s))
    return g, -(x - x0) / (2 * sigma * s) * g              # the packet and its slope


def rk4(f, x, t, dt):
    k1 = f(x, t)
    k2 = f(x + 0.5 * dt * k1, t + 0.5 * dt)
    k3 = f(x + 0.5 * dt * k2, t + 0.5 * dt)
    k4 = f(x + dt * k3, t + dt)
    return x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def pilot_double_slit(rng):
    p = SLIT
    half = p["sep"] / 2
    start = rng.normal(0, p["sigma"], p["n"]) + np.where(rng.random(p["n"]) < 0.5, -half, half)

    def guided(x, t):                                      # marker off: both packets guide together
        (gl, dl), (gr, dr) = slit_packet(x, t, -half, p["sigma"]), slit_packet(x, t, half, p["sigma"])
        return ((dl + dr) / (gl + gr)).imag

    def guided_marked(x, t):                               # marker on: the two packets no longer interfere
        (gl, dl), (gr, dr) = slit_packet(x, t, -half, p["sigma"]), slit_packet(x, t, half, p["sigma"])
        return ((gl.conj() * dl).imag + (gr.conj() * dr).imag) / (abs(gl) ** 2 + abs(gr) ** 2)

    steps = int(round(p["t_end"] / p["dt"]))
    x_open, x_marked = start.copy(), start.copy()
    keep = np.linspace(0, p["n"] - 1, 120).astype(int)
    paths = np.zeros((steps // 10 + 1, keep.size))
    for i in range(steps):
        if i % 10 == 0:
            paths[i // 10] = x_open[keep]
        x_open = rk4(guided, x_open, i * p["dt"], p["dt"])
        x_marked = rk4(guided_marked, x_marked, i * p["dt"], p["dt"])
    paths[-1] = x_open[keep]

    grid = np.linspace(-80, 80, 8001)
    gl, gr = slit_packet(grid, p["t_end"], -half, p["sigma"])[0], slit_packet(grid, p["t_end"], half, p["sigma"])[0]
    wave_open, wave_marked = abs(gl + gr) ** 2, abs(gl) ** 2 + abs(gr) ** 2
    wave_open, wave_marked = wave_open / wave_open.sum(), wave_marked / wave_marked.sum()
    # Wave deleted: free particles leaving the slits with the same spread of positions and momenta.
    x_free = start + rng.normal(0, 1 / (2 * p["sigma"]), p["n"]) * p["t_end"]

    tau = p["t_end"] / (2 * p["sigma"] ** 2)
    q = p["sep"] * tau / (2 * p["sigma"] ** 2 * (1 + tau ** 2))   # fringe frequency of two spreading packets

    def contrast_points(x):
        return float(2 * abs(np.exp(-1j * q * x).mean()))

    def contrast_density(w):
        return float(2 * abs((w * np.exp(-1j * q * grid)).sum()))

    def cdf(w):
        c = np.cumsum(w)
        return lambda v: np.interp(v, grid, c)

    return {"fringe_contrast": {"quantum_wave": contrast_density(wave_open), "pilot_wave": contrast_points(x_open),
                                "particles_only": contrast_points(x_free)},
            "fringe_contrast_marker_on": {"quantum_wave": contrast_density(wave_marked), "pilot_wave": contrast_points(x_marked),
                                          "particles_only": contrast_points(x_free)},
            "pilot_vs_wave_ks_p": float(kstest(x_open, cdf(wave_open)).pvalue),
            "pilot_vs_wave_ks_p_marker_on": float(kstest(x_marked, cdf(wave_marked)).pvalue),
            "particles_only_vs_wave_ks_p": float(kstest(x_free, cdf(wave_open)).pvalue)}, \
        {"slit_paths": paths, "slit_grid": grid, "slit_wave_open": wave_open, "slit_wave_marked": wave_marked,
         "slit_end_pilot": x_open, "slit_end_marked": x_marked, "slit_end_free": x_free}


def bilinear(field, px, py):
    i0, j0 = np.floor(px).astype(int), np.floor(py).astype(int)
    fx, fy = px - i0, py - j0
    n = field.shape[0]
    i0, j0 = np.clip(i0, 0, n - 2), np.clip(j0, 0, n - 2)
    return (field[i0, j0] * (1 - fx) * (1 - fy) + field[i0 + 1, j0] * fx * (1 - fy)
            + field[i0, j0 + 1] * (1 - fx) * fy + field[i0 + 1, j0 + 1] * fx * fy)


def pilot_two_quanta(rng, n_pairs=2000):
    """Two identical quanta meet at the 50/50 barrier; the wave lives in the plane (x1, x2)."""
    b = BARRIER
    v0, _, steps = calibrate_barrier()
    x, k = grid_1d(b["n"], b["dx"])
    barrier = v0 * np.exp(-x ** 2 / (2 * b["width"] ** 2))
    gl, gr = packet_1d(x, -b["x0"], b["k0"], b["sigma"]), packet_1d(x, b["x0"], -b["k0"], b["sigma"])
    psi = (np.outer(gl, gr) + np.outer(gr, gl)) / math.sqrt(2)
    half_v = np.exp(-0.5j * (barrier[:, None] + barrier[None, :]) * b["dt"])
    kin = np.exp(-0.5j * (k[:, None] ** 2 + k[None, :] ** 2) * b["dt"])

    def velocity_fields(wave):
        spec = sfft.fft2(wave, workers=WORKERS)
        d1 = sfft.ifft2(1j * k[:, None] * spec, workers=WORKERS)
        d2 = sfft.ifft2(1j * k[None, :] * spec, workers=WORKERS)
        return wave, d1, d2

    def velocity(fields, p1, p2):
        w, d1, d2 = (bilinear(f, (p1 - x[0]) / b["dx"], (p2 - x[0]) / b["dx"]) for f in fields)
        dens = abs(w) ** 2 + 1e-300
        return (w.conj() * d1).imag / dens, (w.conj() * d2).imag / dens

    swap = rng.random(n_pairs) < 0.5
    xl, xr = rng.normal(-b["x0"], b["sigma"], n_pairs), rng.normal(b["x0"], b["sigma"], n_pairs)
    p1, p2 = np.where(swap, xr, xl), np.where(swap, xl, xr)
    fields = velocity_fields(psi)
    for _ in range(steps):
        va1, va2 = velocity(fields, p1, p2)
        psi = half_v * sfft.ifft2(kin * sfft.fft2(half_v * psi, workers=WORKERS), workers=WORKERS)
        fields = velocity_fields(psi)
        vb1, vb2 = velocity(fields, p1 + b["dt"] * va1, p2 + b["dt"] * va2)
        p1, p2 = p1 + 0.5 * b["dt"] * (va1 + vb1), p2 + 0.5 * b["dt"] * (va2 + vb2)
    dens = abs(psi) ** 2
    left, right = x < 0, x > 0
    wave_one_each = float(dens[np.ix_(left, right)].sum() + dens[np.ix_(right, left)].sum())
    pilot_one_each = float(np.mean((p1 < 0) != (p2 < 0)))
    return {"one_quantum_each_side": {"quantum_wave": wave_one_each, "pilot_wave": pilot_one_each,
                                      "pilot_wave_pairs": n_pairs, "particles_only": 0.5},
            "norm": float(dens.sum())}, {"pair_end_1": p1, "pair_end_2": p2}


def pilot_single_quantum(rng, n=2000):
    """One quantum at the barrier: a guided particle ends on exactly one side."""
    b = BARRIER
    v0, _, steps = calibrate_barrier()
    x, k = grid_1d(b["n"], b["dx"])
    half_v, kin = np.exp(-0.5j * v0 * np.exp(-x ** 2 / (2 * b["width"] ** 2)) * b["dt"]), np.exp(-0.5j * k ** 2 * b["dt"])
    psi = packet_1d(x, -b["x0"], b["k0"], b["sigma"])
    pos = rng.normal(-b["x0"], b["sigma"], n)

    def velocity(wave, p):
        d = np.fft.ifft(1j * k * np.fft.fft(wave))
        w, dw = np.interp(p, x, wave.real) + 1j * np.interp(p, x, wave.imag), np.interp(p, x, d.real) + 1j * np.interp(p, x, d.imag)
        return (w.conj() * dw).imag / (abs(w) ** 2 + 1e-300)

    for _ in range(steps):
        va = velocity(psi, pos)
        psi = half_v * np.fft.ifft(kin * np.fft.fft(half_v * psi))
        pos = pos + 0.5 * b["dt"] * (va + velocity(psi, pos + b["dt"] * va))
    return {"share_transmitted": {"quantum_wave": float((abs(psi[x > 0]) ** 2).sum()), "pilot_wave": float(np.mean(pos > 0))},
            "both_detectors_fire": {"quantum_wave": 0.0, "pilot_wave": 0.0, "particles_only": 0.0}}


def pilot_bell(rng, n=4000):
    """Two spin-half quanta in the singlet state, each sent through its own Stern-Gerlach magnet."""
    sigma, kick, t_end, dt = 1.0, 3.0, 4.0, 0.01

    def run(theta_a, theta_b, z1, z2):
        delta = theta_a - theta_b
        same, opposite = 0.5 * math.sin(delta / 2) ** 2, 0.5 * math.cos(delta / 2) ** 2
        weights = {(1, 1): same, (-1, -1): same, (1, -1): opposite, (-1, 1): opposite}

        def flow(z, t):
            tau = t / (2 * sigma ** 2)
            var = sigma ** 2 * (1 + tau ** 2)
            spread = tau / (1 + tau ** 2) / (2 * sigma ** 2)
            rho = {s: np.exp(-(z - s * kick * t) ** 2 / (2 * var)) for s in (1, -1)}          # [2, n] each
            vel = {s: s * kick + (z - s * kick * t) * spread for s in (1, -1)}
            num, den = np.zeros_like(z), np.zeros(z.shape[1])
            for (s1, s2), w in weights.items():
                joint = w * rho[s1][0] * rho[s2][1]
                num[0] += joint * vel[s1][0]
                num[1] += joint * vel[s2][1]
                den += joint
            return num / (den + 1e-300)

        z = np.array([z1, z2])
        for i in range(int(round(t_end / dt))):
            z = rk4(flow, z, i * dt, dt)
        return np.sign(z[0]), np.sign(z[1])

    settings = {"a": 0.0, "a2": math.pi / 2, "b": math.pi / 4, "b2": 3 * math.pi / 4}
    corr, wave = {}, {}
    for sa in ("a", "a2"):
        for sb in ("b", "b2"):                                         # fresh pairs for every setting
            o1, o2 = run(settings[sa], settings[sb], rng.normal(0, sigma, n), rng.normal(0, sigma, n))
            corr[f"{sa},{sb}"] = float(np.mean(o1 * o2))
            wave[f"{sa},{sb}"] = -math.cos(settings[sa] - settings[sb])
    s_pilot = abs(corr["a,b"] - corr["a,b2"] + corr["a2,b"] + corr["a2,b2"])
    s_wave = abs(wave["a,b"] - wave["a,b2"] + wave["a2,b"] + wave["a2,b2"])
    s_err = math.sqrt(sum(1 - c ** 2 for c in corr.values()) / n)
    # Same starting points, only the far magnet turned: does the near particle's result change?
    z1, z2 = rng.normal(0, sigma, n), rng.normal(0, sigma, n)
    flipped = float(np.mean(run(settings["a"], settings["b"], z1, z2)[0] != run(settings["a"], settings["b2"], z1, z2)[0]))

    lam = rng.uniform(0, 2 * math.pi, n)                                # wave deleted: each particle carries its own instruction

    def local(ta, tb):
        return float(np.mean(np.sign(np.cos(ta - lam)) * -np.sign(np.cos(tb - lam))))

    s_local = abs(local(settings["a"], settings["b"]) - local(settings["a"], settings["b2"])
                  + local(settings["a2"], settings["b"]) + local(settings["a2"], settings["b2"]))
    return {"chsh": {"quantum_wave": s_wave, "pilot_wave": s_pilot, "pilot_wave_standard_error": s_err, "particles_only": s_local},
            "correlations_pilot_wave": corr, "correlations_quantum_wave": wave,
            "share_of_pairs_whose_first_outcome_changes_when_the_far_setting_changes": flipped}


def step6():
    rng = np.random.default_rng(7)
    slit, arrays = pilot_double_slit(rng)
    pair, pair_arrays = pilot_two_quanta(rng)
    single = pilot_single_quantum(rng)
    bell = pilot_bell(rng)
    arrays.update(pair_arrays)
    return {"double_slit": slit, "two_quanta": pair, "single_quantum": single, "bell": bell}, arrays


# =================================================================================
# Step 7: a wave that collapses (Ghirardi, Rimini and Weber)
# =================================================================================
# The collapse rule: every constituent is hit at a fixed rate. A hit multiplies the wave by a
# Gaussian of width r_c, centred at a point drawn with the probability the wave itself gives
# it, and the wave is renormalised. Between hits the wave evolves exactly as before. The model
# contains no particles; it adds a random process to the wave.
GRW_PROPOSED = {"rate_per_particle_per_second": 1e-16, "localization_length_metres": 1e-7}
# Simulation units (hbar = m = 1, the double slit of step 6). The rate is exaggerated so that
# the effect of size shows within 10,000 constituents.
COLLAPSE = dict(rate=1e-4, r_c=2.5, n=1024, dx=0.2, steps=100, trajectories=20000, batch=4000,
                sizes=[1, 10, 100, 300, 1000, 3000, 10000])
POINTER = dict(displacement=2.0, runs=20000, settled=1 - 1e-9)      # displacement in units of r_c


def collapse_records(weights, rng, runs, displacement, settled):
    """
    One quantum spread over K pixel groups, each read by its own pointer. In the record where
    group j fired, pointer j sits `displacement` (in units of r_c) from its rest position; the
    pointer packets are taken to be narrow compared with r_c. Hits fall on the pointers at
    random and multiply the K records by Gaussian factors. Returns the record each run ends on
    and the number of hits that took.
    """
    k = weights.size
    w = np.tile(weights / weights.sum(), (runs, 1))          # weight (squared amplitude) of each record
    hits = np.zeros(runs, dtype=np.int64)
    active = np.arange(runs)
    while active.size:
        wa = w[active]
        rows = np.arange(active.size)
        j = rng.integers(0, k, active.size)                  # the pointer that is hit
        moved = rng.random(active.size) < wa[rows, j]        # hit centre drawn with the wave's own weights
        centre = np.where(moved, displacement, 0.0) + rng.normal(0.0, math.sqrt(0.5), active.size)
        kept = wa[rows, j] * np.exp(-(displacement - centre) ** 2)
        wa *= np.exp(-centre ** 2)[:, None]
        wa[rows, j] = kept
        wa /= wa.sum(1, keepdims=True)
        w[active] = wa
        hits[active] += 1
        active = active[wa.max(1) < settled]
    return w.argmax(1), hits, w.max(1)


def grw_double_slit(rng, n_constituents, marked=False):
    """
    The double slit of step 6 for a rigid body of N constituents, each hit at COLLAPSE['rate'].
    A hit on any constituent localises the centre of mass, so the centre-of-mass wave is hit N
    times as often. The centre-of-mass wave itself is kept the same for every N, so that only
    the number of constituents changes. Free evolution between hits is exact (Fourier space);
    hits are applied at the middle of each of COLLAPSE['steps'] time steps.
    marked=True carries a which-path marker: the two packets are separate components.
    """
    p, c = SLIT, COLLAPSE
    n, dx, r_c, runs = c["n"], c["dx"], c["r_c"], c["trajectories"]
    x = (np.arange(n) - n // 2) * dx
    k = 2 * math.pi * np.fft.fftfreq(n, dx)
    half = p["sep"] / 2
    packets = np.array([slit_packet(x, 0.0, -half, p["sigma"])[0], slit_packet(x, 0.0, half, p["sigma"])[0]])
    start = packets if marked else packets.sum(0, keepdims=True)           # [components, n]
    start = start / math.sqrt((abs(start) ** 2).sum())
    dt = p["t_end"] / c["steps"]
    kin_half, kin_full = np.exp(-0.25j * k ** 2 * dt), np.exp(-0.5j * k ** 2 * dt)
    tau = p["t_end"] / (2 * p["sigma"] ** 2)
    q = p["sep"] * tau / (2 * p["sigma"] ** 2 * (1 + tau ** 2))            # fringe frequency, as in step 6

    def free(wave, phase):
        return sfft.ifft(phase * sfft.fft(wave, axis=-1, workers=WORKERS), axis=-1, workers=WORKERS)

    def energy(wave):
        spec = (abs(sfft.fft(wave, axis=-1, workers=WORKERS)) ** 2).sum(1)
        return (spec * 0.5 * k ** 2).sum(1) / spec.sum(1)

    energy_start = float(energy(start[None])[0])
    chi, gain, hit_count, pattern = [], [], [], np.zeros(n)
    for _ in range(runs // c["batch"]):                                     # batches keep the memory modest
        size = c["batch"]
        psi = free(np.tile(start, (size, 1, 1)), kin_half)                  # [runs, components, n]
        hits = np.zeros(size, dtype=np.int64)
        for step in range(c["steps"]):
            counts = rng.poisson(n_constituents * c["rate"] * dt, size)
            hits += counts
            while counts.any():
                idx = np.nonzero(counts)[0]
                dens = (abs(psi[idx]) ** 2).sum(1)
                cdf = np.cumsum(dens, axis=1)
                cell = np.minimum((cdf < (rng.random(idx.size) * cdf[:, -1])[:, None]).sum(1), n - 1)
                centre = x[cell] + (rng.random(idx.size) - 0.5) * dx + rng.normal(0.0, r_c / math.sqrt(2), idx.size)
                hit = psi[idx] * np.exp(-(x[None, None, :] - centre[:, None, None]) ** 2 / (2 * r_c ** 2))
                psi[idx] = hit / np.sqrt((abs(hit) ** 2).sum((1, 2), keepdims=True))
                counts[idx] -= 1
            psi = free(psi, kin_full if step < c["steps"] - 1 else kin_half)
        dens = (abs(psi) ** 2).sum(1)                                       # [runs, n], each summing to 1
        chi.append((dens * np.exp(-1j * q * x)).sum(1))
        gain.append(energy(psi) - energy_start)
        hit_count.append(hits)
        pattern += dens.sum(0)
    chi, gain, hit_count = np.concatenate(chi), np.concatenate(gain), np.concatenate(hit_count)
    mean_chi = chi.mean()
    if abs(mean_chi) > 1e-12:
        along = (chi * np.conj(mean_chi) / abs(mean_chi)).real              # component along the mean
        contrast_se = 2 * along.std(ddof=1) / math.sqrt(runs)
    else:
        contrast_se = 2 * math.sqrt((chi.real.var() + chi.imag.var()) / 2 / runs)
    # Exact result for this collapse rule and free flight: the fringe term is multiplied by
    # exp(-N rate * integral over the flight of (1 - exp(-(q s)^2 / (4 r_c^2)))), s = time left.
    nr = n_constituents * c["rate"]
    time_weighted = p["t_end"] - math.sqrt(math.pi) * r_c / q * math.erf(q * p["t_end"] / (2 * r_c))
    summary = {
        "constituents": n_constituents, "expected_hits_during_flight": nr * p["t_end"],
        "mean_hits_per_run": float(hit_count.mean()), "share_of_runs_with_no_hit": float((hit_count == 0).mean()),
        "fringe_contrast": float(2 * abs(mean_chi)), "fringe_contrast_standard_error": float(contrast_se),
        "predicted_reduction_factor": math.exp(-nr * time_weighted),
        "energy_gain": float(gain.mean()), "energy_gain_standard_error": float(gain.std(ddof=1) / math.sqrt(runs)),
        "predicted_energy_gain": nr * p["t_end"] / (4 * r_c ** 2),
    }
    return summary, pattern / runs, x


def step7():
    rng = np.random.default_rng(11)
    c, pt = COLLAPSE, POINTER

    # ---- (i) one record per run: collapse acting on the pointers of the step-1 screen ----
    s1 = np.load(OUT / "step1.npz")
    groups = s1["p_both"].reshape(-1, 8).sum(1)                             # the 80 pixel groups of step 1
    weights = groups / groups.sum()
    record, hits, top = collapse_records(weights, rng, pt["runs"], pt["displacement"], pt["settled"])
    counts = np.bincount(record, minlength=weights.size)
    expected = pt["runs"] * weights
    big = expected >= 5
    observed_binned, expected_binned = counts[big].astype(float), expected[big]
    if (~big).any():
        observed_binned = np.append(observed_binned, counts[~big].sum())
        expected_binned = np.append(expected_binned, expected[~big].sum())
    distance = float(0.5 * abs(counts / pt["runs"] - weights).sum())
    by_chance = [float(0.5 * abs(rng.multinomial(pt["runs"], weights) / pt["runs"] - weights).sum()) for _ in range(400)]
    q_groups = 8 * float(s1["q"])
    records = {
        "runs": pt["runs"], "pixel_groups": int(weights.size), "pointer_displacement_in_r_c": pt["displacement"],
        "share_of_runs_ending_in_one_record": float((top >= pt["settled"]).mean()),
        "hits_per_run_median": float(np.median(hits)), "hits_per_run_90th_percentile": float(np.percentile(hits, 90)),
        "hits_per_pointer_median": float(np.median(hits) / weights.size),
        "seconds_to_one_record_for_pointers_of_1e23_nucleons":
            float(np.median(hits) / weights.size / (1e23 * GRW_PROPOSED["rate_per_particle_per_second"])),
        "outcomes_vs_wave_weights": {"total_variation_distance": distance,
                                     "same_distance_from_sampling_alone_mean": float(np.mean(by_chance)),
                                     "same_distance_from_sampling_alone_5th_to_95th_percentile":
                                         [float(np.percentile(by_chance, 5)), float(np.percentile(by_chance, 95))],
                                     "share_of_sampling_alone_draws_below_it": float(np.mean(np.array(by_chance) < distance)),
                                     "chi_square_p": float(chisquare(observed_binned, expected_binned).pvalue),
                                     "bins_in_test": int(observed_binned.size)},
        "fringe_contrast_on_pixel_groups": {"wave_weights": visibility(weights, q_groups),
                                            "collapse_outcomes": visibility(counts.astype(float), q_groups)},
    }

    # ---- (ii) the double slit with hits: weak for one quantum, strong for a large body ----
    scan, patterns = [], {}
    for size in c["sizes"]:
        summary, pattern, x = grw_double_slit(rng, size)
        scan.append(summary)
        patterns[f"pattern_{size}"] = pattern
    marked, _, _ = grw_double_slit(rng, 1, marked=True)
    p = SLIT
    tau = p["t_end"] / (2 * p["sigma"] ** 2)
    q = p["sep"] * tau / (2 * p["sigma"] ** 2 * (1 + tau ** 2))
    time_weighted = p["t_end"] - math.sqrt(math.pi) * c["r_c"] / q * math.erf(q * p["t_end"] / (2 * c["r_c"]))
    wave_contrast = step6_wave_contrast()
    for row in scan:
        row["predicted_fringe_contrast"] = wave_contrast * row["predicted_reduction_factor"]
        row["sigmas_from_prediction"] = ((row["fringe_contrast"] - row["predicted_fringe_contrast"])
                                         / max(row["fringe_contrast_standard_error"], 1e-12))
    chi2_contrast = float(sum(r["sigmas_from_prediction"] ** 2 for r in scan))
    hit_z = [(r["mean_hits_per_run"] - r["expected_hits_during_flight"]) * c["trajectories"]
             / math.sqrt(r["expected_hits_during_flight"] * c["trajectories"]) for r in scan]
    energy_z = [(r["energy_gain"] - r["predicted_energy_gain"]) / r["energy_gain_standard_error"] for r in scan]
    size_scan = {
        "parameters": c, "quantum_wave_fringe_contrast": wave_contrast, "rows": scan,
        "agreement_with_prediction": {
            "contrast_chi_square": chi2_contrast, "sizes": len(scan), "contrast_chi_square_p": float(chi2.sf(chi2_contrast, len(scan))),
            "largest_contrast_deviation_in_sigmas": float(max(abs(r["sigmas_from_prediction"]) for r in scan)),
            "hit_count_deviations_in_sigmas": [float(z) for z in hit_z],
            "energy_gain_deviations_in_sigmas": [float(z) for z in energy_z]},
        "share_of_flight_that_counts": time_weighted / p["t_end"],
        "expected_hits_at_half_contrast": math.log(2) * p["t_end"] / time_weighted,
        "one_quantum_marked_path": {"fringe_contrast": marked["fringe_contrast"],
                                    "fringe_contrast_standard_error": marked["fringe_contrast_standard_error"]},
        "largest_change_in_any_probability_for_one_quantum": 1 - math.exp(-c["rate"] * p["t_end"]),
    }

    # ---- (iii) where the laboratory sits, at the rate GRW proposed ----
    lam = GRW_PROPOSED["rate_per_particle_per_second"]
    dalton_kg, year_s = 1.66054e-27, 3.156e7
    heaviest = 170_000      # sodium clusters "at masses greater than 170,000 Da" (Pedalino et al., Nature 649, 866, 2026)
    lab = {
        "proposed": GRW_PROPOSED,
        "one_particle": {"years_between_hits": 1 / lam / year_s, "expected_hits_in_one_microsecond": lam * 1e-6},
        "molecule_of_25000_Da": {"nucleons": 25000, "years_between_hits": 1 / (25000 * lam) / year_s,
                                 "expected_hits_in_one_second": 25000 * lam},
        "cluster_of_170000_Da": {"nucleons": heaviest, "years_between_hits": 1 / (heaviest * lam) / year_s,
                                 "expected_hits_in_one_second": heaviest * lam},
        "body_hit_once_per_second": {"nucleons": 1 / lam, "mass_in_nanograms": 1 / lam * dalton_kg * 1e12,
                                     "times_heavier_than_25000_Da": 1 / lam / 25000,
                                     "times_heavier_than_170000_Da": 1 / lam / heaviest},
        "body_of_1e23_nucleons": {"seconds_between_hits": 1 / (1e23 * lam)},
    }
    summary = {"records": records, "size_scan": size_scan, "laboratory": lab}
    half = p["sep"] / 2
    unhit = abs(slit_packet(x, p["t_end"], -half, p["sigma"])[0] + slit_packet(x, p["t_end"], half, p["sigma"])[0]) ** 2
    arrays = {"group_weights": weights, "group_counts": counts, "hits_per_run": hits, "pattern_x": x, **patterns,
              "pattern_quantum": unhit / unhit.sum(),
              "scan_expected_hits": np.array([r["expected_hits_during_flight"] for r in scan]),
              "scan_contrast": np.array([r["fringe_contrast"] for r in scan]),
              "scan_contrast_se": np.array([r["fringe_contrast_standard_error"] for r in scan]),
              "scan_energy_gain": np.array([r["energy_gain"] for r in scan]),
              "scan_energy_gain_se": np.array([r["energy_gain_standard_error"] for r in scan])}
    return summary, arrays


def step6_wave_contrast():
    """Fringe contrast of the unhit wave on the fine grid of step 6 (the same number as its scorecard entry)."""
    p = SLIT
    half = p["sep"] / 2
    grid = np.linspace(-80, 80, 8001)
    wave = abs(slit_packet(grid, p["t_end"], -half, p["sigma"])[0] + slit_packet(grid, p["t_end"], half, p["sigma"])[0]) ** 2
    tau = p["t_end"] / (2 * p["sigma"] ** 2)
    q = p["sep"] * tau / (2 * p["sigma"] ** 2 * (1 + tau ** 2))
    return float(2 * abs((wave / wave.sum() * np.exp(-1j * q * grid)).sum()))


STEPS = {1: step1, 2: step2, 3: step3, 4: step4, 5: step5, 6: step6, 7: step7}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--steps", type=int, nargs="*", default=sorted(STEPS))
    args = parser.parse_args()
    for step in args.steps:
        t0 = time.time()
        summary, arrays = STEPS[step]()
        save(step, summary, arrays)
        print(f"=== step {step} done in {time.time() - t0:.0f}s ===")
        print(json.dumps(summary, indent=1)[:6000])


if __name__ == "__main__":
    main()
