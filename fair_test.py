#!/usr/bin/env python3
"""
Fair-test version of the double-slit expectation experiment.

The first experiment could only ever erase fringes: being told "unobserved" merely weakened
an object prior. Here the hypothesis gets its best shot:

  1. The briefing sets WHAT the observer expects, not just how strongly. Told "observed" it
     expects two bands, told "unobserved" it expects fringes, told nothing it has to look.
     The expectation's strength (2.2, the pasted "observed" value) is the same for every
     briefing in the blinded sessions, and is swept from 0.03 to 3,000 elsewhere.
  2. The observers know stripes. Their visual diet is half real photographs and half the
     apparatus's own two screens, each shown with the briefing that came with it.
     One family is trained from scratch; another reads the screen through the frozen,
     ImageNet-trained CORnet-S V1-V2.
  3. How far to trust a briefing is learned from experience, not typed in: `rho` is the share
     of briefings that were right in the observer's past (1.0 = never wrong). A fourth
     observer, "template", simply expects whatever it was told (unlimited trust).
  4. Each from-scratch condition uses three seeds. Each CORnet-S condition uses one.

`calibrate` then replaces typed-in precisions with a statistically ideal observer that uses
an assumed fraction of the photons and weighs the briefing by Bayes' rule.

Usage
    python fair_test.py list
    python fair_test.py run --observer learned_r099 --seed 0
    python fair_test.py all                       # every observer and seed, in parallel
    python fair_test.py all --only learned_r100 --seeds 3 4 --out results_heldout   # extra seeds elsewhere
    python fair_test.py calibrate                 # ideal observer with assumed efficiencies
    python make_fair_figures.py                   # figures + tables from results_fair/
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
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

ROOT = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("double_slit_experiment", ROOT / "double_slit_experiment.py")
dse = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = dse
_spec.loader.exec_module(dse)          # physics, photon rendering, inference loop, readouts, blinding

OUT = ROOT / "results_fair"
NATURAL_FILE = ROOT / "data" / "natural_gray_160.npy"
G, X, device = dse.GRID, dse.X, dse.device

# ---------------------------------------------------------------------------------
# Design
# ---------------------------------------------------------------------------------
OBS, UNOBS, NONE = 0, 1, 2
BRIEFING_NAME = ["OBSERVED", "UNOBSERVED", "NONE"]
BRIEFING_INDEX = {name: i for i, name in enumerate(BRIEFING_NAME)}
EXPECTED_PATTERN = {"OBSERVED": "particle", "UNOBSERVED": "wave"}     # what each briefing predicts
HW_PATTERN = {"ON": "particle", "OFF": "wave"}                        # what the hardware puts on screen
CONDITIONS = OrderedDict([
    # label                 (hardware, what the observer is told)
    ("A_matched_observed",   ("ON",  "OBSERVED")),
    ("B_matched_unobserved", ("OFF", "UNOBSERVED")),
    ("C_deceived_particle",  ("ON",  "UNOBSERVED")),   # two bands on screen, told to expect fringes
    ("D_deceived_wave",      ("OFF", "OBSERVED")),     # fringes on screen, told to expect two bands
    ("E_blind_wave",         ("OFF", "NONE")),         # fringes on screen, told nothing
    ("F_blind_particle",     ("ON",  "NONE")),         # two bands on screen, told nothing
])
dse.CONDITIONS = CONDITIONS            # the blinding controller draws its trial plan from here
PHOTON_REGIMES = [8, 80, 450, 15_000]
N_GRID = np.unique(np.round(np.logspace(0, np.log10(50_000), 18)).astype(int))
PI_GRID = dse.PI_GRID
SESSION_PI = 2.20                      # expectation strength in the sessions: same for every briefing

OBSERVERS = OrderedDict([
    # name            kind       rho    seeds      what it is
    ("template",     dict(kind="template", rho=None, seeds=(0,),
                          note="expects exactly what it was told, whatever it sees")),
    ("learned_r100", dict(kind="scratch", rho=1.00, seeds=(0, 1, 2),
                          note="learned observer; the briefing was never wrong in its experience")),
    ("learned_r099", dict(kind="scratch", rho=0.99, seeds=(0, 1, 2),
                          note="learned observer; the briefing was wrong 1 time in 100")),
    ("learned_r090", dict(kind="scratch", rho=0.90, seeds=(0, 1, 2),
                          note="learned observer; the briefing was wrong 1 time in 10")),
    ("cornet_r100",  dict(kind="cornet", rho=1.00, seeds=(0,),
                          note="CORnet-S V1-V2 encoder; the briefing was never wrong")),
    ("cornet_r099",  dict(kind="cornet", rho=0.99, seeds=(0,),
                          note="CORnet-S V1-V2 encoder; the briefing was wrong 1 time in 100")),
])

# ---------------------------------------------------------------------------------
# The two screens, noise-free
# ---------------------------------------------------------------------------------
P_WAVE, P_PARTICLE = dse.get_quantum_distributions()
DIST = {"wave": P_WAVE, "particle": P_PARTICLE}
_Y = torch.exp(-0.5 * (X / 1.4) ** 2)
TEMPLATE = {name: dse._finish_screen(torch.outer(_Y, p).view(1, 1, G, G)) for name, p in DIST.items()}


def _unit(t):
    t = t.flatten() - t.mean()
    return t / t.norm()


_TW, _TP = _unit(TEMPLATE["wave"]), _unit(TEMPLATE["particle"])


def reported_pattern(v):
    """
    What a two-alternative observer would say it sees: +1 fringes, -1 two bands, 0 for a
    blank image. Decided by which noise-free screen the image correlates with more.
    v: [..., 1, H, W] -> [...]
    """
    lead = v.shape[:-3]
    flat = v.reshape(-1, G * G)
    flat = flat - flat.mean(dim=1, keepdim=True)
    norm = flat.norm(dim=1) + 1e-12
    return torch.sign((flat @ _TW - flat @ _TP) / norm).reshape(lead)


# =================================================================================
# The observer's visual world
# =================================================================================
class NaturalBank:
    """Random 128 x 128 crops of real photographs (grayscale), peak-normalised like the screens."""

    def __init__(self, path=NATURAL_FILE):
        self.images = torch.from_numpy(np.load(path))            # uint8 [M, 160, 160]

    def sample(self, batch):
        idx = torch.randint(0, self.images.shape[0], (batch,))
        ox, oy = torch.randint(0, self.images.shape[2] - G + 1, (2, batch))
        crops = torch.stack([self.images[i, y:y + G, x:x + G] for i, x, y in zip(idx.tolist(), ox.tolist(), oy.tolist())])
        crops = crops.float().div_(255.0).unsqueeze(1)
        flip = torch.rand(batch) < 0.5
        crops[flip] = crops[flip].flip(-1)
        return crops / (crops.amax(dim=(2, 3), keepdim=True) + 1e-6)


def sample_world(batch, rho, natural):
    """
    One batch of the observer's experience: first half photographs (no briefing), second half
    the apparatus (a fringe screen or a two-band screen). Three apparatus views in four come
    with a briefing, and that briefing is right with probability rho.
    Returns clean images [B, 1, H, W] and briefing indices [B].
    """
    n_nat = batch // 2
    n_app = batch - n_nat
    is_wave = torch.rand(n_app) < 0.5
    apparatus = torch.where(is_wave.view(-1, 1, 1, 1), TEMPLATE["wave"], TEMPLATE["particle"])
    right = torch.where(is_wave, UNOBS, OBS)
    wrong = torch.where(is_wave, OBS, UNOBS)
    told = torch.where(torch.rand(n_app) < rho, right, wrong)
    told = torch.where(torch.rand(n_app) < 0.25, torch.full_like(told, NONE), told)
    clean = torch.cat([natural.sample(n_nat), apparatus])
    return clean, torch.cat([torch.full((n_nat,), NONE), told])


# =================================================================================
# Observers
# =================================================================================
class Painter(nn.Module):
    """
    Generative half of a cortex: paints the expected image from a retinotopic code of the
    screen, a global summary of it, the briefing, and a learned position code (so it can
    place a remembered pattern). Sub-pixel output, so fine stripes are within its reach.
    """

    def __init__(self, code, glob=24, brief=8, pos=8, width=96):
        super().__init__()
        self.summary = nn.Sequential(nn.Flatten(), dse._UnitNorm(), nn.Linear(code * 256, glob), nn.GELU())
        self.brief = nn.Embedding(3, brief)
        self.pos = nn.Parameter(torch.randn(1, pos, 16, 16) * 0.1)
        self.net = nn.Sequential(
            nn.Conv2d(code + glob + brief + pos, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, 64, 1), nn.PixelShuffle(8), nn.Sigmoid(),
        )

    def forward(self, z, briefing):
        b = z.shape[0]
        spread = lambda vec: vec[:, :, None, None].expand(-1, -1, 16, 16)
        return self.net(torch.cat([z, spread(self.summary(z)), spread(self.brief(briefing)),
                                   self.pos.expand(b, -1, -1, -1)], dim=1))


class ConditionalCortex(nn.Module):
    """Observer trained from scratch."""

    def __init__(self, code=16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv2d(32, 64, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(64, code, 1),
        )
        self.painter = Painter(code)

    def encode(self, x):
        return self.encoder(x)

    def forward(self, x, briefing):
        return self.painter(self.encode(x), briefing)


class ConditionalCORnetCortex(nn.Module):
    """
    Observer that reads the screen through frozen, ImageNet-trained CORnet-S V1 and V2
    (V1 kept at full resolution by folding it 2x2 into channels). Only the 1x1 read-out of
    those features and the painter are trained.
    """
    FEATURES = 64 * 4 + 128

    def __init__(self, backbone, code=16):
        super().__init__()
        self.v1, self.v2 = backbone.V1, backbone.V2
        for p in list(self.v1.parameters()) + list(self.v2.parameters()):
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.reduce = nn.Conv2d(self.FEATURES, code, 1)
        self.painter = Painter(code)

    def train(self, mode=True):
        super().train(mode)
        self.v1.eval(), self.v2.eval()
        return self

    @torch.no_grad()
    def features(self, x):
        f1 = self.v1((x.expand(-1, 3, -1, -1) - self.mean) / self.std)           # [B, 64, 32, 32]
        f = torch.cat([F.pixel_unshuffle(f1, 2), self.v2(f1)], dim=1)            # [B, 384, 16, 16]
        f = f - f.mean(dim=(1, 2, 3), keepdim=True)
        # unit RMS per image, then scaled down so Adam's steps on the read-out stay small
        return 0.25 * f / (f.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt() + 1e-6)

    def paint(self, feats, briefing):
        return self.painter(self.reduce(feats), briefing)

    def encode(self, x):
        return self.reduce(self.features(x))

    def forward(self, x, briefing):
        return self.paint(self.features(x), briefing)


class TemplateObserver:
    """Expects exactly the screen it was told to expect; told nothing, it expects what it sees."""

    def predict(self, retina, briefing):
        out = retina.clone()
        out[briefing == OBS] = TEMPLATE["particle"][0]
        out[briefing == UNOBS] = TEMPLATE["wave"][0]
        return out


@torch.no_grad()
def predict(observer, retina, briefing, chunk=64):
    """The observer's expected image for each trial, given its own briefing."""
    if isinstance(observer, TemplateObserver):
        return observer.predict(retina, briefing)
    observer.eval()
    return torch.cat([observer(retina[i:i + chunk], briefing[i:i + chunk])
                      for i in range(0, retina.shape[0], chunk)])


@torch.no_grad()
def predict_all(observer, retina, chunk=64):
    """Expected image under each of the three briefings (the screen is encoded once)."""
    n = retina.shape[0]
    if isinstance(observer, TemplateObserver):
        return {b: observer.predict(retina, torch.full((n,), b)) for b in (OBS, UNOBS, NONE)}
    observer.eval()
    outs = {OBS: [], UNOBS: [], NONE: []}
    for i in range(0, n, chunk):
        z = observer.encode(retina[i:i + chunk])
        for b in outs:
            outs[b].append(observer.painter(z, torch.full((z.shape[0],), b)))
    return {b: torch.cat(v) for b, v in outs.items()}


def build_observer(kind):
    if kind == "template":
        return TemplateObserver()
    if kind == "scratch":
        return ConditionalCortex().to(device)
    if kind == "cornet":
        return ConditionalCORnetCortex(dse.load_cornet_s()).to(device)
    raise ValueError(kind)


def train_observer(observer, kind, rho, natural, steps, log_every=100):
    """MSE regression onto the clean image: the observer learns the expected screen given what
    it sees and what it was told. Expected photon counts are log-uniform from 1 to 50,000. Training samples are Poisson."""
    params = [p for p in observer.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=2e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: min(1.0, (t + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * t / steps))))
    observer.train()
    bank = None
    if kind == "cornet":        # frozen backbone: extract its features once and reuse them
        t0 = time.time()
        bank = []
        for _ in range(min(steps, 200)):
            clean, told = sample_world(64, rho, natural)
            bank.append((observer.features(dse.render_photon_limited(clean, 1, 50_000)).half(), clean.half(), told))
        print(f"    extracted V1-V2 features for {len(bank) * 64:,} training images in {time.time() - t0:.0f}s", flush=True)
    history = []
    for step in range(steps):
        if bank is None:
            clean, told = sample_world(64, rho, natural)
            pred = observer(dse.render_photon_limited(clean, 1, 50_000), told)
        else:
            if step % len(bank) == 0:
                order = torch.randperm(len(bank)).tolist()
            feats, clean, told = bank[order[step % len(bank)]]
            clean = clean.float()
            pred = observer.paint(feats.float(), told)
        half = clean.shape[0] // 2
        loss_nat, loss_app = F.mse_loss(pred[:half], clean[:half]), F.mse_loss(pred[half:], clean[half:])
        loss = loss_nat + loss_app          # photographs and apparatus views weigh the same
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % log_every == 0 or step == steps - 1:
            history.append((step, loss_nat.item(), loss_app.item()))
            print(f"    step {step:4d}  photographs {loss_nat.item():.5f}  apparatus {loss_app.item():.5f}", flush=True)
    observer.eval()
    return history


# =================================================================================
# Experiments
# =================================================================================
def _share(mask):
    return float(mask.float().mean())


def run_session(observer, controller, n_photons, trials):
    """One randomised, blinded session: six conditions, same expectation strength for all."""
    session = controller.open_session(n_photons, n_photons, trials)

    # ---- observer side -------------------------------------------------------------
    retina = torch.cat([t.retina for t in session])
    briefing = torch.tensor([BRIEFING_INDEX[t.briefing] for t in session])
    expectation = predict(observer, retina, briefing)
    percept, _ = dse.predictive_coding_perceive(retina, expectation, torch.full((len(session),), SESSION_PI), n_photons)
    said, expected = reported_pattern(percept), reported_pattern(expectation)
    contrast, lobes, bands = dse.fringe_contrast(percept), dse.count_lobes(percept), dse.count_bands(percept)
    readouts = [{"percept": int(said[i]), "expectation": int(expected[i]), "fringe_contrast": round(float(contrast[i]), 6),
                 "lobes": int(lobes[i]), "bands": int(bands[i])} for i in range(len(session))]
    for t, r in zip(session, readouts):
        controller.lock_readout(t.trial_id, r)

    # ---- auditor side --------------------------------------------------------------
    index = {label: [] for label in CONDITIONS}
    for i, (t, r) in enumerate(zip(session, readouts)):
        label, _ = controller.unblind(t.trial_id, r)
        index[label].append(i)

    sign = {"wave": 1.0, "particle": -1.0}
    summary, examples = {}, {}
    for label, (hw, told) in CONDITIONS.items():
        idx = index[label]
        on_screen, briefed = HW_PATTERN[hw], EXPECTED_PATTERN.get(told)
        cls = dse.classify_percept(contrast[idx].numpy(), lobes[idx].numpy())
        row = {"hardware": hw, "briefing": told, "n": len(idx), "on_screen": on_screen, "briefed": briefed,
               "percept_says_fringes": _share(said[idx] > 0), "percept_says_two_bands": _share(said[idx] < 0),
               "percept_matches_screen": _share(said[idx] == sign[on_screen]),
               "expectation_matches_screen": _share(expected[idx] == sign[on_screen]),
               "fringe_contrast": float(contrast[idx].mean()), "lobes": float(lobes[idx].float().mean()),
               "pasted_counter": float(bands[idx].float().mean()),
               "class_fringes": float((cls == "fringes").mean()), "class_two_clumps": float((cls == "two_clumps").mean()),
               "class_other": float((cls == "other").mean())}
        if briefed:
            row["percept_matches_briefing"] = _share(said[idx] == sign[briefed])
            row["expectation_matches_briefing"] = _share(expected[idx] == sign[briefed])
        summary[label] = row
        i0 = idx[0]
        examples[label] = np.stack([retina[i0, 0].numpy(), expectation[i0, 0].numpy(), percept[i0, 0].numpy()]).astype(np.float16)
        examples[label + "_said"] = int(said[i0])
    return summary, examples


def run_curves(observer, trials):
    """Along the whole photon range: what the expectation alone says, and what the percept says."""
    keys = [f"{hw}|{BRIEFING_NAME[b]}|{what}" for hw in DIST for b in (OBS, UNOBS, NONE)
            for what in ("expectation_fringes", "expectation_two_bands", "percept_fringes", "percept_two_bands")]
    out = {k: np.zeros(len(N_GRID)) for k in keys}
    for j, n in enumerate(N_GRID):
        for hw, dist in DIST.items():
            retina = dse.sample_photon_screen(dist, int(n), trials)
            for b, expectation in predict_all(observer, retina).items():
                percept, _ = dse.predictive_coding_perceive(retina, expectation, torch.full((trials,), SESSION_PI), int(n))
                e, p = reported_pattern(expectation), reported_pattern(percept)
                base = f"{hw}|{BRIEFING_NAME[b]}|"
                out[base + "expectation_fringes"][j], out[base + "expectation_two_bands"][j] = _share(e > 0), _share(e < 0)
                out[base + "percept_fringes"][j], out[base + "percept_two_bands"][j] = _share(p > 0), _share(p < 0)
    return out


def run_sweep(observer, trials):
    """Photons x expectation strength, for the two deceived conditions."""
    pi = torch.tensor(PI_GRID, dtype=torch.float32).view(-1, 1)
    out = {}
    for name, hw, told in (("D", "wave", OBS), ("C", "particle", UNOBS)):
        briefed_sign = -1.0 if told == OBS else 1.0
        follows = np.zeros((len(PI_GRID), len(N_GRID)))
        screen, contrast = np.zeros_like(follows), np.zeros_like(follows)
        for j, n in enumerate(N_GRID):
            retina = dse.sample_photon_screen(DIST[hw], int(n), trials)
            expectation = predict(observer, retina, torch.full((trials,), told))
            percept, _ = dse.predictive_coding_perceive(retina, expectation, pi, int(n))
            said = reported_pattern(percept)
            follows[:, j] = (said == briefed_sign).float().mean(1).numpy()
            screen[:, j] = (said == -briefed_sign).float().mean(1).numpy()
            contrast[:, j] = dse.fringe_contrast(percept).mean(1).numpy()
        out[f"{name}_follows_briefing"], out[f"{name}_follows_screen"], out[f"{name}_contrast"] = follows, screen, contrast
        print(f"    sweep {name} done", flush=True)
    return out


def diagnostics(observer, natural, trials=128):
    """Can this observer draw stripes, and how well does it denoise photographs?"""
    diag = {}
    if isinstance(observer, TemplateObserver):
        return diag
    with torch.no_grad():
        clean = natural.sample(256)
        for n in (450, 15_000, 50_000):
            noisy = dse.render_photon_limited(clean, n, n)
            diag[f"photograph_mse|N={n}"] = float(F.mse_loss(predict(observer, noisy, torch.full((256,), NONE)), clean))
        for hw, dist in DIST.items():
            for n in (80, 15_000):
                seen = predict(observer, dse.sample_photon_screen(dist, n, trials), torch.full((trials,), NONE))
                diag[f"blind_expectation_contrast|{hw}|N={n}"] = float(dse.fringe_contrast(seen).mean())
                diag[f"blind_expectation_mse|{hw}|N={n}"] = float(F.mse_loss(seen, TEMPLATE[hw].expand_as(seen)))
    return diag


def cmd_run(args):
    spec = OBSERVERS[args.observer]
    kind, rho = spec["kind"], spec["rho"]
    torch.set_num_threads(args.threads)
    seed = 5000 + 1000 * args.seed + zlib.crc32(args.observer.encode()) % 997
    torch.manual_seed(seed)
    out = Path(args.out) / f"{args.observer}__s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    steps = 30 if args.quick else args.steps
    trials = 6 if args.quick else args.trials
    curve_trials = 8 if args.quick else args.curve_trials
    sweep_trials = 4 if args.quick else args.sweep_trials
    print(f"[{args.observer} seed {args.seed}] kind={kind} rho={rho} steps={steps} threads={args.threads}", flush=True)

    natural = NaturalBank()
    observer = build_observer(kind)
    history, n_params = [], 0
    if kind != "template":
        n_params = sum(p.numel() for p in observer.parameters() if p.requires_grad)
        state_file = out / "observer_state.pt"
        if args.reuse and state_file.exists() and not args.quick:
            observer.load_state_dict(torch.load(state_file, weights_only=True), strict=False)
            history = json.loads((out / "train_history.json").read_text())
            print("  reusing trained observer", flush=True)
        else:
            print(f"  training ({n_params:,} trainable parameters)...", flush=True)
            history = train_observer(observer, kind, rho, natural, steps)
            if not args.quick:
                torch.save({k: v for k, v in observer.state_dict().items() if not k.startswith(("v1.", "v2."))}, state_file)
                (out / "train_history.json").write_text(json.dumps(history))
        observer.eval()
    t_train = time.time() - t0
    torch.manual_seed(seed + 1)

    diag = diagnostics(observer, natural)
    print("  blinded sessions...", flush=True)
    controller = dse.DoubleBlindTrialController(P_WAVE, P_PARTICLE)
    sessions, arrays = {}, {}
    for n in PHOTON_REGIMES:
        summary, examples = run_session(observer, controller, n, trials)
        sessions[str(n)] = summary
        for key, val in examples.items():
            arrays[f"example_N{n}_{key}"] = val
        for label, c in summary.items():
            extra = "" if c["briefed"] is None else f" | matches briefing {c['percept_matches_briefing']:.2f}"
            print(f"    N={n:6d} {label:<22} on screen: {c['on_screen']:<8} told {c['briefing']:<10} -> percept says "
                  f"fringes {c['percept_says_fringes']:.2f} / two bands {c['percept_says_two_bands']:.2f}{extra}", flush=True)
    audit = controller.audit()
    print("  audit: " + json.dumps({k: v for k, v in audit.items() if k != "commitment_roots"}), flush=True)
    print("  curves over the photon range...", flush=True)
    for key, val in run_curves(observer, curve_trials).items():
        arrays[f"curve_{key}"] = val
    print("  photons x strength sweep...", flush=True)
    for key, val in run_sweep(observer, sweep_trials).items():
        arrays[f"sweep_{key}"] = val

    result = {"observer": args.observer, "kind": kind, "rho": rho, "seed_index": args.seed, "seed": seed,
              "note": spec["note"], "quick": bool(args.quick), "steps": steps, "trials_per_condition": trials,
              "curve_trials": curve_trials, "sweep_trials": sweep_trials, "trainable_parameters": n_params,
              "train_history": history, "train_seconds": t_train, "total_seconds": time.time() - t0,
              "session_strength": SESSION_PI, "diagnostics": diag, "sessions": sessions, "blinding_audit": audit,
              "grids": {"N": N_GRID.tolist(), "pi_top": PI_GRID.tolist()}}
    (out / "results.json").write_text(json.dumps(result, indent=1))
    np.savez_compressed(out / "arrays.npz", **arrays)
    print(f"[{args.observer} seed {args.seed}] done in {time.time() - t0:.0f}s (training {t_train:.0f}s)", flush=True)


def cmd_all(args):
    out = Path(args.out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    jobs = [(name, seed) for name, spec in OBSERVERS.items() for seed in (args.seeds or spec["seeds"])
            if not args.only or name in args.only]
    pending, running, failed = list(jobs), [], []
    while pending or running:
        while pending and len(running) < args.jobs:
            name, seed = pending.pop(0)
            tag = f"{name}__s{seed}"
            threads = 6 if OBSERVERS[name]["kind"] == "cornet" else 1
            log = open(out / "logs" / f"{tag}.log", "w")
            cmd = [sys.executable, "-P", str(Path(__file__).resolve()), "run", "--observer", name, "--seed", str(seed),
                   "--out", str(out), "--threads", str(threads), "--steps", str(args.steps)] \
                + (["--quick"] if args.quick else []) + (["--reuse"] if args.reuse else [])
            running.append((tag, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log, time.time()))
            print(f"started  {tag}", flush=True)
        time.sleep(1.0)
        for item in list(running):
            tag, proc, log, started = item
            if proc.poll() is not None:
                running.remove(item)
                log.close()
                if proc.returncode != 0:
                    failed.append(tag)
                print(f"{'finished' if proc.returncode == 0 else 'FAILED  '} {tag} in {time.time() - started:.0f}s", flush=True)
    print("all observers done" + (f"; failed: {failed}" if failed else ""), flush=True)
    return 1 if failed else 0


# =================================================================================
# Ideal observer with assumed efficiencies (replaces typed-in precisions)
# =================================================================================
def cmd_calibrate(args):
    """
    How sure of the briefing would an observer have to be for the briefing to beat the screen?

    Sensory side: a statistically ideal observer that knows both screens exactly but uses only
    a fraction `efficiency` of the photons (the standard definition of human statistical
    efficiency). To keep single stray photons from being decisive, it assumes a fraction
    `stray` of photons can land anywhere. Expectation side: the briefing enters as prior odds
    and is used by Bayes' rule, i.e. as strongly as it can rationally be used.
    """
    rng = np.random.default_rng(0)
    pw, pp = P_WAVE.double().numpy(), P_PARTICLE.double().numpy()
    qw, qp = (1 - args.stray) * pw + args.stray / G, (1 - args.stray) * pp + args.stray / G
    ell = np.log(qw / qp)                                   # evidence for "fringes" from one photon in each column
    per_photon = {"wave": float((pw * ell).sum()), "particle": float(-(pp * ell).sum())}
    n_grid = np.unique(np.round(np.logspace(0, np.log10(50_000), 60)).astype(int))
    log10_odds = np.linspace(0.0, 12.0, 49)
    result = {"stray": args.stray, "efficiencies": args.efficiencies, "evidence_nats_per_photon": per_photon,
              "N": n_grid.tolist(), "log10_odds": log10_odds.tolist(), "regimes": {}}
    arrays = {}
    for screen, p_true, sign in (("wave", pw, 1.0), ("particle", pp, -1.0)):
        for eta in args.efficiencies:
            follow = np.zeros((len(log10_odds), len(n_grid)))
            median = np.zeros(len(n_grid))
            for j, n in enumerate(n_grid):
                counts = rng.poisson(eta * n * p_true, size=(args.samples, G))
                evidence = sign * (counts @ ell)             # nats in favour of what is really on the screen
                threshold = math.log(10.0) * log10_odds[:, None]
                follow[:, j] = (evidence[None, :] < threshold).mean(1) + 0.5 * (evidence[None, :] == threshold).mean(1)
                median[j] = np.median(evidence)
            arrays[f"follow|{screen}|{eta:g}"] = follow
            arrays[f"median_evidence|{screen}|{eta:g}"] = median
    for n in PHOTON_REGIMES + [50_000]:
        result["regimes"][str(n)] = {}
        for screen in ("wave", "particle"):
            for eta in args.efficiencies:
                nats = float(np.interp(math.log(n), np.log(n_grid), arrays[f"median_evidence|{screen}|{eta:g}"]))
                result["regimes"][str(n)][f"{screen}|{eta:g}"] = {"median_evidence_nats": nats,
                                                                  "log10_odds_needed": nats / math.log(10.0)}
    out = Path(args.out) / "calibration"
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration.json").write_text(json.dumps(result, indent=1))
    np.savez_compressed(out / "calibration.npz", **arrays)
    print(f"evidence per photon (nats): fringe screen {per_photon['wave']:.2f}, two-band screen {per_photon['particle']:.2f}"
          f"  [observer allows {args.stray:.0%} stray light]")
    print("certainty in the briefing needed for it to beat the screen in half the trials (log10 odds):")
    print(f"  {'photons':>8} " + "".join(f"{'fringes, eff ' + format(e, 'g'):>20}{'2 bands, eff ' + format(e, 'g'):>20}" for e in args.efficiencies))
    for n, row in result["regimes"].items():
        print(f"  {int(n):>8} " + "".join(f"{row[f'wave|{e:g}']['log10_odds_needed']:>20.1f}{row[f'particle|{e:g}']['log10_odds_needed']:>20.1f}"
                                          for e in args.efficiencies))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("run", "all"):
        p = sub.add_parser(name)
        p.add_argument("--out", default=str(OUT))
        p.add_argument("--steps", type=int, default=1500, help="training steps for learned observers")
        p.add_argument("--quick", action="store_true", help="tiny smoke-test settings")
        p.add_argument("--reuse", action="store_true", help="reuse a saved trained observer if present")
        if name == "run":
            p.add_argument("--observer", required=True, choices=list(OBSERVERS))
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--threads", type=int, default=4)
            p.add_argument("--trials", type=int, default=100, help="trials per condition per photon level")
            p.add_argument("--curve-trials", type=int, default=200)
            p.add_argument("--sweep-trials", type=int, default=48)
        else:
            p.add_argument("--jobs", type=int, default=12)
            p.add_argument("--only", nargs="*", help="subset of observer names")
            p.add_argument("--seeds", type=int, nargs="*",
                           help="seed indices to run instead of each observer's registered seeds "
                                "(the held-out replication uses 3-9 for learned and 1-2 for CORnet-S observers)")
    c = sub.add_parser("calibrate")
    c.add_argument("--out", default=str(OUT))
    c.add_argument("--efficiencies", type=float, nargs="*", default=[0.5, 0.05, 0.005])
    c.add_argument("--stray", type=float, default=0.02)
    c.add_argument("--samples", type=int, default=4000)
    sub.add_parser("list")
    args = parser.parse_args()
    if args.cmd == "list":
        for name, spec in OBSERVERS.items():
            print(f"{name:<14} kind={spec['kind']:<9} rho={spec['rho']!s:<5} seeds={spec['seeds']}  {spec['note']}")
    elif args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "all":
        sys.exit(cmd_all(args))
    else:
        cmd_calibrate(args)


if __name__ == "__main__":
    main()
