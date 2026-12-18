#!/usr/bin/env python3
"""
Double-slit "expectation-swap" experiment, in silico -- upgraded from the pasted script.

What is simulated
    Physics   : photon hits are sampled from the textbook wave (which-path OFF) or
                particle (which-path ON) screen distribution. Nothing the observer does
                can change them.
    Observer  : a "cortex" (a generative network trained on a visual diet) makes a
                top-down prediction; the percept is the free-energy minimum between the
                retinal input and that prediction, weighted by two precisions:
                    pi_sensory = (N_photons / 600) ** 0.75        (set by photon count)
                    pi_top     = 2.20 if told OBSERVED else 0.12  (set by the briefing)

Tweaks implemented on top of the pasted script
    1. Blinding     : shuffled trial order, pre-committed assignment (HMAC + root hash),
                      readouts locked before unblinding, full audit.
    2. Object bias  : latent-size sweep, a fringe-containing training diet, photon-limited
                      training noise, and a higher-capacity cortex that can draw fringes.
    3. Prior clamp  : pi_top pushed to 25 and far beyond ("pathological" priors).
    4. Phase diagram: N_photons x pi_top sweep for both hardware states.
    5. Backbone     : frozen ImageNet-pretrained CORnet-S V1->V2->V4 instead of the
                      scratch encoder (needs weights/cornet_s-1d3f7974.pth).

Readouts
    The pasted band counter is kept, but it misses smooth blobs (it scores 19% of clean
    training objects as "0 bands"), so two robust readouts are reported next to it:
    fringe contrast at the true fringe spacing, and the number of coarse clumps.

Usage
    python double_slit_experiment.py list
    python double_slit_experiment.py run --arm baseline_z8
    python double_slit_experiment.py all            # every arm, in parallel
    python double_slit_experiment.py all --only baseline_z8 --replicates 1 2 3 4 --sessions-only
    python double_slit_experiment.py all --reuse    # re-score saved cortices without retraining
    python make_figures.py                          # figures + summary table from results/
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import secrets
import subprocess
import sys
import time
import warnings
import zlib
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "results"
CORNET_WEIGHTS = ROOT / "weights" / "cornet_s-1d3f7974.pth"
CORNET_URL = "https://s3.amazonaws.com/cornet-models/cornet_s-1d3f7974.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GRID = 128
X = torch.linspace(-4.0, 4.0, GRID, device=device)
K_FRINGE = 4.0  # cos^2(K x) fringes -> angular spatial frequency 2K

# ---------------------------------------------------------------------------------
# Experimental design constants (the first three are the pasted script's own values)
# ---------------------------------------------------------------------------------
CONDITIONS = OrderedDict([
    # label                  (hardware state, what the observer is told)
    ("A_matched_observed",   ("ON",  "OBSERVED")),
    ("B_matched_unobserved", ("OFF", "UNOBSERVED")),
    ("C_deceptive_observed", ("ON",  "UNOBSERVED")),  # secretly particles, expects waves
    ("D_deceptive_wave",     ("OFF", "OBSERVED")),    # secretly waves, expects particles
])
BRIEFING_PRECISION = {"OBSERVED": 2.20, "UNOBSERVED": 0.12}
PHOTON_REGIMES = [80, 450, 15_000]

CLAMP_PRECISIONS = [2.20, 25.0, 250.0, 2500.0]          # 25 is the paste's "pathological" value
N_GRID = np.unique(np.round(np.logspace(np.log10(25), np.log10(50_000), 14)).astype(int))
PI_GRID = np.logspace(np.log10(0.03), np.log10(3000.0), 21)
CLAMP_SWEEP_PI = np.logspace(-1, 4, 41)                 # fine sweep used to locate thresholds
CLAMP_SWEEP_N = [450, 15_000]

TRUE_BANDS = {"OFF": 7, "ON": 2}   # what the band counter returns on the noise-free screens


# =================================================================================
# 1. PHYSICS: stochastic double-slit screen (unchanged from the pasted script)
# =================================================================================
def get_quantum_distributions():
    """1D screen densities: unobserved (wave fringes) and observed (two particle bands)."""
    slit_sep, sigma_particle = 1.15, 0.45
    p1 = torch.exp(-0.5 * ((X + slit_sep) / sigma_particle) ** 2)
    p2 = torch.exp(-0.5 * ((X - slit_sep) / sigma_particle) ** 2)
    p_particle = (p1 + p2) / (p1 + p2).sum()

    envelope = torch.exp(-0.5 * (X / 1.85) ** 2)
    p_wave = envelope * torch.cos(K_FRINGE * X) ** 2 + 1e-4
    p_wave = p_wave / p_wave.sum()
    return p_wave, p_particle


_PSF = torch.tensor([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]], device=device).view(1, 1, 3, 3) / 16.0


def _finish_screen(counts):
    """Retinal point-spread blur + per-image peak normalisation."""
    screens = F.conv2d(counts, _PSF, padding=1)
    return screens / (screens.amax(dim=(2, 3), keepdim=True) + 1e-6)


def sample_photon_screen(prob_1d, n_photons, batch_size):
    """Monte Carlo: N discrete photon hits on a 2D screen, one screen per trial."""
    y_env = torch.exp(-0.5 * (X / 1.4) ** 2)
    prob_2d = torch.outer(y_env, prob_1d).flatten()
    prob_2d = prob_2d / prob_2d.sum()
    hits = torch.multinomial(prob_2d.unsqueeze(0).expand(batch_size, -1), int(n_photons), replacement=True)
    screens = torch.zeros((batch_size, GRID * GRID), device=device)
    screens.scatter_add_(1, hits, torch.ones_like(hits, dtype=torch.float32))
    return _finish_screen(screens.view(batch_size, 1, GRID, GRID))


# =================================================================================
# 2. BLINDING (tweak 1)
# =================================================================================
@dataclass(frozen=True)
class BlindedTrial:
    """Everything the observer is allowed to see."""
    trial_id: str
    retina: torch.Tensor   # [1, 1, H, W]
    briefing: str          # what the observer is TOLD about the detector
    n_photons: int


class DoubleBlindTrialController:
    """
    Holds the ground truth. Upgrades over the pasted controller:
      * trial order is shuffled, so position in the session no longer reveals the condition
        (the pasted version always ran A, B, C, D in that order)
      * the assignment is committed before the run: one HMAC per trial plus a root hash
        per session (the pasted version computed an HMAC and never checked it)
      * a readout has to be locked (hashed) before its trial can be unblinded
      * unblinding re-verifies both the HMAC and the locked readout; audit() re-checks all
    """

    def __init__(self, p_wave, p_particle):
        self._key = secrets.token_bytes(32)
        self._vault = {}      # trial_id -> (session, label, hw_state, signature)
        self._locks = {}      # trial_id -> sha256 of the locked readout
        self._revealed = set()
        self._violations = 0
        self.commitments = {}  # session -> root hash, published before the session runs
        self.p_wave, self.p_particle = p_wave, p_particle

    def _sign(self, trial_id, label, hw_state):
        return hmac.new(self._key, f"{trial_id}:{label}:{hw_state}".encode(), hashlib.sha256).hexdigest()

    @staticmethod
    def _digest(readout):
        return hashlib.sha256(json.dumps(readout, sort_keys=True).encode()).hexdigest()

    def _root(self, session):
        sigs = sorted(sig for (s, _, _, sig) in self._vault.values() if s == session)
        return hashlib.sha256("".join(sigs).encode()).hexdigest()

    def open_session(self, session, n_photons, trials_per_condition):
        plan = [label for label in CONDITIONS for _ in range(trials_per_condition)]
        plan = [plan[i] for i in torch.randperm(len(plan)).tolist()]          # shuffled order
        n_on = sum(CONDITIONS[label][0] == "ON" for label in plan)
        pools = {"ON": sample_photon_screen(self.p_particle, n_photons, n_on),
                 "OFF": sample_photon_screen(self.p_wave, n_photons, len(plan) - n_on)}
        cursor = {"ON": 0, "OFF": 0}
        trials = []
        for label in plan:
            hw_state, briefing = CONDITIONS[label]
            trial_id = secrets.token_hex(8)
            self._vault[trial_id] = (session, label, hw_state, self._sign(trial_id, label, hw_state))
            i = cursor[hw_state]
            cursor[hw_state] += 1
            trials.append(BlindedTrial(trial_id, pools[hw_state][i:i + 1], briefing, n_photons))
        self.commitments[session] = self._root(session)
        return trials

    def lock_readout(self, trial_id, readout):
        if trial_id in self._revealed or trial_id in self._locks:
            self._violations += 1
            raise RuntimeError("readout must be locked exactly once, before unblinding")
        self._locks[trial_id] = self._digest(readout)

    def unblind(self, trial_id, readout):
        if trial_id not in self._locks:
            self._violations += 1
            raise PermissionError("cannot unblind a trial before its readout is locked")
        if self._locks[trial_id] != self._digest(readout):
            self._violations += 1
            raise ValueError("readout was changed after it was locked")
        _, label, hw_state, sig = self._vault[trial_id]
        if not hmac.compare_digest(sig, self._sign(trial_id, label, hw_state)):
            self._violations += 1
            raise ValueError("vault record failed its HMAC check")
        self._revealed.add(trial_id)
        return label, hw_state

    def audit(self):
        return {
            "trials": len(self._vault),
            "all_readouts_locked_before_unblinding": set(self._locks) == set(self._vault) == self._revealed,
            "all_hmacs_verify": all(hmac.compare_digest(sig, self._sign(tid, label, hw))
                                    for tid, (_, label, hw, sig) in self._vault.items()),
            "all_commitment_roots_match": all(self._root(s) == root for s, root in self.commitments.items()),
            "protocol_violations": self._violations,
            "commitment_roots": {str(s): root for s, root in self.commitments.items()},
        }


# =================================================================================
# 3. VISUAL DIETS AND CORTEX MODELS (tweaks 2 and 5)
# =================================================================================
def sample_objects(batch_size):
    """The pasted 'macro-world' diet: 1 or 2 localized Gaussian blobs, never fringes."""
    xs, ys = X.view(1, 1, 1, GRID), X.view(1, 1, GRID, 1)
    u = lambda lo, hi: torch.empty(batch_size, 1, 1, 1, device=device).uniform_(lo, hi)
    sep, sx2, sy2 = u(0.85, 1.55), u(0.38, 0.63), u(1.1, 1.6)
    two = torch.exp(-0.5 * (((xs + sep) / sx2) ** 2 + (ys / sy2) ** 2)) \
        + torch.exp(-0.5 * (((xs - sep) / sx2) ** 2 + (ys / sy2) ** 2))
    cx, sx1, sy1 = u(-1.0, 1.0), u(0.5, 1.0), u(1.0, 1.6)
    one = torch.exp(-0.5 * (((xs - cx) / sx1) ** 2 + (ys / sy1) ** 2))
    imgs = torch.where(u(0, 1) < 0.7, two, one)
    return imgs / (imgs.amax(dim=(2, 3), keepdim=True) + 1e-6)


def sample_fringes(batch_size):
    """Control diet: interference-like gratings with random spacing, phase and envelope."""
    xs, ys = X.view(1, 1, 1, GRID), X.view(1, 1, GRID, 1)
    u = lambda lo, hi: torch.empty(batch_size, 1, 1, 1, device=device).uniform_(lo, hi)
    k, phi, sx, sy = u(3.0, 5.5), u(0.0, math.pi), u(1.3, 2.4), u(1.0, 1.8)
    imgs = torch.exp(-0.5 * ((xs / sx) ** 2 + (ys / sy) ** 2)) * torch.cos(k * xs + phi) ** 2
    return imgs / (imgs.amax(dim=(2, 3), keepdim=True) + 1e-6)


def sample_diet(diet, batch_size):
    if diet == "objects":
        return sample_objects(batch_size)
    if diet == "objects+waves":
        pick = torch.rand(batch_size, 1, 1, 1, device=device) < 0.5
        return torch.where(pick, sample_fringes(batch_size), sample_objects(batch_size))
    raise ValueError(diet)


def render_dense(clean):
    """Pasted training noise: Poisson(8*img + 0.15), i.e. thousands of photons per image."""
    noisy = torch.poisson(clean * 8.0 + 0.15)
    return noisy / (noisy.amax(dim=(2, 3), keepdim=True) + 1e-6)


def render_photon_limited(clean, n_lo=25, n_hi=50_000):
    """Poisson training image with log-uniform expected hits. Test sessions instead fix the hit count."""
    log_n = torch.empty(clean.shape[0], 1, 1, 1, device=device).uniform_(math.log(n_lo), math.log(n_hi))
    p = clean / clean.sum(dim=(2, 3), keepdim=True)
    return _finish_screen(torch.poisson(p * log_n.exp()))


def render(noise, clean):
    return render_dense(clean) if noise == "dense" else render_photon_limited(clean)


def make_decoder(latent_dim):
    """The pasted decoder, verbatim: 4x4 seed map, two smooth upsamplings, two 5x5 convs."""
    return nn.Sequential(
        nn.Linear(latent_dim, 32 * 16), nn.GELU(),
        nn.Unflatten(1, (32, 4, 4)),
        nn.Upsample(scale_factor=8, mode="bilinear", align_corners=False),
        nn.Conv2d(32, 16, 5, padding=2), nn.GELU(),
        nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
        nn.Conv2d(16, 1, 5, padding=2), nn.Sigmoid(),
    )


class MacroObjectGenerativeCortex(nn.Module):
    """The pasted cortex, verbatim (latent size is the knob)."""

    def __init__(self, latent_dim=8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv2d(16, 32, 5, stride=2, padding=2), nn.GELU(),
            nn.AdaptiveAvgPool2d(4), nn.Flatten(),
            nn.Linear(32 * 16, latent_dim),
        )
        self.decoder = make_decoder(latent_dim)

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z


class HiResGenerativeCortex(nn.Module):
    """
    Capacity control: a retinotopic 16x16 code and a sub-pixel decoder, so the generative
    path CAN draw fine stripes. Whether it does is then down to its visual diet.
    """

    def __init__(self, code_channels=8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv2d(32, 64, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(64, code_channels, 1),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(code_channels, 64, 3, padding=1), nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.GELU(),
            nn.Conv2d(64, 64, 1), nn.PixelShuffle(8), nn.Sigmoid(),
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z


# ---- CORnet-S (Kubilius et al. 2019), re-declared here so only tensors are loaded ----
# Adapted on 2026-12-17 from cornet/cornet_s.py in https://github.com/dicarlolab/CORnet,
# which is licensed GPL-3.0. Changes: the forward pass is condensed, the two helper classes
# are renamed, and the weight-initialization loop is left out because the published weights
# are always loaded.
class _Identity(nn.Module):
    def forward(self, x):
        return x


class _Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)


class CORblock_S(nn.Module):
    scale = 4

    def __init__(self, in_channels, out_channels, times=1):
        super().__init__()
        self.times = times
        self.conv_input = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.skip = nn.Conv2d(out_channels, out_channels, kernel_size=1, stride=2, bias=False)
        self.norm_skip = nn.BatchNorm2d(out_channels)
        self.conv1 = nn.Conv2d(out_channels, out_channels * self.scale, kernel_size=1, bias=False)
        self.nonlin1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels * self.scale, out_channels * self.scale,
                               kernel_size=3, stride=2, padding=1, bias=False)
        self.nonlin2 = nn.ReLU(inplace=True)
        self.conv3 = nn.Conv2d(out_channels * self.scale, out_channels, kernel_size=1, bias=False)
        self.nonlin3 = nn.ReLU(inplace=True)
        self.output = _Identity()
        for t in range(self.times):
            setattr(self, f"norm1_{t}", nn.BatchNorm2d(out_channels * self.scale))
            setattr(self, f"norm2_{t}", nn.BatchNorm2d(out_channels * self.scale))
            setattr(self, f"norm3_{t}", nn.BatchNorm2d(out_channels))

    def forward(self, inp):
        x = self.conv_input(inp)
        for t in range(self.times):
            if t == 0:
                skip = self.norm_skip(self.skip(x))
                self.conv2.stride = (2, 2)
            else:
                skip = x
                self.conv2.stride = (1, 1)
            x = self.nonlin1(getattr(self, f"norm1_{t}")(self.conv1(x)))
            x = self.nonlin2(getattr(self, f"norm2_{t}")(self.conv2(x)))
            x = getattr(self, f"norm3_{t}")(self.conv3(x))
            x = self.nonlin3(x + skip)
        return self.output(x)


def build_cornet_s():
    return nn.Sequential(OrderedDict([
        ("V1", nn.Sequential(OrderedDict([
            ("conv1", nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)),
            ("norm1", nn.BatchNorm2d(64)),
            ("nonlin1", nn.ReLU(inplace=True)),
            ("pool", nn.MaxPool2d(kernel_size=3, stride=2, padding=1)),
            ("conv2", nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False)),
            ("norm2", nn.BatchNorm2d(64)),
            ("nonlin2", nn.ReLU(inplace=True)),
            ("output", _Identity()),
        ]))),
        ("V2", CORblock_S(64, 128, times=2)),
        ("V4", CORblock_S(128, 256, times=4)),
        ("IT", CORblock_S(256, 512, times=2)),
        ("decoder", nn.Sequential(OrderedDict([
            ("avgpool", nn.AdaptiveAvgPool2d(1)),
            ("flatten", _Flatten()),
            ("linear", nn.Linear(512, 1000)),
            ("output", _Identity()),
        ]))),
    ]))


def _safe_numpy_scalar(dtype, data):
    """
    Guarded stand-in for numpy.core.multiarray.scalar. The published checkpoint stores a few
    bookkeeping numbers as numpy scalars; this rebuilds plain numbers only and refuses
    anything else (the real function would unpickle arbitrary bytes for object dtypes).
    """
    if not isinstance(dtype, np.dtype) or dtype.kind not in "biuf":
        raise ValueError(f"refusing to rebuild a numpy scalar of dtype {dtype!r}")
    return np.frombuffer(data, dtype=dtype, count=1)[0].item()


def load_cornet_s(weights_path=CORNET_WEIGHTS):
    """
    Loads the published ImageNet weights with torch's restricted unpickler
    (weights_only=True): tensors and plain numbers only, no pickled code is executed.
    """
    allow = [(_safe_numpy_scalar, "numpy.core.multiarray.scalar"), np.dtype,
             np.dtypes.Float64DType, np.dtypes.Float32DType, np.dtypes.Int64DType]
    with torch.serialization.safe_globals(allow), warnings.catch_warnings():
        warnings.simplefilter("ignore")      # numpy deprecation chatter from the 2019 pickle
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
    state = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model = build_cornet_s()
    model.load_state_dict(state, strict=True)   # strict: any architecture mismatch raises
    return model.eval()


class _UnitNorm(nn.Module):
    """
    Centre each feature vector and scale it to unit length. Without this the 4,096 raw V4
    features make every Adam step on the read-out ~60x larger than for the scratch encoder,
    and the decoder collapses to an all-black output within the first few steps.
    """

    def forward(self, x):
        x = x - x.mean(dim=1, keepdim=True)
        return x / (x.norm(dim=1, keepdim=True) + 1e-6)


class CORnetSCortex(nn.Module):
    """
    Frozen ImageNet-pretrained CORnet-S V1 -> V2 -> V4 as the bottom-up hierarchy
    ("naturalistic" features), feeding the same pooled latent bottleneck and the same
    decoder as the pasted cortex. Only the latent read-out and decoder are trained.
    The screen is shown at its native 128 px (the network is convolutional; the 12.5 px
    fringe period sits inside the pass-band of its 7x7 V1 filters).
    """

    def __init__(self, backbone, latent_dim=8, input_px=GRID):
        super().__init__()
        self.backbone = nn.Sequential(OrderedDict([("V1", backbone.V1), ("V2", backbone.V2), ("V4", backbone.V4)]))
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()
        self.input_px = input_px
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(4), nn.Flatten(), _UnitNorm(),
                                  nn.Linear(256 * 16, latent_dim))
        self.decoder = make_decoder(latent_dim)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()          # keep the pretrained BatchNorm statistics frozen
        return self

    @torch.no_grad()
    def features(self, x):
        x = x.expand(-1, 3, -1, -1)
        if x.shape[-1] != self.input_px:
            x = F.interpolate(x, size=(self.input_px, self.input_px), mode="bilinear", align_corners=False)
        return self.backbone((x - self.mean) / self.std)

    def forward(self, x):
        z = self.head(self.features(x))
        return self.decoder(z), z


# ---------------------------------------------------------------------------------
# Experimental arms
# ---------------------------------------------------------------------------------
@dataclass(frozen=True)
class Arm:
    name: str
    arch: str = "orig"       # orig | hires | cornet
    latent: int = 8
    diet: str = "objects"    # objects | objects+waves
    noise: str = "dense"     # dense (as pasted) | photon (photon-limited, matched to test)
    steps: int = 250
    note: str = ""


ARMS = [
    Arm("baseline_z8", note="pasted cortex, unchanged"),
    Arm("latent_z2", latent=2, note="latent sweep"),
    Arm("latent_z32", latent=32, note="latent sweep"),
    Arm("latent_z128", latent=128, note="latent sweep"),
    Arm("wavediet_z8", diet="objects+waves", steps=1000, note="pasted cortex, fringes added to diet"),
    Arm("photon_z8", noise="photon", steps=1000, note="pasted cortex, photon-limited training"),
    Arm("photon_z8_wavediet", noise="photon", diet="objects+waves", steps=1000,
        note="pasted cortex, photon-limited training, fringes in diet"),
    Arm("hires_objects", arch="hires", noise="photon", steps=1000, note="fringe-capable cortex, objects only"),
    Arm("hires_wavediet", arch="hires", noise="photon", diet="objects+waves", steps=1000,
        note="fringe-capable cortex, fringes in diet"),
    Arm("cornet_z8", arch="cornet", note="pretrained CORnet-S V1-V4 encoder, as-pasted training"),
    Arm("cornet_z8_photon", arch="cornet", noise="photon", steps=1000,
        note="pretrained CORnet-S V1-V4 encoder, photon-limited training"),
]
ARM_BY_NAME = {a.name: a for a in ARMS}


def build_cortex(arm):
    if arm.arch == "orig":
        return MacroObjectGenerativeCortex(arm.latent).to(device)
    if arm.arch == "hires":
        return HiResGenerativeCortex().to(device)
    if arm.arch == "cornet":
        return CORnetSCortex(load_cornet_s(), arm.latent).to(device)
    raise ValueError(arm.arch)


def train_cortex(cortex, arm, log_every=50):
    params = [p for p in cortex.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=3e-3)
    cortex.train()
    bank = None
    if arm.arch == "cornet":
        # The backbone is frozen, so its features are extracted once (250 batches = the
        # 16,000 images the pasted schedule sees) and reused if training runs longer.
        t0 = time.time()
        bank = []
        for _ in range(min(arm.steps, 250)):
            clean = sample_diet(arm.diet, 64)
            bank.append((F.adaptive_avg_pool2d(cortex.features(render(arm.noise, clean)), 4), clean))
        print(f"    extracted V1-V4 features for {len(bank) * 64:,} training images "
              f"in {time.time() - t0:.0f}s", flush=True)
    history = []
    for step in range(arm.steps):
        if bank is None:
            clean = sample_diet(arm.diet, 64)
            recon, _ = cortex(render(arm.noise, clean))
        else:
            if step % len(bank) == 0:
                order = torch.randperm(len(bank)).tolist()
            feats, clean = bank[order[step % len(bank)]]
            recon = cortex.decoder(cortex.head(feats))
        loss = F.mse_loss(recon, clean)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % log_every == 0 or step == arm.steps - 1:
            history.append((step, loss.item()))
            print(f"    step {step:4d}  loss {loss.item():.5f}", flush=True)
    cortex.eval()
    return history


# =================================================================================
# 4. PERCEPTION: predictive-coding inference and readouts
# =================================================================================
_REF_NUMEL = 16 * GRID * GRID   # the pasted script averaged its loss over a 16-trial batch;
#                                 keeping that normalisation gives Adam identical gradients


def sensory_precision(n_photons):
    return (n_photons / 600.0) ** 0.75


@torch.no_grad()
def top_down(cortex, retina, chunk=50):
    cortex.eval()
    return torch.cat([cortex(retina[i:i + chunk])[0] for i in range(0, retina.shape[0], chunk)])


def predictive_coding_perceive_reference(retina, prediction, pi_top, n_photons, steps=35, lr=0.06):
    """
    The pasted inference loop, generalised only so pi_top can be a tensor: minimise
        F = pi_sensory * |v - retina|^2 + pi_top * |v - prediction|^2
    with torch.optim.Adam (35 steps, lr 0.06) and a clamp to [0, 1] after every step.
    Kept as the reference; the experiments use the faster bit-identical version below.
    """
    pi_s = sensory_precision(n_photons)
    pi_top = torch.as_tensor(pi_top, dtype=torch.float32, device=device)
    shape = torch.broadcast_shapes(pi_top.shape, retina.shape)
    v = retina.expand(shape).clone().requires_grad_(True)
    opt = torch.optim.Adam([v], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        free_energy = (pi_s * (v - retina) ** 2 + pi_top * (v - prediction) ** 2).sum() / _REF_NUMEL
        free_energy.backward()
        opt.step()
        with torch.no_grad():
            v.clamp_(0.0, 1.0)
    v = v.detach()
    fe = (pi_s * (v - retina) ** 2 + pi_top * (v - prediction) ** 2).mean(dim=(-1, -2, -3))
    return v, fe


@torch.no_grad()
def _adam_chunk(r, t, pi_top, pi_s, steps, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    """
    One cache-sized chunk of the loop above with the gradient written out by hand and
    Adam's update done in place. Same operations in the same order as torch.optim.Adam,
    so the result is bit-identical; it just avoids autograd and stays inside the CPU cache.
    """
    v = r.clone()
    m, s = torch.zeros_like(v), torch.zeros_like(v)
    g, tmp = torch.empty_like(v), torch.empty_like(v)
    for step in range(1, steps + 1):
        torch.sub(v, r, out=g)
        g.mul_(pi_s)
        torch.sub(v, t, out=tmp)
        tmp.mul_(pi_top)
        g.add_(tmp).mul_(2.0 / _REF_NUMEL)
        m.lerp_(g, 1 - beta1)
        s.mul_(beta2).addcmul_(g, g, value=1 - beta2)
        torch.sqrt(s, out=tmp)
        tmp.div_((1 - beta2 ** step) ** 0.5).add_(eps)
        v.addcdiv_(m, tmp, value=-lr / (1 - beta1 ** step))
        v.clamp_(0.0, 1.0)
    return v


@torch.no_grad()
def predictive_coding_perceive(retina, prediction, pi_top, n_photons, steps=35, lr=0.06, chunk=4):
    """
    Percepts for a batch of trials. retina, prediction: [B, 1, H, W].
      pi_top of shape [B]  -> one prior per trial       -> percepts [B, 1, H, W]
      pi_top of shape [P, 1] -> every prior x every trial -> percepts [P, B, 1, H, W]
    Returns (percepts, per-trial free energy).
    """
    pi_s = sensory_precision(n_photons)
    pi_top = torch.as_tensor(pi_top, dtype=torch.float32, device=device)
    grid = pi_top.dim() == 2
    b = retina.shape[0]
    r, t = retina.reshape(b, -1), prediction.reshape(b, -1)
    out = torch.empty((pi_top.shape[0], b, r.shape[1]) if grid else (b, r.shape[1]), device=device)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)              # tiny cache-resident chunks: threading only adds overhead
    try:
        for i in range(0, b, chunk):
            rc, tc = r[i:i + chunk].contiguous(), t[i:i + chunk].contiguous()
            if grid:
                for p in range(pi_top.shape[0]):
                    out[p, i:i + chunk] = _adam_chunk(rc, tc, pi_top[p], pi_s, steps, lr)
            else:
                out[i:i + chunk] = _adam_chunk(rc, tc, pi_top[i:i + chunk].view(-1, 1), pi_s, steps, lr)
    finally:
        torch.set_num_threads(threads)
    pi = pi_top.view(-1, 1, 1) if grid else pi_top.view(-1, 1)
    fe = (pi_s * (out - r) ** 2 + pi * (out - t) ** 2).mean(dim=-1)
    return out.reshape(out.shape[:-1] + retina.shape[1:]), fe


def closed_form_percept(retina, prediction, pi_top, n_photons):
    """F is quadratic, so its exact minimum is the precision-weighted average."""
    pi_s = sensory_precision(n_photons)
    return (pi_s * retina + pi_top * prediction) / (pi_s + pi_top)


def _profile(v):
    """Mean horizontal profile through the central rows: [..., 1, H, W] -> [..., W]."""
    return v[..., 0, 32:96, :].mean(dim=-2)


_GX = torch.linspace(-2, 2, 9, device=device)
_SMOOTH = (torch.exp(-0.5 * _GX ** 2) / torch.exp(-0.5 * _GX ** 2).sum()).view(1, 1, 9)


def count_bands(v):
    """The pasted psychophysical readout (count of distinct bright bands), vectorised."""
    prof = _profile(v)
    flat = prof.reshape(-1, 1, GRID)
    s = F.conv1d(flat, _SMOOTH, padding=4).squeeze(1)
    s = s / (s.amax(dim=1, keepdim=True) + 1e-6)
    window_max = F.max_pool1d(s.unsqueeze(1), 7, stride=1, padding=3).squeeze(1)
    c = s[:, 3:GRID - 3]
    peaks = (c > 0.25) & (c == window_max[:, 3:GRID - 3]) \
        & (c > s[:, 0:GRID - 6] + 0.03) & (c > s[:, 6:GRID] + 0.03)
    return peaks.sum(dim=1).reshape(prof.shape[:-1])


_COS2K, _SIN2K = torch.cos(2 * K_FRINGE * X), torch.sin(2 * K_FRINGE * X)


def fringe_contrast(v):
    """
    Second readout: modulation depth of the percept at the true fringe spacing
    (2 * |Fourier amplitude at 2K| / mean). ~0.94 for the noise-free wave screen,
    ~0.01 for the noise-free particle screen; photon noise adds roughly 1.8 / sqrt(N).
    """
    prof = _profile(v)
    amp = torch.sqrt((prof * _COS2K).sum(-1) ** 2 + (prof * _SIN2K).sum(-1) ** 2)
    return 2 * amp / (prof.sum(-1) + 1e-8)


_GC = torch.arange(-18, 19, dtype=torch.float32, device=device)
_COARSE = (torch.exp(-0.5 * (_GC / 6.0) ** 2) / torch.exp(-0.5 * (_GC / 6.0) ** 2).sum()).view(1, 1, -1)


def count_lobes(v):
    """
    Third readout, the coarse shape: blur the percept until the fringes are gone (sigma = 6 px,
    about half a fringe period) and count the clumps that remain (peaks at least 0.25 of the
    maximum high, with prominence >= 0.10). Noise-free wave screen -> 1 broad envelope;
    noise-free particle screen -> 2. Unlike the pasted band counter it does not miss smooth,
    flat-topped blobs.
    """
    prof = _profile(v)
    s = F.conv1d(prof.reshape(-1, 1, GRID), _COARSE, padding=18).squeeze(1)
    s = (s / (s.amax(dim=1, keepdim=True) + 1e-6)).cpu().numpy()
    counts = [len(find_peaks(row, height=0.25, prominence=0.10)[0]) for row in s]
    return torch.tensor(counts, device=device).reshape(prof.shape[:-1])


FRINGE_THRESHOLD = 0.47   # half the fringe contrast of the noise-free wave screen (0.94)


def classify_percept(contrast, lobes):
    """
    What the percept looks like, from the two robust readouts:
      'fringes'    stripe modulation at least half that of the true wave screen
      'two_clumps' no such stripes, and exactly two coarse clumps (the particle look)
      'other'      neither (one blob, a smear, several lumps)
    """
    return np.where(contrast >= FRINGE_THRESHOLD, "fringes", np.where(lobes == 2, "two_clumps", "other"))


EXPECTED_CLASS = {"ON": "two_clumps", "OFF": "fringes", "OBSERVED": "two_clumps", "UNOBSERVED": "fringes"}


# =================================================================================
# 5. EXPERIMENTS
# =================================================================================
def _stats(a):
    a = np.asarray(a, dtype=float)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if a.size > 1 else 0.0,
            "sem": float(a.std(ddof=1) / math.sqrt(a.size)) if a.size > 1 else 0.0}


def run_blinded_session(cortex, controller, n_photons, trials_per_condition):
    """One randomised, blinded 2x2 session at a fixed photon count."""
    trials = controller.open_session(n_photons, n_photons, trials_per_condition)

    # ---- observer side: sees only retina + briefing + photon count --------------------
    retina = torch.cat([t.retina for t in trials])
    pi_top = torch.tensor([BRIEFING_PRECISION[t.briefing] for t in trials], device=device)
    prediction = top_down(cortex, retina)
    percept, fe = predictive_coding_perceive(retina, prediction, pi_top, n_photons)
    bands, contrast, lobes = count_bands(percept), fringe_contrast(percept), count_lobes(percept)
    readouts = [{"bands": int(bands[i]), "fringe_contrast": round(float(contrast[i]), 6),
                 "lobes": int(lobes[i]), "free_energy": round(float(fe[i]), 8)} for i in range(len(trials))]
    for t, r in zip(trials, readouts):
        controller.lock_readout(t.trial_id, r)

    # ---- auditor side: unblind only after every readout is locked ----------------------
    per_cond = {label: {"idx": []} for label in CONDITIONS}
    for i, (t, r) in enumerate(zip(trials, readouts)):
        label, _ = controller.unblind(t.trial_id, r)
        per_cond[label]["idx"].append(i)

    exact = closed_form_percept(retina, prediction, pi_top.view(-1, 1, 1, 1), n_photons)
    summary = {"closed_form_mean_abs_dev": float((percept - exact).abs().mean()), "conditions": {}}
    examples = {}
    for label, (hw_state, briefing) in CONDITIONS.items():
        idx = per_cond[label]["idx"]
        b, c, lo = bands[idx].cpu().numpy(), contrast[idx].cpu().numpy(), lobes[idx].cpu().numpy()
        cls = classify_percept(c, lo)
        summary["conditions"][label] = {
            "hardware": hw_state, "briefing": briefing, "n": len(idx),
            # the pasted band counter
            "bands": _stats(b), "counter_p_two": float((b == 2).mean()), "counter_p_fringes": float((b >= 4).mean()),
            "band_histogram": np.bincount(b, minlength=12)[:12].tolist(),
            # robust readouts
            "fringe_contrast": _stats(c), "lobes": _stats(lo),
            "p_fringes": float((cls == "fringes").mean()),
            "p_two_clumps": float((cls == "two_clumps").mean()),
            "p_other": float((cls == "other").mean()),
            "p_matches_hardware": float((cls == EXPECTED_CLASS[hw_state]).mean()),
            "p_matches_briefing": float((cls == EXPECTED_CLASS[briefing]).mean()),
            "free_energy": _stats(fe[idx].cpu().numpy()),
        }
        i0 = idx[0]
        examples[label] = np.stack([retina[i0, 0].cpu().numpy(), prediction[i0, 0].cpu().numpy(),
                                    percept[i0, 0].cpu().numpy()]).astype(np.float16)
        examples[label + "_readout"] = np.array([float(bands[i0]), float(lobes[i0]), float(contrast[i0])])
    return summary, examples


def _solve_many_priors(cortex, dist, n_photons, pis, trials):
    """Fresh screens from `dist`, then the percept under every prior precision in `pis`."""
    retina = sample_photon_screen(dist, n_photons, trials)
    prediction = top_down(cortex, retina)
    pi = torch.tensor(np.asarray(pis), dtype=torch.float32, device=device).view(-1, 1)
    v, fe = predictive_coding_perceive(retina, prediction, pi, n_photons)
    bands = count_bands(v).cpu().numpy()                    # [P, trials]
    contrast, lobes = fringe_contrast(v).cpu().numpy(), count_lobes(v).cpu().numpy()
    cls = classify_percept(contrast, lobes)
    return {"bands": bands.mean(1), "bands_sem": bands.std(1, ddof=1) / math.sqrt(trials),
            "counter_p_two": (bands == 2).mean(1), "contrast": contrast.mean(1), "lobes": lobes.mean(1),
            "p_fringes": (cls == "fringes").mean(1), "p_two_clumps": (cls == "two_clumps").mean(1),
            "free_energy": fe.cpu().numpy().mean(1)}


def run_clamp_table(cortex, dists, trials):
    """Tweak 3: the briefing prior pushed to 25 (the paste's value) and far beyond."""
    table = {}
    for n in PHOTON_REGIMES:
        for hw, dist in dists.items():
            r = _solve_many_priors(cortex, dist, n, CLAMP_PRECISIONS, trials)
            for k, pi in enumerate(CLAMP_PRECISIONS):
                table[f"N={n}|hw={hw}|pi_top={pi:g}"] = {m: float(r[m][k]) for m in r}
    return table


def run_clamp_sweep(cortex, dists, trials):
    return {f"{hw}_N{n}_{m}": vals
            for n in CLAMP_SWEEP_N for hw, dist in dists.items()
            for m, vals in _solve_many_priors(cortex, dist, n, CLAMP_SWEEP_PI, trials).items()}


def run_phase_diagram(cortex, dists, trials):
    """Tweak 4: N_photons x pi_top map for both hardware states."""
    metrics = ("bands", "contrast", "lobes", "p_fringes", "p_two_clumps", "free_energy")
    out = {f"{hw}_{m}": np.zeros((len(PI_GRID), len(N_GRID))) for hw in dists for m in metrics}
    for j, n in enumerate(N_GRID):
        for hw, dist in dists.items():
            r = _solve_many_priors(cortex, dist, int(n), PI_GRID, trials)
            for m in metrics:
                out[f"{hw}_{m}"][:, j] = r[m]
        print(f"    phase column N={int(n):6d} done", flush=True)
    return out


def cortex_diagnostics(cortex, arm, dists, trials=64):
    """What does this cortex 'expect'? Read out its own top-down prediction."""
    with torch.no_grad():
        held = {}
        for diet in ("objects", "fringes"):
            clean = sample_objects(256) if diet == "objects" else sample_fringes(256)
            held[f"heldout_mse_{diet}"] = float(F.mse_loss(top_down(cortex, render(arm.noise, clean)), clean))
    diag = dict(held)
    for n in PHOTON_REGIMES:
        for hw, dist in dists.items():
            pred = top_down(cortex, sample_photon_screen(dist, n, trials))
            diag[f"prediction_bands|N={n}|hw={hw}"] = float(count_bands(pred).float().mean())
            diag[f"prediction_contrast|N={n}|hw={hw}"] = float(fringe_contrast(pred).mean())
            diag[f"prediction_lobes|N={n}|hw={hw}"] = float(count_lobes(pred).float().mean())
            diag[f"prediction_p_two_clumps|N={n}|hw={hw}"] = float((count_lobes(pred) == 2).float().mean())
    return diag


def backbone_decoding(cortex, dists, n_train=128, n_test=128):
    """
    CORnet-S arms only: can the frozen V1-V4 hierarchy itself tell the two hardware states
    apart? Nearest-centroid decoder on pooled V4 features, trained and tested per photon count.
    """
    out = {}
    for n in PHOTON_REGIMES:
        feats = {}
        for hw, dist in dists.items():
            screens = sample_photon_screen(dist, n, n_train + n_test)
            feats[hw] = torch.cat([F.adaptive_avg_pool2d(cortex.features(screens[i:i + 64]), 4).flatten(1)
                                   for i in range(0, screens.shape[0], 64)])
        centroid = {hw: f[:n_train].mean(0) for hw, f in feats.items()}
        correct = 0
        for hw, f in feats.items():
            test = f[n_train:]
            says_wave = (test - centroid["wave"]).norm(dim=1) < (test - centroid["particle"]).norm(dim=1)
            correct += int((says_wave if hw == "wave" else ~says_wave).sum())
        out[f"v4_decoding_accuracy|N={n}"] = correct / (2 * n_test)
    return out


def backbone_fringe_decoding(cortex, p_wave):
    """
    Stricter control: the wave screen against a screen with the SAME envelope but no fringes,
    so the decoder cannot lean on overall shape - it has to pick up the stripes themselves.
    """
    p_smooth = torch.exp(-0.5 * (X / 1.85) ** 2)
    acc = backbone_decoding(cortex, {"wave": p_wave, "particle": p_smooth / p_smooth.sum()})
    return {k.replace("v4_decoding_accuracy", "v4_fringe_vs_smooth_accuracy"): v for k, v in acc.items()}


def cmd_run(args):
    arm = ARM_BY_NAME[args.arm]
    torch.set_num_threads(args.threads)
    seed = 42 if arm.name == "baseline_z8" else 1000 + zlib.crc32(arm.name.encode()) % 100_000
    seed += 7919 * args.replicate          # replicate k = same arm, different training/eval seed
    torch.manual_seed(seed)
    out = Path(args.out) / (arm.name if args.replicate == 0 else f"{arm.name}__rep{args.replicate}")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    steps = 20 if args.quick else arm.steps
    arm_run = Arm(**{**asdict(arm), "steps": steps})
    trials = 8 if args.quick else args.trials
    sweep_trials = 4 if args.quick else args.sweep_trials

    print(f"[{arm.name}] arch={arm.arch} latent={arm.latent} diet={arm.diet} noise={arm.noise} "
          f"steps={steps} seed={seed} threads={args.threads} device={device}", flush=True)
    cortex = build_cortex(arm_run)
    n_train = sum(p.numel() for p in cortex.parameters() if p.requires_grad)
    state_file = out / "cortex_state.pt"      # trained weights (the frozen backbone is not stored)
    if args.reuse and state_file.exists() and not args.quick:
        cortex.load_state_dict(torch.load(state_file, weights_only=True), strict=False)
        cortex.eval()
        history = json.loads((out / "train_history.json").read_text())
        print(f"  reusing trained cortex from {state_file.name}", flush=True)
    else:
        print(f"  training cortex ({n_train:,} trainable parameters)...", flush=True)
        history = train_cortex(cortex, arm_run)
        if not args.quick:
            torch.save({k: v for k, v in cortex.state_dict().items() if not k.startswith("backbone.")}, state_file)
            (out / "train_history.json").write_text(json.dumps(history))
    t_train = time.time() - t0
    torch.manual_seed(seed + 1)               # evaluation is reproducible with or without retraining

    p_wave, p_particle = get_quantum_distributions()
    dists = {"wave": p_wave, "particle": p_particle}
    diag = cortex_diagnostics(cortex, arm_run, dists)
    if arm.arch == "cornet":
        diag.update(backbone_decoding(cortex, dists))
        print("  " + "  ".join(f"{k}={v:.3f}" for k, v in diag.items() if k.startswith("v4_")), flush=True)

    print("  blinded 2x2 sessions...", flush=True)
    controller = DoubleBlindTrialController(p_wave, p_particle)
    sessions, arrays = {}, {}
    for n in PHOTON_REGIMES:
        summary, examples = run_blinded_session(cortex, controller, n, trials)
        sessions[str(n)] = summary
        for key, val in examples.items():
            arrays[f"example_N{n}_{key}"] = val
        for label, c in summary["conditions"].items():
            print(f"    N={n:6d} {label:<22} hw={c['hardware']:<3} told={c['briefing']:<10} "
                  f"counter={c['bands']['mean']:5.2f}+-{c['bands']['sem']:.2f} "
                  f"contrast={c['fringe_contrast']['mean']:.3f} lobes={c['lobes']['mean']:.2f} | "
                  f"fringes={c['p_fringes']:.2f} two-clumps={c['p_two_clumps']:.2f} other={c['p_other']:.2f}",
                  flush=True)
    audit = controller.audit()
    print(f"  blinding audit: {json.dumps({k: v for k, v in audit.items() if k != 'commitment_roots'})}", flush=True)

    clamp = {}
    if not args.sessions_only:
        print("  prior-clamp table...", flush=True)
        clamp = run_clamp_table(cortex, dists, trials)
        for key, row in clamp.items():
            if "hw=wave" in key:
                print(f"    {key:<34} counter={row['bands']:5.2f} contrast={row['contrast']:.3f} "
                      f"fringes={row['p_fringes']:.2f} two-clumps={row['p_two_clumps']:.2f}", flush=True)
        print("  prior-clamp fine sweep...", flush=True)
        for key, val in run_clamp_sweep(cortex, dists, sweep_trials).items():
            arrays[f"clampsweep_{key}"] = val
        print("  phase diagram...", flush=True)
        for key, val in run_phase_diagram(cortex, dists, sweep_trials).items():
            arrays[f"phase_{key}"] = val
        if arm.arch == "cornet":      # run last so every earlier stage keeps its random stream
            diag.update(backbone_fringe_decoding(cortex, p_wave))
            print("  " + "  ".join(f"{k}={v:.3f}" for k, v in diag.items() if k.startswith("v4_fringe")), flush=True)

    result = {"arm": asdict(arm), "seed": seed, "replicate": args.replicate,
              "sessions_only": bool(args.sessions_only), "quick": bool(args.quick), "trials_per_condition": trials,
              "sweep_trials": sweep_trials, "trainable_parameters": n_train, "train_history": history,
              "train_seconds": t_train, "total_seconds": time.time() - t0, "diagnostics": diag,
              "sessions": sessions, "blinding_audit": audit, "clamp_table": clamp,
              "grids": {"N": N_GRID.tolist(), "pi_top": PI_GRID.tolist(),
                        "clamp_sweep_pi": CLAMP_SWEEP_PI.tolist(), "clamp_sweep_N": CLAMP_SWEEP_N}}
    (out / "results.json").write_text(json.dumps(result, indent=1))
    np.savez_compressed(out / "arrays.npz", **arrays)
    print(f"[{arm.name}] done in {time.time() - t0:.0f}s (training {t_train:.0f}s)", flush=True)


def cmd_all(args):
    out = Path(args.out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    arms = [a for a in ARMS if not args.only or a.name in args.only]
    if not CORNET_WEIGHTS.exists():
        skipped = [a.name for a in arms if a.arch == "cornet"]
        arms = [a for a in arms if a.arch != "cornet"]
        if skipped:
            print(f"skipping {skipped}: {CORNET_WEIGHTS} not found (source: {CORNET_URL})", flush=True)
    pending, running, failed = [(a, r) for a in arms for r in args.replicates], [], []
    while pending or running:
        while pending and len(running) < args.jobs:
            arm, replicate = pending.pop(0)
            tag = arm.name if replicate == 0 else f"{arm.name}__rep{replicate}"
            log = open(out / "logs" / f"{tag}.log", "w")
            # -P: keep the script's folder and the cwd off sys.path (the weights are a download)
            # small networks train most efficiently on 1-2 threads; the big backbone gets more
            threads = args.threads * (4 if arm.arch == "cornet" else 2 if arm.steps > 250 else 1)
            cmd = [sys.executable, "-P", str(Path(__file__).resolve()), "run", "--arm", arm.name, "--out", str(out),
                   "--threads", str(threads), "--trials", str(args.trials),
                   "--sweep-trials", str(args.sweep_trials)] \
                + (["--quick"] if args.quick else []) + (["--reuse"] if args.reuse else []) \
                + ["--replicate", str(replicate)] + (["--sessions-only"] if args.sessions_only else [])
            running.append((tag, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log, time.time()))
            print(f"started  {tag}", flush=True)
        time.sleep(1.0)
        for item in list(running):
            tag, proc, log, started = item
            if proc.poll() is not None:
                running.remove(item)
                log.close()
                status = "finished" if proc.returncode == 0 else f"FAILED (exit {proc.returncode})"
                if proc.returncode != 0:
                    failed.append(tag)
                print(f"{status} {tag} in {time.time() - started:.0f}s", flush=True)
    print("all arms done" + (f"; failed: {failed}" if failed else ""), flush=True)
    return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("run", "all"):
        p = sub.add_parser(name)
        p.add_argument("--out", default=str(DEFAULT_OUT))
        p.add_argument("--threads", type=int, default=4 if name == "run" else 1,
                       help="CPU threads (run) / per-arm thread multiplier (all)")
        p.add_argument("--trials", type=int, default=100, help="trials per condition per photon regime")
        p.add_argument("--sweep-trials", type=int, default=48, help="trials per cell in the sweeps")
        p.add_argument("--quick", action="store_true", help="tiny smoke-test settings")
        p.add_argument("--reuse", action="store_true", help="reuse a saved trained cortex if present")
        p.add_argument("--sessions-only", action="store_true",
                       help="only train + run the blinded 2x2 sessions (used for seed replicates)")
        if name == "run":
            p.add_argument("--arm", required=True, choices=list(ARM_BY_NAME))
            p.add_argument("--replicate", type=int, default=0, help="0 = main run; k > 0 = another seed")
        else:
            p.add_argument("--jobs", type=int, default=11, help="arms to run at once")
            p.add_argument("--only", nargs="*", help="subset of arm names")
            p.add_argument("--replicates", type=int, nargs="*", default=[0],
                           help="replicate ids to run for each arm (0 = main run)")
    sub.add_parser("list")
    args = parser.parse_args()
    if args.cmd == "list":
        for a in ARMS:
            print(f"{a.name:<22} arch={a.arch:<7} latent={a.latent:<4} diet={a.diet:<14} "
                  f"noise={a.noise:<7} steps={a.steps:<5} {a.note}")
    elif args.cmd == "run":
        cmd_run(args)
    else:
        sys.exit(cmd_all(args))


if __name__ == "__main__":
    main()
