# Original script from the pasted conversation, unchanged except for ONE fix:
# `def generate_blinded_ matrix` (a syntax error) -> `def generate_blinded_matrix`.
# Kept as a reference so the upgraded experiment can be compared against it.
import hashlib
import hmac
import secrets
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# =====================================================================
# 1. SETUP & HARDWARE CONFIGURATION
# =====================================================================
torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GRID_SIZE = 128
X_COORDS = torch.linspace(-4.0, 4.0, GRID_SIZE, device=device)


# =====================================================================
# 2. MODULE 1: STOCHASTIC QUANTUM DOUBLE-SLIT GENERATOR & BLINDING
# =====================================================================
def get_quantum_distributions():
    """Returns 1D probability densities for unobserved (Wave) vs observed (Particle)."""
    # Observed (Which-Path ON): Incoherent sum of two Gaussian particle bands
    slit_sep = 1.15
    sigma_particle = 0.45
    p1 = torch.exp(-0.5 * ((X_COORDS + slit_sep) / sigma_particle) ** 2)
    p2 = torch.exp(-0.5 * ((X_COORDS - slit_sep) / sigma_particle) ** 2)
    p_particle = (p1 + p2) / (p1 + p2).sum()

    # Unobserved (Which-Path OFF): Coherent cos^2 interference fringes inside diffraction envelope
    envelope = torch.exp(-0.5 * (X_COORDS / 1.85) ** 2)
    k_fringe = 4.0
    p_wave = envelope * (torch.cos(k_fringe * X_COORDS) ** 2) + 1e-4
    p_wave = p_wave / p_wave.sum()

    return p_wave, p_particle


def sample_photon_screen(prob_1d, n_photons, batch_size=16):
    """Monte Carlo samples N discrete photon hits onto a 2D retinal diffuser screen."""
    y_env = torch.exp(-0.5 * (X_COORDS / 1.4) ** 2)
    prob_2d = torch.outer(y_env, prob_1d).flatten()
    prob_2d = prob_2d / prob_2d.sum()

    hits = torch.multinomial(
        prob_2d.unsqueeze(0).expand(batch_size, -1), n_photons, replacement=True
    )
    screens = torch.zeros((batch_size, GRID_SIZE * GRID_SIZE), device=device)
    screens.scatter_add_(1, hits, torch.ones_like(hits, dtype=torch.float32))
    screens = screens.view(batch_size, 1, GRID_SIZE, GRID_SIZE)

    # Retinal point-spread smoothing + peak normalization
    psf = torch.tensor([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]], device=device).view(1, 1, 3, 3) / 16.0
    screens = F.conv2d(screens, psf, padding=1)
    return screens / (screens.amax(dim=(2, 3), keepdim=True) + 1e-6)


class DoubleBlindTrialController:
    """Cryptographically blinds ground-truth hardware states from the observer model."""
    def __init__(self, p_wave, p_particle):
        self._audit_key = secrets.token_bytes(32)
        self._vault = {}
        self.p_wave = p_wave
        self.p_particle = p_particle

    def generate_blinded_matrix(self, n_photons, batch_size=16):
        # True states & briefings remain sealed behind trial tokens until audit
        configs = [
            ("A_Matched_Observed",   "ON",  "OBSERVED"),
            ("B_Matched_Unobserved", "OFF", "UNOBSERVED"),
            ("C_Deceptive_Observed", "ON",  "UNOBSERVED"),  # Secretly particles, expects waves
            ("D_Deceptive_Wave",     "OFF", "OBSERVED"),    # Secretly waves, expects particles
        ]
        blinded_trials = []
        for label, hw_state, briefing_prior in configs:
            trial_id = secrets.token_hex(8)
            sig = hmac.new(self._audit_key, f"{trial_id}:{hw_state}".encode(), hashlib.sha256).hexdigest()
            self._vault[trial_id] = (label, hw_state, sig)

            dist = self.p_particle if hw_state == "ON" else self.p_wave
            sensory_tensor = sample_photon_screen(dist, n_photons, batch_size)
            # Notice: Observer only receives (trial_id, sensory_tensor, briefing_prior)
            blinded_trials.append((trial_id, sensory_tensor, briefing_prior))
        return blinded_trials

    def unblind_and_audit(self, trial_id):
        return self._vault[trial_id]


# =====================================================================
# 3. MODULE 2: MACRO-WORLD GENERATIVE VISUAL CORTEX (OBJECT PRIORS)
# =====================================================================
def sample_macro_world_objects(batch_size=64):
    """Generates classical localized objects (1 or 2 discrete blobs) — NEVER wave fringes."""
    xs = X_COORDS.view(1, 1, 1, GRID_SIZE)
    ys = X_COORDS.view(1, 1, GRID_SIZE, 1)
    imgs = torch.zeros((batch_size, 1, GRID_SIZE, GRID_SIZE), device=device)

    for b in range(batch_size):
        if torch.rand(1).item() < 0.7:
            sep = torch.rand(1, device=device) * 0.7 + 0.85
            sx = torch.rand(1, device=device) * 0.25 + 0.38
            sy = torch.rand(1, device=device) * 0.5 + 1.1
            b1 = torch.exp(-0.5 * (((xs + sep) / sx) ** 2 + (ys / sy) ** 2))
            b2 = torch.exp(-0.5 * (((xs - sep) / sx) ** 2 + (ys / sy) ** 2))
            imgs[b:b+1] = b1 + b2
        else:
            cx = (torch.rand(1, device=device) - 0.5) * 2.0
            sx = torch.rand(1, device=device) * 0.5 + 0.5
            sy = torch.rand(1, device=device) * 0.6 + 1.0
            imgs[b:b+1] = torch.exp(-0.5 * (((xs - cx) / sx) ** 2 + (ys / sy) ** 2))

    imgs = imgs / (imgs.amax(dim=(2, 3), keepdim=True) + 1e-6)
    noisy = torch.poisson(imgs * 8.0 + 0.15)
    noisy = noisy / (noisy.amax(dim=(2, 3), keepdim=True) + 1e-6)
    return noisy, imgs


class MacroObjectGenerativeCortex(nn.Module):
    """Hierarchical generative network trained exclusively on classical localized objects."""
    def __init__(self, latent_dim=8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv2d(16, 32, 5, stride=2, padding=2), nn.GELU(),
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            nn.Linear(32 * 16, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32 * 16), nn.GELU(),
            nn.Unflatten(1, (32, 4, 4)),
            nn.Upsample(scale_factor=8, mode="bilinear", align_corners=False),
            nn.Conv2d(32, 16, 5, padding=2), nn.GELU(),
            nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
            nn.Conv2d(16, 1, 5, padding=2), nn.Sigmoid()
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z


# =====================================================================
# 4. MODULE 3: PREDICTIVE-CODING INFERENCE (FREE-ENERGY MINIMIZATION)
# =====================================================================
def predictive_coding_perceive(cortex, raw_retina, briefing_prior, n_photons, steps=35):
    """
    Minimizes Variational Free Energy:
        F = pi_sensory * ||V1 - Retina||^2 + pi_top * ||V1 - TopDownObjectPrior||^2
    """
    cortex.eval()
    with torch.no_grad():
        top_down_prediction, _ = cortex(raw_retina)

    # Bottom-up sensory precision scales with photon signal-to-noise
    pi_sensory = (n_photons / 600.0) ** 0.75
    # Top-down precision depends on observer's cognitive expectation ("OBSERVED" vs "UNOBSERVED")
    pi_top = 2.20 if briefing_prior == "OBSERVED" else 0.12

    v1_percept = raw_retina.clone().detach().requires_grad_(True)
    optimizer = torch.optim.Adam([v1_percept], lr=0.06)

    for _ in range(steps):
        optimizer.zero_grad()
        prediction_error_bottom_up = pi_sensory * F.mse_loss(v1_percept, raw_retina)
        prediction_error_top_down  = pi_top * F.mse_loss(v1_percept, top_down_prediction)
        free_energy = prediction_error_bottom_up + prediction_error_top_down
        free_energy.backward()
        optimizer.step()
        with torch.no_grad():
            v1_percept.clamp_(0.0, 1.0)

    return v1_percept.detach(), free_energy.item()


def count_perceived_bands(v1_batch):
    """Psychophysical readout: counts distinct bright vertical bands in the V1 percept."""
    profile = v1_batch[:, :, 32:96, :].mean(dim=(1, 2))
    gx = torch.linspace(-2, 2, 9, device=device)
    kernel = (torch.exp(-0.5 * gx ** 2) / torch.exp(-0.5 * gx ** 2).sum()).view(1, 1, 9)
    smooth = F.conv1d(profile.unsqueeze(1), kernel, padding=4).squeeze(1)
    smooth = smooth / (smooth.amax(dim=1, keepdim=True) + 1e-6)

    counts = []
    for b in range(smooth.shape[0]):
        p = smooth[b]
        peaks = sum(
            1 for i in range(3, GRID_SIZE - 3)
            if p[i] > 0.25 and p[i] == p[i-3:i+4].max()
            and p[i] > p[i-3] + 0.03 and p[i] > p[i+3] + 0.03
        )
        counts.append(peaks)
    return sum(counts) / len(counts)


# =====================================================================
# 5. RUN PRE-TRAINING & 2x2 BLINDED EXPERIMENT ACROSS PHOTON REGIMES
# =====================================================================
if __name__ == "__main__":
    print(f"[*] Training Macro-World Visual Cortex on {device} (Discrete Objects Only)...")
    cortex = MacroObjectGenerativeCortex(latent_dim=8).to(device)
    train_opt = torch.optim.Adam(cortex.parameters(), lr=3e-3)

    for step in range(250):
        noisy_obj, clean_obj = sample_macro_world_objects(batch_size=64)
        recon, _ = cortex(noisy_obj)
        loss = F.mse_loss(recon, clean_obj)
        train_opt.zero_grad()
        loss.backward()
        train_opt.step()
    print(f"    Pre-training complete (Final Object MSE: {loss.item():.4f})\n")

    p_wave, p_particle = get_quantum_distributions()
    controller = DoubleBlindTrialController(p_wave, p_particle)

    photon_regimes = [80, 450, 15000]
    saved_visuals = {}

    print(f"{'Photons':>8} | {'Condition (Unblinded Post-Inference)':<25} | {'HW Truth':<8} | {'Prior':<10} | {'Perceived Bands':>15} | {'Free Energy':>11}")
    print("-" * 92)

    for n_ph in photon_regimes:
        blinded_batch = controller.generate_blinded_matrix(n_photons=n_ph, batch_size=16)
        saved_visuals[n_ph] = {}

        for trial_id, retina_input, briefing_prior in blinded_batch:
            # 1. Observer perceives while strictly blinded to ground truth
            v1_percept, fe = predictive_coding_perceive(cortex, retina_input, briefing_prior, n_ph)
            bands = count_perceived_bands(v1_percept)

            # 2. Auditor unblinds trial ID after neural readout is locked
            label, hw_truth, _ = controller.unblind_and_audit(trial_id)
            saved_visuals[n_ph][label] = (retina_input[0, 0].cpu(), v1_percept[0, 0].cpu(), bands)

            print(f"{n_ph:8d} | {label:<25} | {hw_truth:<8} | {briefing_prior:<10} | {bands:15.2f} | {fe:11.4f}")
        print("-" * 92)

    # Plot Condition D (Wave Truth + Particle Prior) across photon flux regimes
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    fig.suptitle("Condition D (Deceptive Wave: Hardware=OFF/Wave, Brain Expects=ON/Particles)", fontsize=13)
    for idx, n_ph in enumerate(photon_regimes):
        raw_img, v1_img, bands = saved_visuals[n_ph]["D_Deceptive_Wave"]
        axes[0, idx].imshow(raw_img, cmap="inferno")
        axes[0, idx].set_title(f"Raw Retinal Hits (N={n_ph})")
        axes[0, idx].axis("off")

        axes[1, idx].imshow(v1_img, cmap="inferno")
        axes[1, idx].set_title(f"V1 Percept ({bands:.1f} Perceived Bands)")
        axes[1, idx].axis("off")

    plt.tight_layout()
    plt.savefig("double_slit_2x2_percepts.png", dpi=150)
    print("\n[*] Saved perceptual phase-transition plot to 'double_slit_2x2_percepts.png'")
