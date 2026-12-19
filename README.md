# Double-slit experiments in silico

Simulation code and saved results for two paper drafts about the double-slit experiment.

- **Wave Goodbye to Particles.** A model that contains only a quantized wave is scored on six
  benchmarks. Three other models enter the scorecard. A separate collapse simulation repeats
  the two fringe tests.
- **Double Slit: A Physics Problem or a Neuroscience Issue?** Simulated observers built on
  predictive coding are told what to expect and are then shown a screen that may contradict it.

Neither draft has been peer reviewed. The repository includes clean-room rerun checks plus
independent re-implementation, convergence, multi-seed and matched-envelope control scripts. It
also holds a held-out replication of Experiment 2, whose predictions were committed before its
networks were trained, and a check of how much the wave-suite verdicts depend on their pass marks.

## What the code shows

**The wave suite** (`waves_only.py`). A quantum wave with its detectors included, and with no
click rule, random number or particle position, passes 6 of 6 benchmarks. A classical wave and
a particles-only model pass 2 of 6 each. A pilot-wave model, which adds guided particles to the
wave, matches the quantum wave on the 5 benchmarks on which it was scored.

**The observers** (`double_slit_experiment.py`, `fair_test.py`). In Experiment 2, eight runs
trained with cues at least 99% reliable made 1,578 errors in 1,600 misleading trials at eight
hits. They made 134 errors in 1,600 uncued trials at the same hit count. At 15,000 hits, all
12 runs together made zero errors in 2,400 misleading trials. Training uses Poisson samples
with a varying expected count. The blinded test images have a fixed number of hits.

**The held-out replication** (`heldout_analysis.py`). Twelve predictions and the scoring code
were committed in `2e5fc66` before 25 new Experiment 2 networks were trained with seeds that had
never been run. 10 of 12 held. At eight hits, the 14 new networks trained with cues at least 99%
reliable followed 2,746 of 2,800 false cues (98.1%) and erred on 289 of 2,800 uncued trials; the
seven trained with 90% reliable cues followed 452 of 1,400 (32.3%). At 15,000 hits none of the
5,000 misleading trials in the 25 runs followed the cue. Networks trained with 99% reliable cues
followed false cues more often than an ideal observer with the same sensitivity and prior odds
(median gap +0.314); those trained with 90% reliable cues did so much less (median gap +0.101).
Two predictions failed narrowly: under H1 one network followed 169 of 200 false cues against a
registered 85% (170), and under B3 the median gap at 90% reliability was +0.101 against a
registered band of ±0.10. All scores are in `results_heldout/analysis.json`.

What it does not show:

- No person was tested. The ideal observer uses assumed detection efficiencies. Every observer here is simulated.
- The wave suite shows that particles are unnecessary for these benchmarks. It does not show
  that they are absent, and it does not derive the rule that weights outcomes by intensity.
- In the observer experiments the percept is a weighted average of screen and expectation by
  construction. The runs measure where the balance falls.

## What is here

| Path | Contents |
|---|---|
| `waves_only.py` | The wave suite: seven steps, each writing one summary file and one array file |
| `make_waves_figures.py` | Figures and scorecard for the wave suite |
| `double_slit_original.py` | The starting script for the observer experiments, unchanged except for one corrected syntax error |
| `double_slit_experiment.py` | Experiment 1: the starting design with blinding, eleven simulated cortices and added readouts |
| `fair_test.py` | Experiment 2: the briefing sets what the observer expects, and trust in it is learned. Also the ideal-observer calculation |
| `prepare_natural_images.py` | Turns the Imagenette archive into the photographs that Experiment 2's observers are trained on |
| `make_figures.py`, `make_fair_figures.py` | Figures and summary tables for Experiments 1 and 2. `make_figures.py` also holds the plotting style the other figure scripts share |
| `results_waves/`, `results/`, `results_fair/` | Saved results for the wave suite, Experiment 1 and Experiment 2: summaries (`.json`, `.csv`), arrays (`.npz`), trained networks (`.pt`), logs and figures |
| `verify_results.py` | Compares an archived tree with a clean rerun of the same revision |
| `independent_waves_check.py` | Independent wave re-implementation (`expm_multiply`, analytic partial trace), HOM/Mott convergence, and multi-seed pilot-wave and GRW checks |
| `independent_observer_check.py` | From-scratch ideal observer, exact closed-form vs. 35-step Adam audit, and matched-envelope physical lattice control |
| `results_independent/` | Saved JSON reports from the independent verification, convergence, multi-seed and matched-envelope checks |
| `preregistration/` | The twelve predictions for the held-out replication and the rules for scoring them, committed in `2e5fc66` before any held-out network was trained |
| `heldout_analysis.py` | Scores the registered predictions on the held-out runs and compares each network with an ideal observer of matched sensitivity |
| `results_heldout/` | The 25 held-out Experiment 2 runs with their logs, plus `analysis.json`, `run_metrics.csv` and two figures |
| `scorecard_margins.py` | For each wave-suite benchmark, the range of pass marks that leaves every verdict unchanged |
| `results_robustness/` | Output of `scorecard_margins.py` |

## Running it

Use a clean directory so that missing runs cannot be mistaken for saved results.
From the repository root, the commands below copy only the scripts and dependency list
at the checked-out revision. Keep the original checkout clean for comparison.

```bash
archive="$PWD"
rerun="$(mktemp -d)"
git archive HEAD -- '*.py' requirements.txt | tar -x -C "$rerun"
cd "$rerun"
python -m pip install -r requirements.txt
export CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg
```

The archive used Python 3.13.5, NumPy 2.4.4, SciPy 1.16.2, Matplotlib 3.10.8, PyTorch 2.11.0
and Pillow 12.2.0. The requirements file lists these versions in comments. Use the same
versions, CPU backend and thread counts for a close comparison. Wall times depend on
the machine and other workloads.

### Inputs

Two downloads are needed for the observer experiments. Neither is part of this repository.

- **CORnet-S weights**, about 408 MB, for the two CORnet arms of Experiment 1 and the two
  CORnet observers of Experiment 2. Save
  `https://s3.amazonaws.com/cornet-models/cornet_s-1d3f7974.pth` as
  `weights/cornet_s-1d3f7974.pth`. Without it, `double_slit_experiment.py all` skips the
  CORnet arms.
- **Imagenette**, the 160-pixel version (`imagenette2-160.tgz`, about 94 MB), from
  <https://github.com/fastai/imagenette>, for the photographs in Experiment 2. Then run:

```bash
python -I prepare_natural_images.py imagenette2-160.tgz data/imagenette_extracted data/natural_gray_160.npy
```

The following SHA-256 digests identify the inputs used in the rerun.

```text
1d3f7974a188f2c83c38a754af599133b21535421c96a542861c144f66e7e8b3  weights/cornet_s-1d3f7974.pth
64d0c4859f35a461889e0147755a999a48b49bf38a7e0f9bd27003f10db02fe5  imagenette2-160.tgz
8fa8256f471f586d82fd158baf068689cc8bc9ae76a3f6f161eaab23528fc65f  data/natural_gray_160.npy
```

### Wave suite

The wave suite needs neither download. All seven steps run on a CPU. Steps 2, 5 and 7
read the first step's output. The reference machine left the OpenMP, MKL and OpenBLAS
thread counts at their defaults for the wave suite. The script requests eight workers for
the parallel Fourier transforms. Limiting BLAS to one thread can change the last few
digits of an array without changing the figure or benchmark verdict.

```bash
python waves_only.py run
python make_waves_figures.py
```

The step 5 arrays named `typical_*` are legacy rounded expectations. Rounding the 80
bins separately changes the total. The figure now shows `100 * intensity_bins` for 100
detections. The Bell score uses the strict criterion S > 2.2. The marked-path criterion
also requires open-slit contrast of at least 0.5 for that model.

### Starting script and Experiment 1

The historical script writes a single illustration in its working directory. Its band
counter differs from the readout in Experiment 1. The reference illustration reproduced
byte for byte on this CPU with 12 PyTorch threads. With one thread, the mean band
count in the correctly cued, marked 80-hit condition was 0.81 instead of 0.75. These
counts come from the starting script and do not enter the primary results.

```bash
mkdir -p results/original
(cd results/original && OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 python ../../double_slit_original.py)
```

Run the eleven primary models, then the twelve additional seed runs. The launcher
multiplies `--threads` by four for CORnet-S, so `--threads 3` restores the original
12 threads per CORnet-S job. The other arms use one or two threads. Lower `--jobs`
to limit the number of simultaneous runs.

```bash
python double_slit_experiment.py all --jobs 4 --only \
  baseline_z8 latent_z2 latent_z32 latent_z128 wavediet_z8 photon_z8 \
  photon_z8_wavediet hires_objects hires_wavediet
python double_slit_experiment.py all --jobs 1 --threads 3 --only cornet_z8 cornet_z8_photon
python double_slit_experiment.py all --jobs 4 --sessions-only --replicates 1 2 \
  --only baseline_z8 latent_z2 latent_z32 latent_z128 photon_z8
python double_slit_experiment.py all --jobs 2 --sessions-only --replicates 3 4 --only baseline_z8
python make_figures.py
```

The 132 rows in `results/summary.csv` cover the 11 primary runs. The repeat directories
contain separate session summaries. The two sets account for 13,200 and 14,400
blinded trials, respectively.

### Experiment 2 and ideal observer

```bash
python fair_test.py all
python fair_test.py calibrate
python make_fair_figures.py
```

There are nine from-scratch runs, two CORnet-S readouts and one fixed template.
Each learned observer uses 1,500 updates. CORnet-S reuses 200 batches of frozen
features. The other learned models sample new batches. The 288 summary rows cover
28,800 blinded trials. Extra diagnostic sweeps are separate from those trials.

For either experiment, `--reuse` can rescore existing networks. Omit it for fresh training.

### Held-out replication of Experiment 2

The predictions and the scoring code were committed in `2e5fc66` before these networks were
trained. The runs reuse Experiment 2 unchanged, with seeds that had never been run: 3 to 9 for
each observer trained from scratch and 1 and 2 for each CORnet-S observer. Each run from
scratch used one thread and each CORnet-S run six, as `fair_test.py all` assigns them.

```bash
python fair_test.py all --only learned_r100 learned_r099 learned_r090 \
  --seeds 3 4 5 6 7 8 9 --out results_heldout --jobs 21
python fair_test.py all --only cornet_r100 cornet_r099 --seeds 1 2 --out results_heldout --jobs 4
python heldout_analysis.py
```

`python heldout_analysis.py --dry-run` applies the same scoring to the published runs only.

### Pass-mark margins for the wave suite

```bash
python scorecard_margins.py
```

This reads `results_waves/scorecard.csv` and needs no other input.

### Comparing the results

Run the comparison from the fresh directory after all the simulations and plots finish.

```bash
python verify_results.py "$archive" "$rerun" --report "$rerun/comparison"
```

For a quick test of the comparison and scoring rules, run `python -m unittest test_results`
in the checkout with saved results. This test needs no downloads.

The checker compares the two trees for missing or additional outputs, JSON values,
NumPy array contents, model tensors, CSV cells and figure pixels. It writes a SHA-256
inventory and a list of differences. The allowed numerical error for floating-point
wave results is `1e-12 + 1e-10 * abs(value)`. Observer values and tensors must match
exactly. Timing fields and progress logs are excluded. The checker requires fresh
commitment roots and successful built-in audit flags. The ephemeral blinding keys are
unavailable after the run, so it cannot independently authenticate the original trials.
The checker exits with a nonzero status for discrepancies outside these rules.

The papers refer to [the original archived calculations](https://github.com/danbroz/double-slit-in-silico/tree/3a3ae520d9e092f4b37f907445350233f109be8c).
The updated plots and scorecard have different labels or displayed precision. Compare
results generated with the same plotting revision on both sides.

On 19 December 2026 a third rerun of revision `41182fc`, from a fresh copy and following the
commands above, matched the archive in all 211 files: 176 byte for byte and 35 in every value
except elapsed times and blinding commitment roots. `independent_waves_check.py` reproduced all
271 values in its saved report and `independent_observer_check.py` all 288, including the
matched-envelope control (24,000 blinded trials, all audits passed). Only elapsed times differed.

### Independent verification, convergence and matched-envelope control

Two standalone scripts test robustness beyond same-code reproducibility. Neither imports
`waves_only.py`.

```bash
python independent_waves_check.py --archive results_waves --out results_independent/independent_waves.json
python independent_observer_check.py --rerun "$rerun" --out results_independent --jobs 10
```

Saved summaries live under `results_independent/`:

- **Wave suite (`independent_waves.json`)**: `expm_multiply` reproduces the Step 1 lattice
  distribution to `5.0e-15` max absolute difference vs. Chebyshev; analytic partial trace
  matches Step 2 to `1.1e-16`; HOM zero-delay coincidence converges from `0.00660` to `0.00684`
  at `2x` finer spacing and `4x` finer time step; Step 4 Mott track alignment (`98.66%`) and
  enhancement (`22.58x`) match to 7–8 digits at `dt = 0.05` and `n = 400`; across 10 independent
  seeds, pilot-wave two-quanta splits average `6.4 / 2,000` (normalized `0.0064`, matching the
  wave's `0.0066`), pilot-wave Bell scores average `2.824 ± 0.029`, GRW 80-pointer TV distances
  average `0.0208 ± 0.0027`, and a 5-seed plus `steps = 200` GRW size scan confirms agreement
  with the analytic reduction curve while isolating upward Rayleigh bias in `|mean_chi|` near
  zero contrast at `10,000` constituents.
- **Observer suite (`independent_observer.json`)**: a from-scratch ideal observer matches the
  archived KL divergence (`0.932 / 0.973` nats/hit) and Table 7 medians; replacing 35-step Adam
  with the exact closed-form minimum changes `79 / 13,200` (0.60%) primary Experiment 1 and
  `32 / 28,800` (0.11%) Experiment 2 classifications while leaving Experiment 2's misleading-cue
  totals identical (`1,578 / 1,600` at 8 hits, `0 / 2,400` at 15,000 hits); and the
  matched-envelope physical lattice control (10 observers, 24,000 blinded trials on Step 1/2
  unmarked fringes vs. marked smooth envelope) reduces per-hit evidence ~5–6× (`0.145 / 0.196`
  nats/hit), raising uncued errors at 8 hits to `35.4%` and misleading-cue errors across the six
  high-reliability runs to `1,200 / 1,200` (8 hits) and `1,182 / 1,200` (80 hits), while all
  10 runs still make `0 / 2,000` errors at 15,000 hits.

## Where the code came from

- `double_slit_original.py` was written by Google Gemini Carbon High, an AI system, in a
  conversation in Google's AI Mode.
- The remaining original code was written by Anthropic Claude Fable 5.2 Max, an AI system, working
  with the owner of this repository, who proposed the hypotheses and directed the work.
- OpenAI GPT-6.3 Astra Extra High added the results checker and revised the plotting,
  scoring and reproduction instructions.
- Google Gemini Neon Extra High reran all simulations cleanly from scratch, verified all
  211 outputs, added the independent wave and observer verification suites (alternative
  propagator, grid/time-step convergence, multi-seed checks, exact-vs.-Adam audit and
  matched-envelope physical-stimulus control), and fixed the template summary print grid in
  `make_fair_figures.py`.
- Anthropic Claude Opus 5.5 Max reran the complete pipeline from a fresh copy of revision
  `41182fc`, registered and ran the held-out replication of Experiment 2, and wrote
  `heldout_analysis.py`, `scorecard_margins.py`, the `--seeds` option in `fair_test.py` and
  their tests.
- The CORnet-S network definition in `double_slit_experiment.py` is adapted from
  [CORnet](https://github.com/dicarlolab/CORnet) (Kubilius et al., 2019), which is licensed
  GPL-3.0. A comment above it lists the changes.

## License

GPL-3.0. See [LICENSE](LICENSE).
