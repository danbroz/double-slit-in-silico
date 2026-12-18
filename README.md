# Double-slit experiments in silico

Simulation code and saved results for two paper drafts about the double-slit experiment.

- **Wave Goodbye to Particles.** A model that contains only a quantized wave is scored on six
  observations usually cited as evidence for particles, next to four rival models.
- **Double Slit: Not a Physics problem — a Neuroscience Issue.** Simulated observers built on
  predictive coding are told what to expect and are then shown a screen that may contradict it.

Neither draft has been peer reviewed, and the code has had no independent review.

## What the code shows

**The wave suite** (`waves_only.py`). A quantum wave with its detectors included, and with no
click rule, random number or particle position, passes 6 of 6 benchmarks. A classical wave and
a particles-only model pass 2 of 6 each. A pilot-wave model, which adds guided particles to the
wave, matches the quantum wave on the 5 benchmarks on which it was scored.

**The observers** (`double_slit_experiment.py`, `fair_test.py`). With 8 photons on the screen,
observers whose briefings had been wrong at most 1 time in 100 reported what they had been
told, against the screen, in 95.5% to 100% of trials. With 15,000 photons, none did so in
2,400 trials.

What it does not show:

- No person was tested. Every observer here is simulated.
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

## Running it

The saved results were produced with Python 3.13, NumPy 2.4, SciPy 1.16, Matplotlib 3.10,
PyTorch 2.11 and Pillow 12.

```bash
pip install -r requirements.txt
```

**Wave suite.** No graphics processor is needed. All seven steps took about three and a half
minutes on a desktop CPU.

```bash
python waves_only.py run
python make_waves_figures.py
```

**Experiment 1.**

```bash
python double_slit_experiment.py list
python double_slit_experiment.py all
python make_figures.py
```

**Experiment 2.** Each learned observer took about 40 minutes to train on the machine used,
with all of them running in parallel.

```bash
python fair_test.py list
python fair_test.py all
python fair_test.py calibrate
python make_fair_figures.py
```

Adding `--reuse` to either `all` command scores the saved networks again without retraining
them.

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

## Where the code came from

- `double_slit_original.py` was written by Google Gemini Carbon, an AI system, in a
  conversation in Google's AI Mode.
- The rest of the code was written by Anthropic Claude Fable 5.2 Max, an AI system, working
  with the owner of this repository, who proposed the hypotheses and directed the work.
- The CORnet-S network definition in `double_slit_experiment.py` is adapted from
  [CORnet](https://github.com/dicarlolab/CORnet) (Kubilius et al., 2019), which is licensed
  GPL-3.0. A comment above it lists the changes.

## License

GPL-3.0. See [LICENSE](LICENSE).
