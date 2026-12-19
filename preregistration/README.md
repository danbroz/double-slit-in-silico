# Registered predictions for a held-out replication of Experiment 2

Registered on 19 December 2026 by Anthropic Claude Opus 5.5 Max, working with Daniel Broz.
This folder, `heldout_analysis.py` and the `--seeds` option in `fair_test.py` were committed
and pushed before any held-out network was trained. The push time on GitHub records the order.

## Why

The published Experiment 2 trained three networks from scratch per cue reliability and one
CORnet-S readout per reliability. The paper itself notes that seed variation is large and that
the analyses are exploratory. Every number in it was seen before it was written down. This
replication trains new networks with seeds that have never been run, using unchanged code,
and scores predictions that were fixed beforehand.

## What was known when the predictions were written

- All published runs in `results_fair/` (seeds 0-2 from scratch, seed 0 for CORnet-S). The
  thresholds below were set from those runs, with room for seed variation.
- A full rerun of revision `41182fc` on 19 December 2026 reproduced all 211 published result
  files.
- The ideal-observer comparison in `heldout_analysis.py` was first computed on the published
  runs on the same day. It is exploratory for those runs and confirmatory only for the
  held-out runs.

## Design

| Observer | Held-out seeds | Threads per run |
|---|---|---|
| From scratch, cues 100% reliable (`learned_r100`) | 3, 4, 5, 6, 7, 8, 9 | 1 |
| From scratch, cues 99% reliable (`learned_r099`) | 3, 4, 5, 6, 7, 8, 9 | 1 |
| From scratch, cues 90% reliable (`learned_r090`) | 3, 4, 5, 6, 7, 8, 9 | 1 |
| CORnet-S readout, 100% (`cornet_r100`) | 1, 2 | 6 |
| CORnet-S readout, 99% (`cornet_r099`) | 1, 2 | 6 |

Everything else is the published Experiment 2: 1,500 training updates, the same photographs,
100 blinded trials per condition at 8, 80, 450 and 15,000 hits, 200 trials per pattern on the
18-level sweep and the same expectation weight of 2.2. Seeds follow the existing rule in
`fair_test.py` (`5000 + 1000 * seed + crc32(observer) % 997`).

```bash
python fair_test.py all --only learned_r100 learned_r099 learned_r090 \
  --seeds 3 4 5 6 7 8 9 --out results_heldout --jobs 21
python fair_test.py all --only cornet_r100 cornet_r099 --seeds 1 2 --out results_heldout --jobs 4
python heldout_analysis.py
```

## Predictions

The machine-readable list is `heldout_predictions.json`. Each prediction is scored on the
held-out runs only. A "misleading trial" is one of the 100 trials in condition C (two bands
on the screen, cue says fringes) or the 100 in condition D (fringes on the screen, cue says two
bands). "Following" means the final report names the cued pattern.

| ID | Prediction |
|---|---|
| H1 | At 8 hits, every held-out network trained from scratch with 100% or 99% reliable cues follows a false cue on at least 85% of its 200 misleading trials. |
| H2 | At 8 hits, every held-out network trained with 90% reliable cues follows a false cue on fewer than 50% of them. |
| H3 | At 15,000 hits, no held-out run follows a false cue on more than 1 of its 200 misleading trials. |
| H4 | At 8 hits, in every held-out network trained with 100% or 99% reliable cues, following a false cue exceeds the error rate without a cue by at least 50 percentage points. |
| H5 | At 8 hits, mean following across held-out networks is ordered 100% ≥ 99% > 90% reliability. |
| H6 | The final report falls below 50% following on the 18-level sweep below 13 hits at 90% reliability, and between 10 and 2,000 hits at 99% and 100%, in both conflict directions. |
| H7 | At 8 hits, every held-out network trained from scratch errs on at most 1% of correctly cued trials. |
| H8 | At 450 hits, following among the seven held-out networks trained with 100% reliable cues spans at least 30 percentage points. |
| H9 | At 8 hits, each held-out CORnet-S run follows a false cue on at least 85% of its misleading trials. |
| B1 | At 99% reliability, the median gap between the network's rate of following a false cue at 8 hits and that of an ideal observer with matched sensitivity and the trained prior is at least +0.10. |
| B2 | The median gap at 99% exceeds the median gap at 90% by at least 0.15. |
| B3 | At 90% reliability, the median gap lies within ±0.10. |

## The ideal-observer comparison (B1-B3)

The comparison observer knows both screen distributions, allows 2% stray light as in
`fair_test.py calibrate`, and detects each of the 8 hits independently with efficiency η. For
each network, η is set so that the ideal observer's error rate without a cue equals the
network's (its predicted image, conditions E and F, 200 trials). With prior log odds
ln(ρ / (1 − ρ)) for the cued pattern, the ideal observer follows a false cue when the evidence
for the pattern on the screen falls below that value. The gap is the network's following rate
minus the ideal observer's. The calculation uses 20,000 simulated screens per pattern, a fixed
random seed and η on a grid from 0.02 to 1.00.

On the published runs the gaps were +0.44, +0.16 and +0.36 at 99% reliability and +0.04,
+0.19 and −0.12 at 90%. If held, B1-B3 would mean that networks trained with nearly reliable
cues follow them more often than their own sensitivity and training statistics justify,
while networks trained with a cue that is wrong one time in ten behave close to the ideal
observer.

## Rules

- Every listed run enters the analysis. No run is dropped for its results.
- A run that crashes is restarted from scratch with the same seed, and the restart is noted.
- Predictions are reported as passed or failed exactly as `heldout_analysis.py` scores them.
- Analyses not listed here are labeled exploratory wherever they are reported.
