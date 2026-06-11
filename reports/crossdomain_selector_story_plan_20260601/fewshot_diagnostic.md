# Few-Shot Diagnostic

Date: 2026-06-01

Protocol: diagnostic CariFace few-shot residual calibration on the current available `eval_cvpr2024` pool. Labels are sampled from the same 799-row pool and evaluation is on held-out rows, so this is evidence for learnable domain bias, not an official benchmark claim.

Artifacts:

- `train/literature_pipeline_explore/artifacts/cariface_fewshot_residual_probe/summary.json`
- `train/literature_pipeline_explore/artifacts/cariface_fewshot_residual_feature_ablation/summary.json`
- `dataset/CariFace_fewshot/manifest.json`

## Baseline

| Baseline | n | Mean | Median | P90 | P95 | FR10 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| current poststage final | 799 | 8.404 | 7.352 | 13.088 | 15.538 | 21.40 | 41.74 |

## Best Residual by K

20 repeats per setting; best config selected from random/stratified/tail-biased policies and ridge/KNN residual variants.

| K labels | Best policy | Model | Shrink | Held-out mean | Delta | Median | P90 | P95 | FR10 | Max |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 25 | random | ridge1000 | 0.75 | 7.486 | -0.913 | 6.505 | 11.695 | 14.122 | 15.85 | 38.21 |
| 50 | stratified | ridge1000 | 0.75 | 7.350 | -1.044 | 6.392 | 11.421 | 13.926 | 15.27 | 37.13 |
| 100 | random | ridge1000 | 0.75 | 7.195 | -1.192 | 6.270 | 11.185 | 13.597 | 14.35 | 36.08 |
| 200 | stratified | ridge1000 | 1.00 | 7.062 | -1.336 | 6.124 | 10.903 | 13.517 | 13.29 | 33.74 |
| 400 | stratified | ridge1000 | 1.00 | 6.892 | -1.496 | 6.011 | 10.598 | 13.032 | 11.89 | 32.79 |

## Feature Ablation

This is the key interpretation check. The diagnosis fields are useful as an interface, but the strongest residual signal mostly comes from predicted geometry and view-consensus statistics, not diagnosis tokens alone.

| Feature mode | K=25 mean | K=50 mean | K=100 mean | K=200 mean | Interpretation |
|---|---:|---:|---:|---:|---|
| full: geometry + view delta + stats + diagnosis | 7.486 | 7.345 | 7.221 | 7.064 | strong and stable |
| no diagnosis | 7.486 | 7.344 | 7.221 | 7.060 | essentially unchanged from full |
| no view delta: geometry + stats + diagnosis | 7.469 | 7.316 | 7.171 | 7.007 | best in this ablation; avoids noisy view-delta dimensions |
| geometry only | 7.486 | 7.340 | 7.195 | 7.040 | most of the adaptation signal is shape bias |
| stats + diagnosis only | 7.568 | 7.474 | 7.386 | 7.297 | useful but weaker; diagnosis alone is not enough |

## Fixed Few-Shot Splits for LoRA

`dataset/CariFace_fewshot/manifest.json` already contains reproducible K=100 and K=200 splits with source rehearsal:

| Split | CariFace train | CariFace holdout | 300W rehearsal | Train baseline mean | Holdout baseline mean |
|---|---:|---:|---:|---:|---:|
| K=100 | 100 | 699 | 400 | 8.738 | 8.356 |
| K=200 | 200 | 599 | 800 | 8.411 | 8.401 |

## Takeaway

The residual diagnostic gives a clear target for true model adaptation: K=100 should beat about `7.20`, K=200 should beat about `7.06`, and every LoRA run must also report 300W Common/iBUG retention. If LoRA cannot beat the residual adapter, the paper should present residual calibration as the efficient few-shot adapter and keep LoRA as a negative/diagnostic branch.
