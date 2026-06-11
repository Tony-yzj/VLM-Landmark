# Prompted Jaw Boundary Observer (PJBO)

## Goal

PJBO is a lightweight lower-face module for CariFace jawline/lower-face repair. It does not replace the full 68-point landmark model. It observes a face crop, optionally with noisy landmark prompt channels, and outputs:

- a jawline tube heatmap,
- 17 jaw point heatmaps,
- decoded jaw candidate points 0-16,
- confidence features for gated repair.

The label source is only 68-point landmarks. The jaw tube is rendered from landmark indices 0-16 as a spline/polyline heatmap. No face parsing mask is used as jaw ground truth.

## Intended Pipeline

```mermaid
flowchart LR
    A[Face crop] --> B[Source landmark model]
    B --> C[68-point baseline]
    A --> D[PJBO RGB / prompted observer]
    C --> D
    D --> E[Jaw tube + 17 heatmaps]
    E --> F[Decoded jaw candidate + confidence]
    C --> G[Constrained repair executor]
    F --> G
    G --> H[Final 68-point prediction]
```

## Current Implementation

- `build_jaw_boundary_labels.py`: renders jaw tube, 17 jaw point heatmaps, optional mouth/brow auxiliary heatmaps.
- `models/jaw_boundary_observer.py`: small U-Net style CNN.
- `train_jaw_boundary_observer.py`: source-only training, caricature augmentation, prompt channels, CariFace K100/K200 finetune.
- `infer_jaw_boundary_observer.py`: checkpoint inference, heatmap output, decoded jaw candidate, confidence.
- `eval_pjbo_repair.py`: baseline vs jaw replace / alpha blend / gated repair, full and regional NME, coverage and hurt rate.

## Planned Ablations

| Stage | Train data | Input | Augmentation | Purpose | Status |
|---|---|---|---|---|---|
| A | 300W source | RGB | standard affine | source-only sanity | done; no useful repair gain |
| B | 300W source | RGB | caricature geometry aug | test shape robustness | done through source prompt run |
| C | 300W source | RGB + noisy prompt | caricature geometry aug | use baseline as weak prompt without copying errors | done; small repair gain |
| D | 300W -> CariFace K100 | RGB + prompt | caricature aug | few-shot adaptation | done; small repair gain |
| E | 300W -> CariFace K200 | RGB + prompt | caricature aug | main few-shot test | done; slightly better than K100 |

## Dry-Run Verification

| Check | Command output | Path |
|---|---|---|
| label builder | 8 source samples rendered in dry-run mode | `train/literature_pipeline_explore/jaw_boundary_observer/artifacts/labels_dryrun` |
| source RGB train | 8 samples, 1 epoch, CPU, loss 0.9491 | `train/literature_pipeline_explore/jaw_boundary_observer/artifacts/source_rgb_dryrun/pjbo_last.pt` |
| inference | 4 CariFace samples decoded with visualization | `train/literature_pipeline_explore/jaw_boundary_observer/artifacts/infer_dryrun` |
| repair eval | baseline/jaw-blend/gate reporting works | `train/literature_pipeline_explore/jaw_boundary_observer/artifacts/eval_dryrun` |

## Evaluation Requirements

Report for each run:

- full-face NME,
- jaw NME,
- mouth NME,
- brow NME,
- lower-face NME,
- repair coverage,
- hurt rate,
- top improved cases,
- top worsened cases,
- heatmap visualizations.

## Current Baselines

| Method | CariFace NME |
|---|---:|
| zero-shot executor | 8.3426 |
| K100 stable/Qwen residual blend | 7.4261 |
| K200 stable/Qwen residual blend | 7.1082 |
| K400 residual | 7.0509 |

## PJBO Results

PJBO is evaluated only as a constrained jaw repair candidate. It does not replace the full 68-point prediction. The current repair policy is a jaw-only alpha blend with optional confidence/shift gating.
The numbers in this section are local repair replay numbers on the raw flip2 cache used by `eval_pjbo_repair.py`; they should be read as PJBO deltas, not as replacements for the final cross-domain table baseline above.

| Stage | Train data | Prompt | Augmentation | Best full NME | Best jaw NME | Delta full | Hurt rate | Notes |
|---|---|---|---|---:|---:|---:|---:|---|
| source RGB | 300W | no | standard affine | no net gain | no net gain | 0.0000 | - | localizer not usable for repair |
| source RGB overfit | 128 source samples | no | no/standard aug | no net gain | no net gain | 0.0000 | - | sanity only |
| source prompt | 1024 source samples | yes | caricature aug | 12.1322 | 18.6543 | -0.0408 | 42.68% | small gain, high hurt rate |
| K100 finetune | 100 CariFace train | yes | caricature aug | 12.1322 | 18.6543 | -0.0408 | 42.68% | same best gate as source prompt |
| K200 finetune | 200 CariFace train | yes | caricature aug | 12.1286 | 18.6400 | -0.0444 | 43.93% | slightly better than K100, still weak gate |
| K100 + learned alpha gate | 100 CariFace train | yes | caricature aug | 12.0979 | - | -0.0750 | 17.77% | legal train-only gate; weaker than K200 |
| K200 + learned alpha gate | 200 CariFace train | yes | caricature aug | 12.0382 | - | -0.1347 | 10.64% | legal train-only gate, margin 0.05; test GT used only for evaluation |
| K200 + binary repair gate | 200 CariFace train | yes | caricature aug | 12.0663 | - | -0.1066 | 8.64% | conservative legal gate, alpha=0.5 |

Best K200 config:

```text
alpha=0.1, conf_thr=0.0, max_shift_eye=0.8
enabled=798/799, skipped_low_conf=0, skipped_shift=1
raw full mean=12.1729 -> new full mean=12.1286
raw jaw mean=18.8174 -> new jaw mean=18.6400
delta full mean=-0.0444
delta jaw mean=-0.1774
hurt rate=43.93%
```

Detailed artifacts:

| Artifact | Path |
|---|---|
| K100 evaluation summary | `train/literature_pipeline_explore/jaw_boundary_observer/artifacts/eval_prompt_aug_k100_cariface_test_20260609/summary.json` |
| K200 evaluation summary | `train/literature_pipeline_explore/jaw_boundary_observer/artifacts/eval_prompt_aug_k200_cariface_test_20260609/summary.json` |
| K200 test OOF gate analysis | `train/literature_pipeline_explore/jaw_boundary_observer/artifacts/pjbo_alpha_gate_k200_test_oof_20260609/summary.json` |
| K200 train-only gate | `train/literature_pipeline_explore/jaw_boundary_observer/artifacts/pjbo_alpha_gate_k200_train200_to_test_20260609/summary.json` |
| K200 train-only gate margin 0.05 | `train/literature_pipeline_explore/jaw_boundary_observer/artifacts/pjbo_alpha_gate_k200_train200_margin005_20260609/summary.json` |
| K100 train-only gate margin 0.05 | `train/literature_pipeline_explore/jaw_boundary_observer/artifacts/pjbo_alpha_gate_k100_train100_margin005_20260609/summary.json` |
| K200 ranked config table | `train/literature_pipeline_explore/jaw_boundary_observer/artifacts/eval_prompt_aug_k200_cariface_test_20260609/table.md` |
| K200 top improved cases | `train/literature_pipeline_explore/jaw_boundary_observer/artifacts/eval_prompt_aug_k200_cariface_test_20260609/top_improved.json` |
| K200 top worsened cases | `train/literature_pipeline_explore/jaw_boundary_observer/artifacts/eval_prompt_aug_k200_cariface_test_20260609/top_worsened.json` |
| K200 contact sheet | `train/literature_pipeline_explore/jaw_boundary_observer/artifacts/eval_prompt_aug_k200_cariface_test_20260609/pjbo_k200_top_cases_contact_sheet.jpg` |

## Gate Analysis

High-alpha PJBO has more headroom, but it needs a gate. With no learned gate, alpha 0.1 is the best stable setting and only gives `-0.0444` full NME. If a sample oracle enables only cases that improve, the headroom is much larger:

| Alpha | All-sample delta | Oracle improved-only delta | Improved / worsened |
|---:|---:|---:|---:|
| 0.05 | -0.0299 | -0.0543 | 468 / 331 |
| 0.10 | -0.0474 | -0.1018 | 448 / 351 |
| 0.25 | -0.0315 | -0.2087 | 385 / 414 |
| 0.50 | +0.2031 | -0.2912 | 297 / 502 |
| 0.75 | +0.6592 | -0.2960 | 213 / 586 |
| 1.00 | +1.2885 | -0.2560 | 153 / 646 |

Two gate probes were run:

| Gate | Training labels | Test fitting? | Full NME | Delta | Enabled | Hurt rate | Notes |
|---|---|---|---:|---:|---:|---:|---|
| regression alpha chooser | CariFace test OOF | no direct train/test separation | 12.0263 | -0.1467 | 379 | 15.64% | analysis only; measures feature separability |
| binary repair gate | CariFace test OOF | no direct train/test separation | 12.0377 | -0.1352 | 258 | 11.01% | analysis only |
| regression alpha chooser | CariFace K100 train | no | 12.0979 | -0.0750 | 371 | 17.77% | legal train-only gate |
| regression alpha chooser | CariFace K200 train | no | 12.0382 | -0.1347 | 305 | 10.64% | legal train-only gate, margin 0.05 |
| binary repair gate | CariFace K200 train | no | 12.0663 | -0.1066 | 207 | 8.64% | legal conservative gate |

This changes the interpretation: PJBO is not limited to `-0.04` if alpha is learned. A simple non-image gate trained on K200 already recovers about one third to one half of the high-alpha oracle headroom, and K100 also learns a weaker but positive gate. The caveat is that the train baseline cache and test replay cache come from different upstream cache provenance, so this result should be treated as a strong gate signal and then rerun on a unified cache before becoming a final table number.

## Unified Main-Protocol Replay

The local PJBO replay above originally used the PJBO helper's mean-eye denominator. The main CariFace residual tables use the standard `||gt[36] - gt[45]||` denominator. I reran the gate under this main protocol and also replayed it on the final K200 residual/blend prediction.

| Replay target | Base prediction | Base NME | Best PJBO-gated NME | Delta | Enabled | Hurt rate | Interpretation |
|---|---|---:|---:|---:|---:|---:|---|
| raw recrop cache | flip2 raw cache | 8.4145 | 8.3280 | -0.0865 | 244 | 9.14% | PJBO still helps before residual adaptation |
| final K200 residual/blend | `predictions_mean_selected_k200.json` | 7.1082 | 7.0952 | -0.0131 | 25 | 0.88% | residual already absorbs most jaw correction |

Artifacts:

| Artifact | Path |
|---|---|
| raw cache main-protocol gate | `train/literature_pipeline_explore/jaw_boundary_observer/artifacts/pjbo_alpha_gate_k200_train200_to_raw_cache_cariface_nme_20260609/summary.json` |
| final K200 main-protocol gate | `train/literature_pipeline_explore/jaw_boundary_observer/artifacts/pjbo_alpha_gate_k200_train200_to_final_mean_selected_k200_cariface_nme_20260609/summary.json` |

This is the cleanest current conclusion: PJBO is a useful zero-shot/few-shot lower-face repair probe, but it is mostly redundant after the K200 residual adapter. For the final article table, PJBO should not be claimed as a large additional improvement on top of K200 residual unless the localizer is extended beyond jaw-only or trained jointly with the residual/gate.

## Case Analysis

Top K200 improved cases:

| Image | Full NME | Jaw NME | Delta |
|---|---:|---:|---:|
| `eda310052ed150b4a4301977bc1e545d.jpg` | 51.90 -> 50.60 | 75.90 -> 70.71 | -1.298 |
| `d80b12debff768a6c62fd7cc84d9fc95.jpg` | 22.85 -> 21.69 | 65.04 -> 60.41 | -1.157 |
| `f61a22eaf5ac70f8f20c281f35cd1804.jpg` | 19.98 -> 18.91 | 49.14 -> 44.85 | -1.073 |
| `cff85bd3c145ad957040b663b12b23e3.jpg` | 47.14 -> 46.21 | 71.89 -> 68.16 | -0.932 |
| `c7d48b8f4a52c84b408e46c0b2127353.jpg` | 24.13 -> 23.27 | 52.54 -> 49.11 | -0.857 |

Top K200 worsened cases:

| Image | Full NME | Jaw NME | Delta |
|---|---:|---:|---:|
| `cac0383a55e39f0b9b3c47107f607dca.jpg` | 19.29 -> 19.77 | 31.07 -> 32.98 | +0.478 |
| `eb89921de836f9bce42db7e532d1fd1f.jpg` | 8.67 -> 9.12 | 10.41 -> 12.21 | +0.449 |
| `fea6b8a9d9438dfd8d7ea27adc0da499.jpg` | 19.92 -> 20.35 | 25.82 -> 27.55 | +0.433 |
| `d5de5537bbb8c148182764a2545dfab4.jpg` | 16.09 -> 16.50 | 26.63 -> 28.28 | +0.414 |
| `e8577537e29559643b9b64a163088ea4.jpg` | 61.98 -> 62.39 | 130.75 -> 132.36 | +0.403 |

The visualization shows the current behavior clearly: PJBO often pushes the jaw candidate toward a wider or longer caricature contour. This helps when the baseline jaw is too conservative, but it hurts when the baseline is already close and PJBO over-expands the jaw. The confidence score is not discriminative enough yet, which is why all confidence thresholds in the current grid choose nearly the same set of samples.

## Notes

PJBO is only a constrained repair candidate. It should not directly replace all landmarks. Low confidence, large jaw shift, or high expected hurt should keep the baseline prediction unchanged.
The current evidence says PJBO can improve mean CariFace NME slightly, but the gate is still too weak for a strong deployment claim. The main value is as a lower-face repair probe and a reportable ablation, not as the final answer.
