# Experiment Log

Date: 2026-06-01

## Completed

### Competitor / Story Matrix

Updated `competitor_matrix.md` with a resource-aware table:

- target labels,
- target unlabeled images,
- synthetic count,
- source rehearsal,
- 300W / ArtFace / CariFace metrics.

Correction recorded: the old `HeLPNet 4.64 / 5.54` attribution should be treated as the diffusion synthetic paper's result, not true HeLPNet.

### Zero-Shot Ablation Extraction

Updated `zero_shot_ablation.md` from existing artifacts.

Key readout:

| Dataset | Best current zero-shot | Mean | Median | Interpretation |
|---|---|---:|---:|---|
| ArtFace | safe flip2 median | 4.363 | 3.926 | strong pure zero-shot |
| CariFace | strict flipmedian2 | 8.227 | 7.292 | remaining gap is deformation/tail |
| CariFace | current poststage final | 8.404 | 7.352 | conservative executor on all cached rows |
| CariFace | GT tool oracle | 8.177 | 7.211 | only small no-training headroom |

### Few-Shot Residual Diagnostic

Updated `fewshot_diagnostic.md` from the existing formal 20-repeat artifact:

- `train/literature_pipeline_explore/artifacts/cariface_fewshot_residual_probe/summary.json`
- `train/literature_pipeline_explore/artifacts/cariface_fewshot_residual_feature_ablation/summary.json`

Best held-out diagnostic means:

| K labels | Mean | Delta | FR10 |
|---:|---:|---:|---:|
| 25 | 7.486 | -0.913 | 15.85 |
| 50 | 7.350 | -1.044 | 15.27 |
| 100 | 7.195 | -1.192 | 14.35 |
| 200 | 7.062 | -1.336 | 13.29 |
| 400 | 6.892 | -1.496 | 11.89 |

Feature ablation takeaway: geometry and view-consensus features carry most of the residual adaptation signal; diagnosis tokens are useful for framing/control but should not be oversold as the main numeric source of gain.

## New GPU Gate

### K=100 LoRA Holdout Smoke

Evaluated existing checkpoint:

- Model root: `model/model_output_qwen3_cariface_k100_rehearsal_s200_lr2e6_20260601`
- Adapter: `/face_landmark_model`
- Eval meta: `dataset/CariFace_fewshot/k100_cariface_holdout.json`
- Eval limit: first 20 holdout images
- Output: `model/model_output_qwen3_cariface_k100_rehearsal_s200_lr2e6_20260601/eval_k100_holdout20_smoke/summary_20260601_131419.json`

Result:

| n | Mean | Median | NME<8 success | Jaw | Brow | Nose | Eyes | Mouth |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 9.203 | 8.419 | 45.0% | 14.69 | 9.20 | 5.46 | 4.68 | 8.94 |

Decision:

- Do not expand this checkpoint to full CariFace holdout.
- Do not spend a 300W retention run on this checkpoint yet.
- Treat as a negative protocol/checkpoint result: direct coordinate LoRA at this checkpoint is worse than the residual diagnostic target and still fails on jaw/mouth/brow.

## Next Run

Recommended next experiment:

1. Build or verify a K=100 residual-style model-adaptation objective rather than unconstrained coordinate generation.
2. Confirm CariFace few-shot label coordinate convention before training. The split-prep script offsets CariFace landmarks by `+1.0` for one training path; the current standard training path does not subtract `1.0`.
3. Re-run a very small K=100 LoRA gate only after the label convention and objective are fixed.
4. If the next K=100 gate reaches below `7.2` on a 20-50 image holdout smoke, then run 300W Common/iBUG retention.

## 2026-06-04 Long-Run Supervision

### Story / metric baseline

The current paper-safe table should use the official train-list to official test-list protocol:

| Result | CariFace NME | Role |
|---|---:|---|
| zero-shot strict flipmedian2 | 8.227 | exposes the CariFace gap |
| official K=200 residual | 7.224 | current labels-only baseline |
| official K=200 geometry-aug residual | 7.210 | early low-label best at that point; later region-wise K200 improves to 7.140 |
| STAR from diffusion table | 7.16 | strong source-only comparison |
| CFW / DA | 7.70 | uses 3372 unlabeled CariFace |
| diffusion synthetic | 5.54 | uses 100 CariFace labels plus 10k synthetic pairs |

The working assumption is now explicit: QwenVL is not treated as a complex caricature corrector. It is a fixed source-domain landmark/candidate producer; the correction module is residual/refinement selected on official train labels only.

### Negative CPU-side refinement queue

`train/aug-test/cariface_refinement_queue_20260604.py` tested ridge / PCA / gating / mean-blend tricks under train-only CV:

| K | Selected config | Official test NME | FR10 | Decision |
|---:|---|---:|---:|---|
| 100 | geom-only ridge, shrink 0.85, mean-blend 0.30 | 7.460 | 15.02 | does not beat official K=100 residual 7.454 |
| 200 | no-view-delta ridge, shrink 0.85, correction gate 0.18 | 7.262 | 13.27 | does not beat K=200 residual 7.224 / geometry-aug 7.210 |

This is a useful negative result: broad prediction-space tricks are not enough to break the 7.2 barrier.

### Active GPU run

GPU became visible outside the sandbox:

| Check | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4090 |
| torch CUDA | available |
| active task | K400 official train aug_r32 flip2 cache backfill |
| command | `python train/aug-test/cariface_gpu_backfill_direct_20260604.py --meta dataset/CariFace_fewshot_official_nested/k400_cariface_train_official_nested.json --cache-dir train/literature_pipeline_explore/raw_pred_cache/cariface_official_train_aug_r32_flip2_20260604 --batch-size 4` |

Stop / continue criteria:

1. After K400 cache completes, immediately run official residual scan and broad refinement queue.
2. Historical gate used during exploration: K400/K800 were allowed only to measure scaling, not to define the paper headline.
3. Current paper-facing gate is stricter: optimize and report K100/K200 first; keep K400+ as supplementary scaling only.
4. If K100/K200 cannot approach diffusion synthetic `5.54`, frame image-level synthetic/domain adaptation as necessary for the remaining gap.

### K400 official train-list result

K400 cache backfill used the official nested split:

- meta: `dataset/CariFace_fewshot_official_nested/k400_cariface_train_official_nested.json`
- cache: `train/literature_pipeline_explore/raw_pred_cache/cariface_official_train_aug_r32_flip2_20260604`
- requested train images: 400
- usable train rows after retry: 398
- unrecoverable no-view samples after batch=16 and batch=1 retry: `03588.jpg`, `4514_img.jpg`

Official residual grid scan:

| Requested K | Usable train rows | Feature mode | Model | Shrink | Test NME | Median | P90 | FR10 | AUC10 |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| 400 | 398 | no_view_delta | ridge100 | 0.85 | 7.070 | 6.211 | 10.882 | 13.14 | 0.3513 |

Broad train-only-CV refinement:

| Requested K | Usable train rows | Selected config | Test NME | Median | P90 | FR10 | AUC10 |
|---:|---:|---|---:|---:|---:|---:|---:|
| 400 | 398 | no_view_delta ridge alpha=30, shrink=1.0, gate=0.25, mean-blend=0.30 | 7.057 | 6.182 | 10.909 | 13.14 | 0.3522 |

Decision:

- At K400 this was a useful scaling diagnostic, but it is above the preferred few-shot label budget for the main paper claim.
- It numerically beats STAR's `7.16` from the diffusion paper table, but uses target labels, so it must not be compared as zero-shot and should stay out of the headline table.
- It remains far from diffusion synthetic `5.54`, supporting the story that residual/domain-shape adaptation helps but image-level synthetic/domain adaptation is needed for the next gap.
- Historical note: the run continued to K800/K1600 to measure scaling, but those higher-label settings are now supplementary only.

### K800 official train-list result

K800 cache backfill used the same official nested split and cache directory:

- meta: `dataset/CariFace_fewshot_official_nested/k800_cariface_train_official_nested.json`
- requested train images: 800
- usable train rows after retry: 797
- view retry recovered 2 failed views; remaining failures are kept as missing and not counted as full rows

Official residual grid scan:

| Requested K | Usable train rows | Feature mode | Model | Shrink | Test NME | Median | P90 | FR10 | AUC10 |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| 800 | 797 | no_view_delta | ridge100 | 0.85 | 6.921 | 6.120 | 10.588 | 12.77 | 0.3613 |

Broad train-only-CV refinement:

| Requested K | Usable train rows | Selected config | Test NME | Median | P90 | FR10 | AUC10 |
|---:|---:|---|---:|---:|---:|---:|---:|
| 800 | 797 | no_view_delta ridge alpha=30, shrink=1.0, mean-blend=0.30 | 6.918 | 6.104 | 10.622 | 12.77 | 0.3614 |

Decision:

- This breaks the `7.00` gate, but it uses 800 target labels and is therefore a high-label scaling diagnostic, not a headline few-shot result.
- It improves over K400 `7.057` by `0.136` NME, so additional labels still help, but the marginal gain is smaller than K200 -> K400.
- Broad refinement only improves K800 by `0.002` NME over the simple residual scan; it is useful as a checked trick, not a major contribution.
- Historical note: K1600 was run only to quantify whether labels-only residual adaptation keeps scaling or saturates around the high-6 range.

### K1600 official train-list result

K1600 cache backfill used the same official nested split and aug_r32 flip2 cache:

- meta: `dataset/CariFace_fewshot_official_nested/k1600_cariface_train_official_nested.json`
- requested train images: 1600
- main GPU backfill: `ok_views=1580`, `failed_views=31`
- batch=1 retry was started for the remaining `25` samples / `31` views, but one difficult sample stalled for several minutes while still using GPU; it was stopped and the scan was run with partial-train filtering
- usable train rows in the official scan: 1595

Official residual grid scan:

| Requested K | Usable train rows | Feature mode | Model | Shrink | Test NME | Median | P90 | FR10 | AUC10 |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1600 | 1595 | no_view_delta | ridge100 | 0.85 | 6.844 | 6.069 | 10.533 | 12.02 | 0.3655 |

Decision:

- This is the best high-label diagnostic result for plain residual, not a paper headline few-shot number.
- It improves over K800 official `6.921` by `0.077` NME and over K800 broad `6.918` by `0.074` NME.
- The scaling curve is real but flattening: K200 `7.224` -> K400 `7.070` -> K800 `6.921` -> K1600 `6.844`.
- For the paper, this should be relegated to supplementary scaling: it uses too many target labels to be a fair main comparison against STAR, CFW, or diffusion synthetic.

### K1600 narrow broad-refinement check

The full K1600 broad queue was too expensive for the likely gain, so it was stopped and replaced with a targeted search around the already-good K800/K1600 family:

- feature mode: `no_view_delta`
- alpha: `10/30/100/300`
- shrink: `0.75/0.85/1.0`
- gate: `none/0.12/0.18/0.25`
- blend mean: `0/0.15/0.3`
- PCA disabled

Selected by train-only CV:

| Requested K | Usable train rows | Selected config | Test NME | Median | P90 | FR10 | AUC10 |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1600 | 1595 | no_view_delta ridge alpha=10, shrink=1.0, mean-blend=0.15 | 6.867 | 6.029 | 10.538 | 11.64 | 0.3641 |

Decision:

- This does not beat the simpler official residual scan mean `6.844`.
- It slightly improves median/FR10, but mean NME is the table's primary metric, so this stays as a negative/secondary ablation.
- CPU-side gating/blending is no longer the main path for improving CariFace; the next useful experiment should be model-level adaptation with 300W rehearsal or image/synthetic domain augmentation.

### K400 aug_r32 continuation quick gate

To test whether the base coordinate model itself can be directly adapted, a short LoRA continuation was run from the aug_r32 checkpoint:

- init adapter: `model/model_output_qwen3_aug_r32/output/checkpoint-39000`
- train meta: `train/aug-test/artifacts/cariface_finetune_metas/k400_cariface_plus_300w800_aug_r32_continuation.json`
- target labels: 400 official CariFace train images
- source rehearsal: 800 300W train images
- no image augmentation
- learning rate: `5e-7`
- max steps: `300`
- output: `model/model_output_qwen3_cariface_official_k400_augr32_cont_s300_lr5e7_reh2_noaug_20260604`
- train loss: `0.552`

Quick CariFace official-test gate used the same baseline pad/flip setup, but was stopped after 20 images because it was slow and already worse than the residual route:

| Eval subset | Mean NME | Notes |
|---:|---:|---|
| first 10 official test images | 7.442 | below zero-shot, still above residual target |
| first 20 official test images | 7.626 | worse than K400 residual `7.070` and K1600 residual `6.844` |

Decision:

- Direct coordinate-model continuation with K400 + 300W rehearsal is not the current main path.
- It is better than zero-shot on this tiny prefix, but it does not approach the residual adapter result.
- If model-level adaptation is revisited, it should use a residual/correction objective or a much cheaper checkpoint-selection eval, not full slow aggregation after every short run.

### K800 LoRA-only continuation checkpoint gate

A more conservative direct model-adaptation run was tested after the K400 continuation looked weak:

- init adapter: `model/model_output_qwen3_aug_r32/output/checkpoint-39000`
- train meta: `train/aug-test/artifacts/cariface_finetune_metas/k800_cariface_plus_300w1600_aug_r32_continuation.json`
- target labels: 800 official CariFace train images
- source rehearsal: 1600 300W train images
- trainable parameters: LoRA weights only via `QWEN68_TRAIN_ONLY_NAME_CONTAINS=lora_`
- learning rate: `2e-7`
- planned max steps: `1000`
- checkpoint gate: stopped after `checkpoint-200`
- output: `model/model_output_qwen3_cariface_official_k800_augr32_loraonly_s1000_lr2e7_reh2_noaug_20260604`

Checkpoint-200 quick eval on official CariFace test prefix:

| Eval subset | Mean NME | Median NME | Success rate | Notes |
|---:|---:|---:|---:|---|
| first 10 official test images | 11.981 | 11.818 | 20.0% | stopped; far worse than zero-shot executor and residual adapters |

Decision:

- Direct coordinate LoRA continuation remains a bad path even with more target labels, 300W rehearsal, lower LR, and LoRA-only training.
- The failure is visible by step 200, so running to 1000 steps is not justified.
- For the paper, model-level adaptation should not be claimed unless it is reframed as a residual/refinement objective rather than continuing the coordinate generator itself.

### Geometry-aug residual scaling check

Prediction-space geometry augmentation was extended from K200 to K400/K800/K1600 on the official train-list protocol:

| Requested K | Usable train rows | Selected config | Test NME | Median | P90 | FR10 | AUC10 |
|---:|---:|---|---:|---:|---:|---:|---:|
| 400 | 398 | ridge300, shrink=0.85, variants=5, point_noise=0.02, global_shift=0.01 | 7.069 | 6.225 | 10.980 | 13.52 | 0.3509 |
| 800 | 797 | ridge300, shrink=0.85, variants=10, point_noise=0.02 | 6.932 | 6.100 | 10.559 | 12.89 | 0.3596 |
| 1600 | 1595 | ridge100, shrink=0.85, variants=10, point_noise=0.02, global_shift=0.01 | 6.845 | 6.027 | 10.472 | 12.02 | 0.3653 |

Decision:

- Geometry augmentation only gives a tiny K400 improvement over `7.070` and does not beat K800/K1600 official residual.
- The best low-label paper-facing geometry-aug number remains K200 `7.210`; K800/K1600 are supplementary scaling only.
- This is useful as an ablation: extra prediction-space perturbation is not enough to close the diffusion synthetic gap.

### K25/K50/K100/K200 region-wise residual adapter, with high-label scaling

Region-wise residual modeling was tested to match the diagnosis story: jaw, brow, nose, eyes, and mouth each choose feature/model/shrink by train-only CV, then the region corrections are merged.

Selected high-label K1600 configs, kept only as supplementary scaling:

| Region | Feature mode | Model | Shrink |
|---|---|---|---:|
| jaw | no_view_delta | ridge30 | 0.85 |
| brow | no_view_delta | ridge100 | 0.85 |
| nose | no_view_delta | ridge100 | 0.85 |
| eyes | no_view_delta | ridge300 | 0.85 |
| mouth | no_view_delta | ridge100 | 0.85 |

Official test:

| Requested K | Usable train rows | Test NME | Median | P90 | P95 | FR10 | AUC10 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 25 | 25 | 7.718 | 6.673 | 11.977 | 14.517 | 18.02 | 0.3087 |
| 50 | 50 | 7.687 | 6.689 | 11.770 | 14.383 | 17.40 | 0.3069 |
| 100 | 100 | 7.432 | 6.490 | 11.347 | 13.994 | 15.77 | 0.3246 |
| 200 | 200 | 7.140 | 6.208 | 10.880 | 13.269 | 13.64 | 0.3458 |
| 400 | 398 | 7.046 | 6.222 | 10.966 | 13.264 | 13.27 | 0.3530 |
| 800 | 797 | 6.912 | 6.130 | 10.668 | 12.964 | 12.77 | 0.3620 |
| 1600 | 1595 | 6.837 | 6.045 | 10.465 | 12.936 | 12.27 | 0.3664 |

Decision:

- K100/K200 are the paper-facing diagnosis-guided results: K100 `7.432`, K200 `7.140`.
- K400/K800/K1600 are supplementary scaling only. K1600 stable-grid region-wise is the best high-label diagnostic number in the workspace, improving full-face K1600 residual `6.844` to `6.837`, but it uses too many target labels for the main story.
- K25/K50 are worse than the full-face residual curve, so the main table should not claim region-wise adaptation helps at extremely small K; it likely overfits train-only region CV at that scale.
- An expanded full/no_diag feature grid was tested at K1600 and worsened to `6.929`; the stable-grid result keeps only `geom_only/no_view_delta/stats_diag` and adds finer ridge/shrink values, so the publishable version should avoid high-dimensional full features.
- It is still useful for the paper story because the executor/adaptation stage can be described as diagnosis-guided and region-aware rather than a black-box postprocess.
- It does not change the main resource comparison: labels-only adaptation remains well above diffusion synthetic `5.54`.

### Scope correction: keep the paper claim few-shot

K800/K1600 and the aborted K3200 direction are too label-heavy for the main story. They are useful diagnostics for scaling and saturation, but they should not be used as headline comparisons against diffusion synthetic, CFW, or source-only methods.

Paper-facing scope from this point:

| Role | Allowed K | Reason |
|---|---:|---|
| Main few-shot labels-only table | 25 / 50 / 100 / 200 | comparable to diffusion synthetic's 100 CariFace target-label regime without synthetic expansion |
| Diagnosis-guided adapter claim | 100 / 200 | enough signal for region-wise residual without making the method look label-hungry |
| Supplementary scaling only | 400 / 800 / 1600 | shows labels-only adaptation saturates in the high-6 range; not a headline result |
| Disallowed for current story | 3200+ | too many target labels; weakens the few-shot resource claim |

Current low-label official results to optimize next:

| Method | K100 | K200 | Notes |
|---|---:|---:|---|
| plain residual | 7.454 | 7.224 | stable labels-only baseline |
| region-wise residual | 7.432 | 7.140 | current best low-label diagnosis-guided result |
| geometry-aug residual | - | 7.210 | small K200 gain over plain residual, still worse than region-wise |
| broad refinement queue | 7.460 | 7.262 | negative for low K |

Repeat cache-covered random split, seed 41:

| Method | K100 | K200 | Notes |
|---|---:|---:|---|
| region-wise residual | 7.375 | 7.196 | sampled from 1596 official train images already covered by aug_r32 flip2 cache |

Decision:

- Stop launching K3200 and do not promote K800/K1600 as paper headline numbers.
- Next experiments should target K100/K200 only, with train-only CV and official test evaluation.
- Priority is to improve K100/K200 region-wise residual or zero-shot executor behavior while keeping ArtFace/300W unchanged.
- The paper-facing region-wise residual claim should be phrased as a stable
  K100/K200 range rather than a single lucky split: K100 about `7.37-7.43`,
  K200 about `7.14-7.20`.
- Clarify the selector role: the strongest region-wise residual numbers are
  not primarily driven by Qwen/VLM region grounding.  Most selected region
  configs use `geom_only` or `no_view_delta`, i.e. landmark geometry and
  multi-view disagreement.  `stats_diag` is selected only for a few repeat-split
  regions.  The robust story should be "diagnosis-style region routing plus
  geometry-based few-shot residual adaptation", with VLM diagnosis kept as an
  interpretable control/ablation rather than the main numeric source.

### 2026-06-10 Direct Aug-R32 LoRA and Executor Pilot

Scope: fixed CariFace `test40_fixed_even.json` only.  This is not an official
full-test result, but the same 40 images are used for every row below.

| Method | Target labels | Checkpoint | Executor | Mean | Median | Source |
|---|---:|---|---|---:|---:|---|
| aug_r32 raw | 0 | source | single fixed eval | 9.547 | 7.666 | `model/model_output_qwen3_aug_r32/output/real_eval/eval_20260610_004411/summary_20260610_004419.json` |
| direct LoRA | 200 | `checkpoint-1000` | single fixed eval | 7.953 | 6.759 | `train/aug-test/runs/direct_augr32_curve_20260610/k200_only_lr1e6_gentle_s500/model/output/real_eval/merged_test40_checkpoint1000_summary.json` |
| direct LoRA | 400 | `checkpoint-1000` | single fixed eval | 7.857 | 6.591 | `train/aug-test/runs/direct_augr32_curve_20260610/k400_only_lr1e6_gentle_s1000/model/output/real_eval/merged_test40_checkpoint1000_summary.json` |
| direct LoRA | 400 | `checkpoint-1000` | p025 flip2 median | 7.306 | 6.103 | `train/aug-test/runs/direct_augr32_curve_20260610/k400_only_lr1e6_gentle_s1000/summary.json` |
| direct LoRA | 1000 | `checkpoint-2000` | single fixed eval | 7.347 | 6.145 | `train/aug-test/runs/direct_augr32_curve_20260610/k1000_only_lr1e6_gentle_s1000/model/output/real_eval/merged_test40_checkpoint2000_summary.json` |
| direct LoRA | 1000 | `checkpoint-2000` | p025 flip2 median | 6.781 | 5.796 | `train/aug-test/runs/direct_augr32_curve_20260610/k1000_only_lr1e6_gentle_s1000/summary.json` |

Executor details: the p025 flip2 rows regenerate `p025_b_f0` and `p025_b_f1`
from the fine-tuned checkpoint in a fresh cache; they do not reuse the
zero-shot raw-pred cache.  K400 and K1000 both show a meaningful executor gain,
so the next clean step is official full-test evaluation for K400 first, then
K1000 as supplementary scaling.

### Zero-shot executor-internal shape-repair test

A new replay was added under `train/aug-test` to test the user's requested framing: keep the existing `selector diagnosis -> deterministic executor` flow, then add a bounded `exaggerated_shape_repair` action inside the executor rather than creating a separate postprocess pipeline.

- script: `train/aug-test/cariface_current_best_with_shape_repair_20260604.py`
- input summary: `train/selector-test/runs/cariface_current_best_s200_baseline6_full_20260529/summary.json`
- input cache: `train/literature_pipeline_explore/raw_pred_cache/cariface_current_best_s200_baseline6_full`
- split: `dataset/CariFace_dataset/test_official.json`
- action gate inputs: current prediction geometry, view disagreement, image metadata, and selector diagnosis only
- labels: used only for offline scoring

Official CariFace replay:

| Run | n | Mean | Median | P95 | FR10 | Action count | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| current poststage replay | 799 | 8.393 | 7.344 | 15.551 | 21.28 | - | same current executor baseline used by residual tables |
| fixed gated shape repair | 799 | 8.351 | 7.314 | 15.496 | 20.90 | 533 | fixed mouth-width repair inside executor |
| small diagnostic scan best | 799 | 8.350 | 7.314 | 15.496 | 20.90 | 569 | test-score diagnostic only; selected same mouth-width expansion family |

Decision:

- This is a valid executor ablation, not a new pipeline.
- The gain is real but tiny (`-0.042` NME) and still worse than strict flipmedian2 `8.227`; do not promote it as the main CariFace result.
- Jaw/chin pulls were not selected by the diagnostic scan, so blind geometric expansion is not enough for caricature jaw failures.
- Next zero-shot attempt should keep this action interface but replace blind jaw movement with visual evidence: selector flags exaggerated face, then a coarse visual face-part localization step estimates jaw/mouth/face-outline constraints, then the same executor applies bounded repair.

### Coarse visual part localization inside the executor

The next staged version kept the same executor interface but added a Qwen3VL coarse visual localizer as an evidence source:

`selector diagnosis/current executor -> high-risk gate -> Qwen3VL coarse mouth_box/chin_point on current face crop -> bounded executor repair`

Files:

- localizer: `train/aug-test/infer_cariface_coarse_part_localizer_20260604.py`
- replay: `train/aug-test/cariface_current_best_with_visual_repair_20260604.py`
- contact sheet: `train/aug-test/artifacts/cariface_coarse_part_localizer_20260604/top20_boxes_contact.jpg`
- top-risk localizer: `train/aug-test/artifacts/cariface_coarse_part_localizer_20260604/localizer_top20.json`
- mid-risk localizer: `train/aug-test/artifacts/cariface_coarse_part_localizer_20260604/localizer_offset80_top20.json`

Smoke results:

| Slice | Localized n | Baseline mean on slice | Default mouth-only delta | Default mouth+chin delta | Best diagnostic delta | Notes |
|---|---:|---:|---:|---:|---:|---|
| top-risk 20 | 20 | 19.867 | -0.011 | -0.055 | -0.285 | 12 improved / 8 worsened at best; Qwen often boxes the whole open mouth/inner cavity |
| offset80 20 | 20 | 12.309 | -0.033 | -0.075 | -0.156 | best scan still has mixed wins/losses; FR10 did not improve under default mapping |

Decision:

- Qwen3VL can return parseable coarse boxes (`20/20` parse success in both smoke slices), so the "thinking with images" interface is technically workable.
- However, the zero-shot executor mapping is not strong enough: the gains are small and unstable, especially for jaw/chin.
- Do not run full CariFace localizer as a headline zero-shot result yet; it would likely add GPU cost without moving the main table.
- Keep the module as a story/ablation hook: the selector can trigger additional visual evidence, but the quantitative CariFace improvement should still come from K100/K200 region-wise residual or a future few-shot visual-feature adapter.

### Original-domain diagnosis-v2 schema gate

Before applying any CariFace-specific selector adaptation, a new original-domain
diagnosis schema was tested to make sure the existing 300W aggregation contract
does not regress.  The v2 schema keeps visual risks but removes executor-action
targets:

`pose, crop_status, appearance_risk, boundary_risk, symmetry_risk, visible_difficult_parts, caricature_shape_risk, deformation_types`

Files:

- dataset builder: `train/aug-test/build_original_domain_diagnosis_v2_sft_20260604.py`
- dataset: `train/aug-test/artifacts/original_domain_diagnosis_v2_sft_20260604.json`
- train run: `train/selector-test/runs/original_domain_diag_v2_s80_lr5e7_20260604`
- common summary: `train/aug-test/artifacts/evalqwen368_frame/original_domain_diag_v2_s80_common554/summary.json`
- ibug summary: `train/aug-test/artifacts/evalqwen368_frame/original_domain_diag_v2_s80_ibug135/summary.json`
- full gate summary: `train/aug-test/artifacts/evalqwen368_frame/original_domain_diag_v2_s80_full_gate/summary.json`
- CariFace zero-shot check: `train/aug-test/artifacts/evalqwen368_frame/original_domain_diag_v2_s80_cariface_test20_zeroshot/summary.json`

Dataset/training:

| Item | Value |
|---|---:|
| Base GPT/manual examples | 3732 |
| Appended v9 hard examples | 235 |
| Total examples | 3967 |
| Balanced train samples | 4838 |
| Init adapter | `visual_diagnosis_manualonly_jawbrow_s200_20260528` |
| Steps | 80 |
| LR | 5e-7 |
| Train visual tower | false |
| Final train loss | 0.1546 |

Original-domain full gate, using the existing deterministic executor with
`risk_union + all_full median + jaw prior`:

| Split | Old selector | V2 selector | Delta | Notes |
|---|---:|---:|---:|---|
| common554 | 2.875083 | 2.874092 | -0.000991 | parse 554/554 |
| ibug135 | 5.124137 | 5.129043 | +0.004906 | tiny challenge-set regression |
| full689 | 3.315754 | 3.315918 | +0.000165 | effectively tied |

V2 diagnosis distribution:

| Split | parse | `caricature_shape_risk=high` | risk_union triggers | visible parts |
|---|---:|---:|---:|---|
| common554 | 554/554 | 2 | 186 | none |
| ibug135 | 135/135 | 0 | 73 | eyes 1, mouth 1 |
| CariFace test20 zero-shot | 20/20 | 20 | - | none |

CariFace zero-shot diagnosis behavior:

- The v2 selector recognizes CariFace as caricature-like without CariFace SFT:
  `caricature_shape_risk=high` on `20/20` test images.
- The deformation type output is over-broad: most images receive several labels
  such as `elongated_chin`, `wide_mouth`, `wide_jaw`, `asymmetric_face`, and
  `oversized_nose`.
- `visible_difficult_parts` remains mostly empty, so this field should not be
  used as a direct repair command.

Decision:

- The v2 schema is safe enough for the story: full 300W is tied and common is
  slightly better, but ibug needs a conservative gate note.
- For the next CariFace stage, do not train abstract `repair_regions` or
  `need_part_localization`.  Train only positive/negative calibration for
  `caricature_shape_risk` and `deformation_types`, then let the executor derive
  hard regions and localization triggers.
- The useful claim is now stronger: original-domain diagnosis does not collapse
  on 300W, and even before target-domain SFT it detects CariFace as an
  exaggerated-shape domain.  Few-shot CariFace labels should calibrate which
  deformation type is present, not teach the concept from scratch.

### Split Qwen3 grounding repair on strict flip2

The coarse visual-localization stage was re-run with split prompts instead of a
single all-in-one prompt.  The goal was to test whether the executor can request
one visual fact at a time after a hard-shape diagnosis:

`strict flip2 median -> hard-shape risk gate -> Qwen3VL split mouth/chin grounding -> bounded executor repair`

Files:

- split localizer: `train/aug-test/infer_cariface_split_part_grounding_20260605.py`
- grounding quality diagnostic: `train/aug-test/diagnose_split_grounding_quality_20260605.py`
- repair scanner: `train/aug-test/scan_split_grounding_visual_repair_20260605.py`
- top113 localizer: `train/aug-test/artifacts/cariface_split_part_grounding_20260605/top113_risk12_mouth_chin_4b.json`
- fixed strict-flip2 replay: `train/aug-test/artifacts/cariface_split_part_grounding_20260605/repair_fixed_risk12_top113_flip2strict_mouth_chin_4b.json`
- diagnostic scan replay: `train/aug-test/artifacts/cariface_split_part_grounding_20260605/repair_scan_top113_flip2strict_mouth_chin_4b.json`

Grounding exploration:

| Grounding task | Slice | Parse | Offline quality vs GT | Decision |
|---|---:|---:|---|---|
| `mouth_box, chin_point` | top20 | 20/20 | mouth/chin can help on the hardest slice | keep |
| `jawline_points` | top20 | 20/20 | jaw anchors much worse than current prediction (`1.293` vs `0.502` eye-normalized error) | reject |
| `face_box` | top20 | 20/20 | face box worse than current prediction (`0.570` vs `0.845` IoU) | reject |
| `mouth_box, chin_point` | top113 risk>=1.2 | 113/113 | average Qwen mouth/chin is not globally better than current, so only bounded low-amplitude repair is safe | bounded only |

Risk gate:

| Risk threshold | Candidate count on official test |
|---:|---:|
| `risk_score >= 1.8` | 44 |
| `risk_score >= 1.2` | 113 |
| `risk_score >= 1.0` | 152 |

The final conservative gate used `risk_score >= 1.2`, `conf_thr=0.3`,
`mouth_blend=0.25`, `chin_blend=0.85`, `max_mouth_shift=0.22 eye`, and
`max_chin_shift=0.10 eye`.

Threshold check on strict flip2: `risk_min=1.8` was too conservative
(`8.217 -> 8.214`), while `risk_min=1.0` matched the `1.2` result because the
localizer cache currently covers only the top113 `risk>=1.2` candidates.

Validation slices with this fixed gate:

| Slice | Localized n | Baseline mean | New mean | Delta | Notes |
|---|---:|---:|---:|---:|---|
| top20 | 20 | 19.867 | 19.747 | -0.120 | hardest risk slice |
| offset80 | 20 | 12.309 | 12.209 | -0.099 | independent higher-risk slice |
| offset160 | 20 | 9.139 | 9.139 | 0.000 | skipped by `risk_score >= 1.2` |
| merged60 | 60 | 13.772 | 13.699 | -0.073 | 40 repaired, 20 skipped |

Official CariFace strict flip2 replay:

| Run | n | Mean | Median | P95 | FR10 | Notes |
|---|---:|---:|---:|---:|---:|---|
| strict flip2 median | 785 | 8.217 | 7.261 | 15.173 | 20.38 | p025 two-flip strict subset |
| strict flip2 + split grounding repair | 785 | 8.205 | 7.261 | 15.055 | 20.38 | zero target labels; Qwen3VL evidence only on 113 hard-shape candidates |
| strict flip2 + diagnostic scan best | 785 | 8.203 | 7.261 | 14.918 | 20.38 | test-score diagnostic only; not the recommended headline config |

GT-localizer oracle check:

| Evidence source | Base | n | Mean | Median | P95 | Delta | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| none | strict flip2 | 785 | 8.217 | 7.261 | 15.173 | - | baseline |
| Qwen3 split mouth/chin | strict flip2 | 785 | 8.205 | 7.261 | 15.055 | -0.013 | current zero-shot localizer |
| GT mouth/chin, fixed repair | strict flip2 | 785 | 8.180 | 7.250 | 14.839 | -0.037 | same conservative repair, perfect coarse evidence |
| GT mouth/chin, scan best | strict flip2 | 785 | 8.137 | 7.250 | 14.380 | -0.081 | diagnostic upper bound for this mouth/chin repair family |
| GT mouth/chin, scan best | current poststage | 799 | 8.295 | 7.344 | 15.035 | -0.098 | confirms mouth/chin repair has real but limited headroom |

Decision:

- This is the first version of the "thinking with images" executor that gives a
  positive result on the strongest CariFace zero-shot base rather than only on a
  weaker poststage replay.
- The gain is small (`8.217 -> 8.205`), so it should be reported as a pipeline
  ablation, not as the main answer to CariFace.
- The GT-localizer oracle shows the repair is not impossible: with perfect
  mouth/chin evidence the same family reaches `8.137`.  The current bottleneck
  is therefore mostly localization/evidence quality, not only the executor
  interface.
- The GT upper bound is still far from a strong CariFace result, so mouth/chin
  grounding repair alone cannot replace few-shot shape-domain adaptation.
- The useful story is architectural: selector/executor diagnoses hard geometry,
  requests minimal Qwen3VL visual evidence, and applies a bounded deterministic
  repair.  This supports the diagnosis-guided framing without using target
  labels.
- Do not enable jawline or face-box grounding.  They parse cleanly but are less
  accurate than current predictions.
- ArtFace remains protected by the existing safe flip2 path.  Before globally
  enabling this repair outside CariFace, run an ArtFace high-shape safety gate.

### GT jawline oracle check

A follow-up oracle tested whether the bigger missing signal is the lower-face
contour rather than the mouth/chin box.  GT was used only to estimate the upper
bound.  The candidate set is still the top113 hard-shape cache used above.

Files:

- oracle scan: `train/aug-test/scan_gt_jawline_oracle_repair_20260606.py`
- strict flip2 result: `train/aug-test/artifacts/cariface_split_part_grounding_20260605/gt_jawline_oracle_flip2strict_top113.json`
- current-poststage result: `train/aug-test/artifacts/cariface_split_part_grounding_20260605/gt_jawline_oracle_currentbest_top113.json`

Official CariFace strict flip2 oracle:

| Oracle evidence | n | Mean | Median | P95 | FR10 | Delta | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| none | 785 | 8.217 | 7.261 | 15.173 | 20.38 | - | strict flip2 baseline |
| GT mouth/chin scan best | 785 | 8.137 | 7.250 | 14.380 | 20.13 | -0.081 | mouth/chin repair family upper bound |
| GT coarse jaw anchors `2,8,14` | 785 | 7.802 | - | - | - | -0.416 | three lower-face anchors, interpolation across jaw |
| GT coarse jaw anchors `4,8,12` | 785 | 7.859 | - | - | - | -0.358 | central lower-face anchors |
| GT full jawline | 785 | 7.399 | 6.896 | 12.157 | 13.12 | -0.818 | ideal full contour upper bound |

Localized top113 effect under full-jawline oracle:

| Base | Candidate n | Localized baseline | Localized new | Delta |
|---|---:|---:|---:|---:|
| strict flip2 | 103 | 14.464 | 8.230 | -6.234 |
| current poststage | 113 | 14.692 | 8.553 | -6.139 |

Decision:

- The main zero-shot headroom is lower-face contour/jawline, not mouth/chin.
- A realistic next grounding module should not return only a mouth box or a
  chin point.  It needs at least three lower-face anchors, and ideally a
  jawline/face-contour mask.
- This makes GroundingDINO/Florence-style boxes insufficient by themselves.
  A useful next attempt is text-guided lower-face localization followed by SAM
  or another segmentation/edge step to extract a jawline contour.
- If a non-GT jawline module cannot approach the coarse-anchor oracle
  (`~7.80` on strict flip2), then this repair direction should remain an oracle
  analysis and the main quantitative path should be few-shot shape adaptation.

### GT-free and few-shot jawline repair checks

Follow-up experiments tested whether the jawline oracle gap can be reduced by
non-GT image evidence or by a lightweight supervised executor.  All results
below use `dataset/CariFace_dataset/test_official.json` with the strict
`p025_b_f0/p025_b_f1` flip2 baseline where noted.

Files:

- raw edge scan: `train/aug-test/scan_edge_jawline_repair_fast_20260606.py`
- raw edge result: `train/aug-test/artifacts/cariface_split_part_grounding_20260605/edge_jawline_fast_edge80_flip2strict_top113.json`
- cached-view contour selector: `train/aug-test/fast_cariface_contour_jaw_candidate_scan_20260606.py`
- cached-view result: `train/aug-test/artifacts/cariface_contour_jaw_candidate_fast_testofficial_20260606/summary.json`
- legal few-shot segment reranker: `train/aug-test/cariface_legal_jaw_segment_reranker_20260607.py`
- K=200/400 result: `train/aug-test/artifacts/cariface_legal_jaw_segment_reranker_k200_400_bestgate_20260607/summary.json`

No-training jawline evidence:

| Method | Base | Train labels | n | Mean | Median | P95 | Delta | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| strict flip2 | strict flip2 | 0 | 785 | 8.217 | 7.261 | 15.173 | - | baseline |
| raw edge/contrast jawline | strict flip2 | 0 | 785 | 8.213 | 7.261 | 15.207 | -0.005 | top113 hard-shape candidates only |
| cached-view contour selector | current poststage | 0 | 799 | 8.390 | 7.352 | 15.551 | -0.002 | very conservative; changes only 6 images |

Legal CariFace train-list supervised segment reranker:

| Method | Train labels | Gate | n | Mean | Median | P95 | FR10 | Delta | Notes |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| strict flip2 | 0 | none | 785 | 8.217 | 7.261 | 15.173 | 20.38 | - | baseline |
| jaw-segment reranker | 25 | disp=0.09, margin=0.04 | 785 | 8.226 | 7.263 | 14.609 | - | +0.008 | improves tail but slightly hurts mean |
| jaw-segment reranker | 100 | disp=0.09, margin=0.04 | 785 | 8.218 | 7.261 | 14.750 | - | +0.000 | near-neutral, tail improves |
| jaw-segment reranker | 200 | disp=0.09, margin=0.02 | 785 | 8.194 | 7.263 | 14.600 | 20.51 | -0.023 | best mean; 135 changed segments |
| jaw-segment reranker | 400 | disp=0.09, margin=0.02 | 785 | 8.198 | 7.315 | 14.765 | 20.51 | -0.020 | no scaling gain over K=200 |

Seed robustness for K=200, `disp=0.09, margin=0.02`:

| Seed | Train labels | Mean | Median | P95 | FR10 | Delta | Changed segments |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 17 | 200 | 8.194 | 7.263 | 14.600 | 20.51 | -0.023 | 135 |
| 41 | 200 | 8.214 | 7.261 | 14.610 | 21.27 | -0.003 | 167 |
| 73 | 200 | 8.214 | 7.305 | 15.193 | 20.89 | -0.004 | 113 |

Decision:

- The GT-free raw edge and cached-view contour selectors are not enough.  They
  explain the pipeline but do not approach the jawline oracle.
- A legal supervised segment reranker gives a small K=200 gain and a larger P95
  tail improvement.  It is useful as evidence that the selector/executor can
  learn when to repair hard lower-face regions, but it is not a replacement for
  shape-domain adaptation.
- Seed robustness is weak.  The best seed reaches `8.194`, but other seeds only
  reach `~8.214`, so this should be described as an exploratory executor
  ablation rather than a stable few-shot result.
- Stacking the jaw-segment reranker after the stronger K200 region-wise
  residual is negative on the 785-image overlap: residual base `6.953`, plus
  jaw segment repair `7.011` at margin `0.02` and `6.989` at margin `0.04`.
  The residual adapter already corrects much of the jaw bias; replacing jaw
  segments from cached source views corrupts that adapted shape.
- The best no-adapter number from this family is still around `8.19`, far from
  the diffusion-synthetic few-shot line.  For the paper table, this should be a
  pipeline ablation/few-shot executor row, not the headline CariFace result.

### Diagnosis-guided visual repair iteration, 2026-06-08

This round integrated the previously separate visual-repair ideas into the
existing selector/executor story:

1. Qwen/VLM diagnosis/localization triggers hard lower-face repair.
2. A deterministic executor applies bounded mouth/chin and jawline edits.
3. GT is used only for scoring and for oracle headroom analysis.
4. No target labels are used in the deployable zero-shot repair scans.

Files:

- unified visual repair scan:
  `train/aug-test/diagnosis_guided_visual_region_repair_20260608.py`
- Qwen jawline anchor replay:
  `train/aug-test/replay_qwen_jawline_anchor_repair_20260608.py`
- mouth-box executor scan:
  `train/aug-test/scan_qwen_mouth_box_repair_20260608.py`
- fixed best mouth+edge combo:
  `train/aug-test/replay_best_mouth_edge_combo_20260608.py`
- GT lower-face segment oracle:
  `train/aug-test/scan_gt_lowerface_segment_oracle_20260608.py`

Official CariFace strict flip2, test_official:

| Method | Target labels | VLM/CV signal | n | Mean | Median | P95 | FR10 | Delta | Notes |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| strict flip2 | 0 | none | 785 | 8.217 | 7.261 | 15.173 | 20.38 | - | baseline |
| unified mouth/chin + CV edge scan | 0 | Qwen mouth/chin + image edge | 785 | 8.204 | 7.250 | 15.085 | 20.38 | -0.014 | top113 risk candidates; 103 cache-covered |
| Qwen8B jaw anchors, one prompt | 0 | three jaw anchors in one response | 785 | 8.217 | 7.261 | 15.173 | 20.38 | -0.001 | only 1 image passed plausibility gate |
| Qwen8B jaw anchors, split prompts top30 | 0 | separate left/chin/right prompts | 785 | 8.214 | 7.261 | 15.173 | 20.38 | -0.003 | 10 images passed gate |
| Qwen8B jaw anchors, split prompts top113 | 0 | separate left/chin/right prompts | 785 | 8.216 | 7.250 | 15.173 | 20.38 | -0.001 | 12 images passed gate; weaker after expansion |
| Qwen4B mouth-box repair scan | 0 | mouth box only | 785 | 8.203 | 7.261 | 15.151 | 20.38 | -0.015 | broader executor than the original mouth repair |
| best mouth-box + CV edge combo | 0 | Qwen mouth box + image edge | 785 | 8.196 | 7.250 | 15.058 | 20.51 | -0.022 | best zero-shot visual-repair ablation so far |

GT lower-face headroom on the same top113 risk candidates:

| Oracle region | n | Mean | Localized mean | Delta | Localized delta | Notes |
|---|---:|---:|---:|---:|---:|---|
| jaw_all | 785 | 7.399 | 8.230 | -0.818 | -6.234 | confirms jawline is the main lower-face bottleneck |
| mouth_all | 785 | 7.648 | 10.121 | -0.570 | -4.343 | mouth shape also has meaningful headroom |
| lowerface_all | 785 | 6.830 | 3.887 | -1.388 | -10.577 | theoretical localizer upper bound, not deployable |

Decision:

- The repair direction is real but the deployable visual evidence is still too
  weak.  GT lower-face localization can close more than one NME point, while
  current Qwen/CV evidence closes only about `0.02`.
- Qwen3-VL is useful as a diagnostic/trigger and for coarse mouth boxes.  It is
  not reliable enough to output jawline anchors that can directly drive
  landmark-level contour repair.
- The best zero-shot executor ablation is now `8.196`, but the paper-facing
  CariFace improvement still needs the few-shot region-wise adapter
  (`K100/K200 ~7.43/7.14`) or a stronger lower-face localizer/segmentation
  module.
- For the story, keep this as: diagnosis selector identifies exaggerated
  lower-face failures, requests minimal visual evidence, and the deterministic
  executor gives a small but controlled improvement.  Do not claim that the VLM
  alone solves caricature jaw deformation.

### CV-only jawline follow-up, 2026-06-08

The user requested a direct CV jawline path rather than Qwen jawline grounding.
Three variants were checked under the same strict flip2 protocol:

- independent edge snap with no-GT quality gates:
  `train/aug-test/scan_cv_edge_quality_gate_20260608.py`
- coherent dynamic-programming edge contour:
  `train/aug-test/scan_cv_dp_jawline_repair_20260608.py`
- GrabCut/silhouette contour:
  `train/aug-test/scan_cv_silhouette_jawline_repair_20260608.py`

Results:

| Method | n | Mean | Median | P95 | FR10 | Delta | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| strict flip2 | 785 | 8.217 | 7.261 | 15.173 | 20.38 | - | baseline |
| CV edge + quality gate | 785 | 8.210 | 7.250 | 15.080 | 20.38 | -0.007 | edge score/shift/smoothness gates; 103 candidate images |
| CV DP coherent jawline smoke | 785 | 8.219 | 7.261 | 15.170 | 20.51 | +0.002 | continuous contour constraint did not help; stopped before full grid |
| CV GrabCut/silhouette | - | - | - | - | - | - | too slow for grid; stopped after confirming poor throughput |
| best mouth-box + CV quality-gated edge | 785 | 8.196 | 7.250 | 15.063 | 20.51 | -0.022 | essentially tied with previous best mouth+edge combo |

Decision:

- Direct CV edge evidence is usable only as a very small conservative repair.
  It improves `8.217 -> 8.210` by itself and helps the combined visual-repair
  ablation stay at `~8.196`.
- Adding curve-level DP smoothness did not help; it likely locks onto coherent
  but wrong cartoon/background edges.
- GrabCut-style silhouette extraction is too slow and not suitable for the
  current cache-scan loop.  If revisited, it should be a single strong
  segmentation model or precomputed mask pipeline, not per-config GrabCut.
- The lower-face GT oracle remains the important evidence: CV-only methods do
  not recover the `8.217 -> 7.399` jawline headroom.

### Region-wise residual plus pipeline gate, 2026-06-08

The current best few-shot result is still the train-list region-wise residual
adapter.  A follow-up scan tested whether the diagnosis/visual pipeline can
legally gate that adapter with train-only out-of-fold selection:

- diagnostic test-selected scan:
  `train/aug-test/scan_region_residual_pipeline_gate_diagnostic_20260608.py`
- legal train-OOF selected scan:
  `train/aug-test/cariface_region_residual_train_oof_pipeline_gate_20260608.py`
- legal summary:
  `train/aug-test/artifacts/cariface_region_residual_train_oof_pipeline_gate_20260608/summary.json`

Official CariFace train-list to test-list:

| Method | K labels | Selection | Mean | Median | P95 | FR10 | Decision |
|---|---:|---|---:|---:|---:|---:|---|
| region-wise residual stablegrid | 100 | train CV | 7.432 | 6.491 | 13.994 | 15.77 | main K100 result |
| residual + pipeline gate | 100 | train OOF | 7.439 | 6.520 | 14.085 | 16.52 | worse mean; do not use as main |
| region-wise residual stablegrid | 200 | train CV | 7.148 | 6.246 | 13.232 | 14.02 | main K200 result |
| residual + pipeline gate | 200 | train OOF | 7.163 | 6.250 | 13.182 | 13.89 | worse mean, slightly better tail |

Diagnostic note:

- A test-selected gate gave small apparent gains (`K100 7.432 -> 7.419`,
  `K200 7.148 -> 7.131`), but that uses test labels for policy selection and
  is not reportable.
- The legal train-OOF gate did not improve mean NME.  For K200 it slightly
  improved P95/FR10, so the pipeline gate can be discussed as a tail-safety
  ablation, not as the headline CariFace method.
- The next useful direction is feature-level integration: feed diagnosis/CV/VLM
  risk signals into the residual model itself, selected only on train OOF,
  instead of applying a late post-hoc gate.

### Pipeline feature residual scan, 2026-06-08

A legal feature-level variant was tested by appending train/test-available
pipeline features to the region-wise residual inputs:

- script:
  `train/aug-test/cariface_region_residual_pipeline_features_20260608.py`
- output:
  `train/aug-test/artifacts/cariface_region_residual_pipeline_features_20260608/summary.json`
- extra features: predicted-shape exaggeration ratios plus CV edge statistics
  around jaw, mouth, brow, and eyes.

| Method | K labels | Mean | Median | P95 | FR10 | Decision |
|---|---:|---:|---:|---:|---:|---|
| region-wise residual stablegrid | 100 | 7.432 | 6.491 | 13.994 | 15.77 | main K100 |
| + geometry/CV pipeline features | 100 | 7.462 | 6.475 | 14.072 | 15.89 | worse mean |
| region-wise residual stablegrid | 200 | 7.148 | 6.246 | 13.232 | 14.02 | main K200 |
| + geometry/CV pipeline features | 200 | 7.167 | 6.264 | 13.610 | 13.77 | worse mean, slightly lower FR10 |

Decision:

- Simple geometry and edge statistics are not enough to beat the current
  region-wise residual.  They mostly re-encode the base prediction's own bias.
- The next feature-level attempt should use real coarse visual localization
  from Qwen3-VL or another detector on both train and test, not only post-hoc
  predicted-shape features.

### Qwen3-VL coarse-localization feature residual, 2026-06-08

To test whether the existing diagnosis pipeline can help the few-shot adapter
without hard-coded landmark repair, Qwen3-VL-4B was used as a coarse visual
localizer:

- train localizer cache:
  `train/aug-test/artifacts/cariface_qwen3vl_pipeline_features_20260608/k200_train_mouth_chin_face_4b.json`
- test localizer cache:
  `train/aug-test/artifacts/cariface_qwen3vl_pipeline_features_20260608/test_top200_mouth_chin_face_4b.json`
- residual scan:
  `train/aug-test/cariface_region_residual_qwen_features_20260608.py`
- final full-test feature output:
  `train/aug-test/artifacts/cariface_region_residual_qwen_features_fulltest_20260608/summary.json`

Protocol:

- Qwen outputs only `mouth_box`, `chin_point`, and `face_box`.
- These are converted to soft numeric features against the current prediction;
  they are not used to directly overwrite landmarks.
- K100/K200 train labels are still selected from official `train_list`; official
  `test_list` is used only for final evaluation.

| Method | K labels | Mean | Median | P95 | FR10 | AUC@10 | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| region-wise residual stablegrid | 100 | 7.432 | 6.491 | 13.994 | 15.77 | 0.3246 | previous main K100 |
| + Qwen3-VL coarse localization features | 100 | 7.431 | 6.444 | 14.295 | 15.64 | 0.3250 | tiny mean/FR10 gain, worse P95 |
| region-wise residual stablegrid | 200 | 7.148 | 6.246 | 13.232 | 14.02 | 0.3462 | previous main K200 |
| + Qwen3-VL coarse localization features | 200 | 7.143 | 6.257 | 13.639 | 13.77 | 0.3463 | tiny mean/FR10 gain, worse P95 |

Important diagnostic:

- A partial test-localizer version with only top-200 Qwen features was bad
  (`K100 7.673`, `K200 7.468`) because the remaining test samples had missing
  Qwen features, creating a train/test feature-distribution mismatch.
- After full test feature completion (`799/799`, parse-ok `799/799`), the method
  becomes slightly better than stablegrid on mean NME, but the gain is very
  small.

Decision:

- This is the best legal K100/K200 result so far by mean NME:
  `K100 7.431`, `K200 7.143`.
- The result supports the story that VLM diagnosis/coarse localization can add
  a small feature-level benefit, but it should be reported conservatively.  It
  is not evidence that Qwen3-VL can directly solve caricature jaw deformation.

### Stable/Qwen train-OOF gate, 2026-06-08

A final legal gate was tested between the stablegrid residual prediction and
the Qwen-feature residual prediction:

- script:
  `train/aug-test/cariface_stable_qwen_oof_gate_20260608.py`
- output:
  `train/aug-test/artifacts/cariface_stable_qwen_oof_gate_20260608/summary.json`

The gate/blend policy is selected only from train OOF predictions.  Official
test predictions are then blended with the selected policy.

| K | Variant | Mean | Median | P95 | FR10 | AUC@10 | Gate |
|---:|---|---:|---:|---:|---:|---:|---|
| 100 | stablegrid residual | 7.432 | 6.490 | 13.994 | 15.77 | 0.3246 | - |
| 100 | Qwen-feature residual | 7.431 | 6.444 | 14.295 | 15.64 | 0.3250 | - |
| 100 | OOF-gated stable/Qwen blend | 7.424 | 6.444 | 14.191 | 15.77 | 0.3255 | risk gate, mean alpha 0.495 |
| 200 | stablegrid residual | 7.148 | 6.246 | 13.232 | 14.02 | 0.3462 | - |
| 200 | Qwen-feature residual | 7.143 | 6.257 | 13.639 | 13.77 | 0.3463 | - |
| 200 | OOF-gated stable/Qwen blend | 7.101 | 6.212 | 13.411 | 13.52 | 0.3491 | constant alpha 0.5 |

Decision:

- This is now the best legal K100/K200 mean result:
  `K100 7.424`, `K200 7.101`.
- K200 shows a meaningful gain over both inputs (`7.148 -> 7.101` vs stable,
  `7.143 -> 7.101` vs Qwen-feature residual).
- Tail tradeoff remains: P95 is better than Qwen-only but still worse than the
  stablegrid P95.  The table should report P95/FR10 alongside mean so the
  improvement is not oversold.
- This result supports the paper story better than hard visual repair:
  Qwen3-VL is not directly rewriting landmarks; it provides diagnosis/coarse
  localization features, and a train-OOF executor chooses a stable blend.

### Region-wise stable/Qwen blend check, 2026-06-08

The next check allowed separate stable/Qwen blend weights for jaw, brow, nose,
eyes, and mouth:

- script:
  `train/aug-test/cariface_regionwise_stable_qwen_gate_20260608.py`
- output:
  `train/aug-test/artifacts/cariface_regionwise_stable_qwen_gate_20260608/summary.json`

| K | Variant | Mean | Median | P95 | FR10 | AUC@10 | Region alphas |
|---:|---|---:|---:|---:|---:|---:|---|
| 100 | global OOF blend | 7.424 | 6.444 | 14.191 | 15.77 | 0.3255 | image-level risk gate |
| 100 | region-wise OOF blend | 7.426 | 6.438 | 14.219 | 15.77 | 0.3252 | jaw 1.0, mouth 0.75, others 0.5 |
| 200 | global OOF blend | 7.101 | 6.212 | 13.411 | 13.52 | 0.3491 | alpha 0.5 |
| 200 | region-wise OOF blend | 7.107 | 6.210 | 13.407 | 13.52 | 0.3487 | jaw 0.5, mouth 0.75, others 0.25 |
| 200 | region-wise tail blend | 7.111 | 6.224 | 13.422 | 13.77 | 0.3484 | jaw 0.5, mouth 0.75, others 0.0 |

Decision:

- Region-wise blending is a useful executor ablation, but it does not beat the
  simpler global stable/Qwen OOF blend.
- Keep the current main K100/K200 as `7.424 / 7.101`.
- If tail risk becomes the main review concern, the region-wise K200 mean
  `7.107` has a marginally better P95 (`13.407` vs global `13.411`), but the
  difference is too small to justify replacing the simpler global gate.

### K400 stable/Qwen OOF blend check, 2026-06-08

The K400 official train-list scaling point was extended to the same
stable/Qwen-feature OOF blend used for K100/K200:

- K400 train localizer:
  `train/aug-test/artifacts/cariface_qwen3vl_pipeline_features_20260608/k400_train_mouth_chin_face_4b.json`
- Qwen-feature residual:
  `train/aug-test/artifacts/cariface_region_residual_qwen_features_k400_20260608/summary.json`
- stable/Qwen OOF blend:
  `train/aug-test/artifacts/cariface_stable_qwen_oof_gate_k400_20260608/summary.json`

Protocol notes:

- official K400 manifest requests 400 train images, but current aug_r32 flip2
  train cache covers 398 images; this matches the earlier K400 stablegrid row.
- Qwen3-VL-4B localizer completed `398/398` train parse-ok.
- official test evaluation remains `799` cached test images.

| K | Variant | Mean | Median | P95 | FR10 | AUC@10 | Gate |
|---:|---|---:|---:|---:|---:|---:|---|
| 400 | stablegrid region residual | 7.046 | 6.222 | 13.264 | 13.27 | 0.3530 | - |
| 400 | Qwen-feature region residual | 7.050 | 6.154 | 13.095 | 13.14 | 0.3523 | - |
| 400 | stable/Qwen OOF blend | 7.025 | 6.166 | 13.252 | 13.27 | 0.3543 | risk gate, alpha mean 0.470 |

Decision:

- K400 now reaches `7.025`, improving over stablegrid K400 by `0.021` NME and
  clearly beating STAR's reported CariFace `7.16`.
- This is still a supplementary scaling point, not the main few-shot headline:
  it uses about 400 target labels, while the paper-facing few-shot rows should
  remain K100/K200.
- The result strengthens the labels-only scaling story: K100 `7.424`, K200
  `7.101`, K400 `7.025`; gains continue but flatten before approaching the
  diffusion synthetic `5.54` level.

### Direct aug_r32 LoRA K400 official flip2, 2026-06-11

The corrected direct coordinate-LoRA path was promoted from fixed-test40 pilot
to an official CariFace test-list run:

- checkpoint:
  `train/aug-test/runs/direct_augr32_curve_20260610/k400_only_lr1e6_gentle_s1000/model/output/checkpoint-1000`
- pipeline cache:
  `train/aug-test/runs/direct_augr32_curve_20260610/k400_only_lr1e6_gentle_s1000/pipeline_flip2_official_cache_ckpt1000`
- summary:
  `train/aug-test/runs/direct_augr32_curve_20260610/k400_only_lr1e6_gentle_s1000/summary.json`
- table:
  `train/aug-test/runs/direct_augr32_curve_20260610/k400_only_lr1e6_gentle_s1000/table.md`

Protocol notes:

- official `dataset/CariFace_dataset/test_official.json`, `--limit 800`
- p025 baseline prompt, flip `0/1`, item batch size 2
- fresh cache, no reuse from zero-shot or previous raw-cache runs
- cache coverage: 800 files, 785 dual-view strict samples, 14 single-view
  samples, 1 complete view failure

| Variant | n | Mean | Median | P90 | P95 | FR10 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| K400 direct LoRA + p025 flip2 median | 785 | 6.819 | 5.879 | 9.978 | 11.842 | 9.94 | 76.881 |
| single-view oracle diagnostic | 799 | 7.195 | 6.167 | 10.957 | 12.852 | 13.64 | 96.996 |

Decision:

- This is now the strongest legal CariFace labels-only scaling point in the
  current report: residual K400 `7.025` -> direct-LoRA K400 `6.819`.
- It also beats STAR `7.16` and CFW `7.70` numerically, but it is not a
  zero-shot comparison because it uses about 400 CariFace train labels.
- The next necessary curve points are official full-test direct-LoRA K100/K200.
  Without them, K400 should remain supplementary rather than replacing the
  K100/K200 residual headline.

### Direct aug_r32 LoRA K100 fixed-subset check, 2026-06-11

K100 was rerun with the corrected direct-LoRA configuration used by the
successful K200/K400 pilots:

- train manifest:
  `train/aug-test/artifacts/cariface_lora_scaling_20260609/k100_cariface_target_only_trainable.json`
- run:
  `train/aug-test/runs/direct_augr32_curve_20260610/k100_only_lr1e6_gentle_s1000`
- init adapter:
  `model/model_output_qwen3_aug_r32/output/checkpoint-39000`
- config: target-only K100, LR `1e-6`, gentle augmentation, batch size 1,
  grad accumulation 4, save at 500/1000 optimizer steps
- optimizer steps to epochs: K100 has 25 optimizer steps per epoch, so
  checkpoint-500 is about 20 epochs and checkpoint-1000 is about 40 epochs

Balanced12 was used only for checkpoint selection:

| K | Checkpoint | Eval subset | n | Mean | Median | Jaw mean | Mouth mean |
|---:|---|---|---:|---:|---:|---:|---:|
| 100 | checkpoint-500 | balanced12 | 12 | 9.626 | 7.808 | 16.500 | 8.897 |
| 100 | checkpoint-1000 | balanced12 | 12 | 9.962 | 7.528 | 17.689 | 8.964 |

By mean NME, checkpoint-500 was selected for fixed test40:

| K | Checkpoint | Eval subset | n | Mean | Median | Success <8 | Jaw mean | Mouth mean |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 100 | checkpoint-500 | test40 fixed even | 40 | 8.447 | 7.251 | 60.0 | 14.382 | 7.743 |
| 200 | checkpoint-500 | test40 fixed even | 40 | 8.252 | 6.560 | 65.0 | 13.838 | 7.632 |
| 200 | checkpoint-1000 | test40 fixed even | 40 | 7.953 | 6.759 | 67.5 | 13.198 | 7.409 |
| 400 | checkpoint-1000 | test40 fixed even | 40 | 7.857 | 6.591 | 65.0 | 13.117 | 7.346 |

Decision:

- K100 direct-LoRA is now a valid corrected pilot, but it is weaker than
  K200/K400 on the same fixed-test40 subset.
- More K100 training is not obviously better: checkpoint-1000 improves median
  on balanced12 but worsens mean and jawline tail, so checkpoint-500 is the
  safer K100 pilot.
- The scaling signal is monotonic on fixed test40: K100 `8.447`, K200 `7.953`,
  K400 `7.857`.
- The bottleneck remains lower-face/jaw geometry; eyes are already low-error
  and are not driving the remaining CariFace gap.
