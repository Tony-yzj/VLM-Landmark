# Diagnosis-Guided Cross-Domain Face Landmarking

Date: 2026-06-11

## 1. Current Position

The current result should not be framed as "zero-shot CariFace solved." The clean story is:

> A source-trained Qwen3-VL coordinate model transfers strongly to ArtFace in zero-shot mode while preserving 300W. CariFace exposes an exaggerated-shape bottleneck that cannot be fixed by selector routing alone. A small labels-only, diagnosis-aware residual adapter with Qwen3-VL coarse visual features improves CariFace to K100/K200 `7.424 / 7.101` without target unlabeled images or synthetic expansion. Direct coordinate LoRA continuation is now a stronger labels-only scaling path: K400 plus the deterministic flip executor reaches `6.819` on the official CariFace test subset with two-view coverage. K100/K200 direct-LoRA full-test numbers are still pending, so the low-label headline remains the official residual result.

This is the defensible paper positioning:

- Strong zero-shot claim: ArtFace `4.363`, with no ArtFace labels or target images.
- Diagnostic failure claim: CariFace zero-shot `8.227` shows jaw/mouth/brow deformation remains outside the source model's shape coverage.
- Main few-shot labels-only claim: CariFace K100/K200 `7.424 / 7.101`.
- Supplementary scaling: residual K400 `7.025`; direct coordinate LoRA K400 + flip2 executor `6.819`, useful but not the main headline until K100/K200 full-test direct-LoRA numbers are filled.
- Direct-LoRA pilot curve on fixed test40: K100/K200/K400 `8.447 / 7.953 / 7.857`; this is a screening curve, not the official paper table.

## 2. Current Pipeline

```mermaid
flowchart LR
    accTitle: Current Landmark Pipeline
    accDescr: The source coordinate model produces landmarks, the selector produces diagnosis, and the few-shot adapter corrects target-domain shape bias without changing the source model.

    image["Input face image"]
    base["300W source coordinate model<br/>Qwen3-VL LoRA + aug_r32"]
    diagnosis["Visual diagnosis selector<br/>pose crop symmetry hard regions"]
    executor["Deterministic executor<br/>flip/view aggregation + priors"]
    qwen["Qwen3-VL coarse features<br/>mouth box chin point face box"]
    adapter["Few-shot residual adapter<br/>official CariFace train labels"]
    blend["Train-OOF stable/Qwen blend"]
    output["68 landmarks"]

    image --> base
    image --> diagnosis
    base --> executor
    diagnosis --> executor
    executor --> adapter
    qwen --> adapter
    adapter --> blend
    blend --> output

    classDef model fill:#dbeafe,stroke:#2563eb,stroke-width:1px,color:#1e3a5f
    classDef rule fill:#fef9c3,stroke:#ca8a04,stroke-width:1px,color:#713f12
    classDef out fill:#dcfce7,stroke:#16a34a,stroke-width:1px,color:#14532d

    class base,diagnosis,qwen,adapter model
    class executor,blend rule
    class output out
```

| Module | Training / Data | Role |
|---|---|---|
| Landmark base | Qwen3-VL coordinate LoRA; 300W train + aug_r32 | source-domain coordinate predictor |
| Diagnosis selector | source/manual diagnosis SFT; no ArtFace/CariFace labels | outputs visual diagnosis, not landmarks |
| Executor | no training | deterministic flip/view aggregation, guarded prior, denoiser |
| Qwen coarse localizer | Qwen3-VL-4B inference only | outputs `mouth_box`, `chin_point`, `face_box` as soft features |
| Residual adapter | official CariFace train_list K labels | learns target-shape correction in prediction space |
| Stable/Qwen OOF blend | train out-of-fold policy selection | blends stable residual and Qwen-feature residual without test-label policy selection |

## 3. Core Results

### 3.1 Zero-Shot and Source Retention

| Dataset | Setting | NME | Median | Note |
|---|---|---:|---:|---|
| 300W Full | current latest | 3.300 | 2.964 | source-domain protected |
| 300W Common | current latest | 2.860 | 2.744 | source-domain protected |
| 300W iBUG | current latest | 5.104 | 4.830 | still weaker than SOTA, but not degraded by cross-domain executor |
| ArtFace | zero-shot safe flip2 median | 4.363 | 3.926 | strongest clean zero-shot story |
| CariFace | zero-shot strict flipmedian2 | 8.227 | 7.292 | weak; used as failure diagnosis |
| CariFace | zero-shot visual repair ablation | 8.196 | 7.250 | small gain only |

Interpretation: the diagnosis/executor path preserves 300W and gives a strong ArtFace zero-shot number. CariFace needs target-shape adaptation; more routing/repair does not close the gap.

### 3.2 Official CariFace Few-Shot

Protocol: official `dataset/CariFace_dataset/train_list.txt` subsets to official `test_list.txt`; current test cache covers 799/800 images.

| Method | K labels | Mean | Median | P95 | FR10 | AUC@10 | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| full-face residual | 100 | 7.454 | 6.496 | 14.070 | 15.64 | 0.3231 | baseline |
| full-face residual | 200 | 7.224 | 6.317 | 13.390 | 13.39 | 0.3394 | baseline |
| stable region residual | 100 | 7.432 | 6.490 | 13.994 | 15.77 | 0.3246 | stable branch |
| stable region residual | 200 | 7.148 | 6.246 | 13.232 | 14.02 | 0.3462 | stable branch |
| Qwen-feature residual | 100 | 7.431 | 6.444 | 14.295 | 15.64 | 0.3250 | small mean gain, worse tail |
| Qwen-feature residual | 200 | 7.143 | 6.257 | 13.639 | 13.77 | 0.3463 | small mean gain, worse tail |
| stable/Qwen OOF blend | 100 | 7.424 | 6.444 | 14.191 | 15.77 | 0.3255 | main K100 |
| stable/Qwen OOF blend | 200 | 7.101 | 6.212 | 13.411 | 13.52 | 0.3491 | main K200 |
| stable/Qwen OOF blend | 400 | 7.025 | 6.166 | 13.252 | 13.27 | 0.3543 | supplementary scaling |

The clean curve is:

| Target labels | CariFace NME | Role |
|---:|---:|---|
| 0 | 8.227 | zero-shot diagnosis |
| 100 | 7.424 | main low-label result |
| 200 | 7.101 | main low-label result |
| 400 | 7.025 | supplementary scaling |

### 3.3 Direct Aug-R32 LoRA Continuation

The first table is a fast fixed-subset screening curve on
`test40_fixed_even.json`.  It is useful for checkpoint/config selection, but it
must not be mixed with official full-test numbers.

| Method | Target labels | Rehearsal | Checkpoint | Executor | Eval | n | Mean | Median | Jaw mean | Mouth mean | Note |
|---|---:|---:|---|---|---|---:|---:|---:|---:|---:|---|
| aug_r32 raw | 0 | 0 | source | single view | test40 fixed | 40 | 9.547 | 7.666 | - | - | direct model before CariFace adaptation |
| direct LoRA | 100 | 0 | 500 | single view | test40 fixed | 40 | 8.447 | 7.251 | 14.382 | 7.743 | target-only gentle aug; selected by balanced12 |
| direct LoRA | 200 | 0 | 1000 | single view | test40 fixed | 40 | 7.953 | 6.759 | 13.198 | 7.409 | target-only gentle aug |
| direct LoRA | 400 | 0 | 1000 | single view | test40 fixed | 40 | 7.857 | 6.591 | 13.117 | 7.346 | target-only gentle aug |
| direct LoRA | 400 | 0 | 1000 | p025 flip2 median | test40 fixed | 40 | 7.306 | 6.103 | - | - | deterministic executor applied to fine-tuned checkpoint |
| direct LoRA | 1000 | 0 | 2000 | single view | test40 fixed | 40 | 7.347 | 6.145 | - | - | high-label diagnostic only |
| direct LoRA | 1000 | 0 | 2000 | p025 flip2 median | test40 fixed | 40 | 6.781 | 5.796 | - | - | high-label diagnostic only |

The K100 checkpoint-selection check was:

| K | Checkpoint | Eval | n | Mean | Median | Jaw mean | Decision |
|---:|---|---|---:|---:|---:|---:|---|
| 100 | 500 | balanced12 | 12 | 9.626 | 7.808 | 16.500 | selected by mean |
| 100 | 1000 | balanced12 | 12 | 9.962 | 7.528 | 17.689 | worse mean and jaw tail |

The official full-test direct-LoRA result currently exists only for K400:

| Method | Target labels | Checkpoint | Executor | Official test coverage | Mean | Median | P90 | P95 | FR10 | Note |
|---|---:|---|---|---|---:|---:|---:|---:|---:|---|
| direct LoRA | 400 | 1000 | p025 flip2 median | strict two-view n=785/800 | 6.819 | 5.879 | 9.978 | 11.842 | 9.94 | current strongest labels-only scaling point |

Interpretation: direct coordinate LoRA is no longer a discarded path once the
checkpoint and evaluation cache are verified.  On fixed test40 the corrected
target-only curve is monotonic from K100 to K400: `8.447 -> 7.953 -> 7.857`.
The executor still matters: p025 flip2 improves fine-tuned checkpoints
(`7.857 -> 7.306` for K400 and `7.347 -> 6.781` for K1000 on fixed test40).
The K400 official full result confirms the direction: `7.025 -> 6.819` versus
the K400 stable/Qwen residual row.  Coverage detail: 800 cache files, 785
dual-view strict samples, 14 single-view samples, and 1 complete view failure.
The remaining direct-LoRA gap is still lower-face/jaw geometry; eyes are not
the main error source.

## 4. Comparison Framing

| Method | CariFace | ArtFace | Target labels | Target unlabeled | Synthetic | Fair reading |
|---|---:|---:|---:|---:|---:|---|
| STAR | 7.16 | 6.20 | 0 | 0 | 0 | strong source-only baseline |
| FoA | 8.26 | 4.69 | 0 landmark labels | 0 target face labels | style data | ArtFace-oriented style augmentation |
| CFW / DA | 7.70 | - | 0 | 3372 CariFace | pseudo / warping | target-unlabeled adaptation, not pure zero-shot |
| Diffusion synthetic | 5.54 | 4.64 | 100 CariFace + 112 ArtFace inside small set | optional resources | 10000 generated | stronger, but uses synthetic expansion |
| CariFace supervised | 4.54 | - | 6240 | 0 | 0 | full-supervised upper bound |
| Ours zero-shot | 8.227 | 4.363 | 0 | 0 | 0 | ArtFace strong, CariFace weak |
| Ours K100 | 7.424 | - | 100 | 0 | 0 | labels-only few-shot |
| Ours K200 | 7.101 | - | 200 | 0 | 0 | lower NME than STAR, but not zero-shot |
| Ours K400 residual | 7.025 | - | about 400 | 0 | 0 | supplementary scaling |
| Ours K400 direct LoRA + executor | 6.819 | - | about 400 | 0 | 0 | current strongest labels-only scaling point |

How to state it:

- ArtFace: ours is strong in pure zero-shot, `4.363` vs diffusion synthetic table `4.64`.
- CariFace zero-shot: ours is not strong, `8.227`.
- CariFace labels-only: K100/K200 `7.424 / 7.101` improves substantially without unlabeled target images or synthetic data.
- STAR comparison: K200 and both K400 variants are numerically below STAR `7.16`, but use target labels, so this is not a zero-shot win.
- CFW comparison: direct K400 `6.819` is below CFW `7.70` without target unlabeled images, but it uses supervised CariFace train labels.
- Diffusion comparison: diffusion synthetic `5.54` remains much better, but uses a generation pipeline and 10k synthetic samples.

## 5. What Failed and Why It Matters

| Attempt | Result | Decision |
|---|---:|---|
| Qwen/CV zero-shot visual repair | `8.227 -> 8.196` | too small to be the main solution |
| Direct Qwen3-VL jawline grounding | unstable | Qwen is useful for coarse features, not precise landmark repair |
| CV edge jawline repair | `8.217 -> 8.210`; combo `8.196` | tiny conservative gain |
| Direct coordinate LoRA continuation | fixed-test40 K100/K200/K400 gives `8.447/7.953/7.857`; official K400 reaches `6.819` with p025 flip2 executor | strongest current CariFace labels-only scaling result, but K100/K200 full-test still pending |
| Region-wise blend over stable/Qwen | K100 `7.426`, K200 `7.107` | not better than global blend |
| Second-stage meta residual | selected shrink `0` | no legal gain |
| Tail/refinement queue | K100 `7.442`, K200 `7.179` | worse than stable/Qwen blend |
| K400 residual scaling | `7.101 -> 7.025` | real but small; prediction-space residual adaptation is flattening |

This negative evidence is important. It supports the claim that the remaining CariFace gap is not just bad routing or missing post-processing. The source coordinate model does not produce enough high-quality exaggerated-shape candidates, and prediction-space correction starts to saturate.

## 6. Recommended Paper Story

Use this framing:

> Diagnosis-Guided Cross-Domain Face Landmarking combines a source-trained coordinate model, a trained visual diagnosis selector, a deterministic executor, and a few-shot domain-shape adapter. The selector is not a landmark predictor; it identifies failure factors and exposes stable features for controlled execution and target-shape adaptation.

Claims to make:

1. Source retention: 300W Full `3.300`, Common `2.860`, iBUG `5.104`.
2. Strong zero-shot ArtFace: `4.363` without ArtFace labels or target images.
3. CariFace diagnosis: zero-shot `8.227`, with jaw/mouth/brow deformation as the key bottleneck.
4. Labels-only adaptation: official CariFace K100/K200 `7.424 / 7.101`, no target unlabeled images, no synthetic expansion.
5. Resource-aware comparison: diffusion synthetic is stronger at `5.54`, but uses 10k generated samples; CFW uses 3372 unlabeled CariFace; our K100/K200 setting is labels-only. The new direct-LoRA K400 `6.819` is a stronger supplementary label-scaling point, not a replacement for the low-label headline yet.

Claims to avoid:

- Do not say CariFace zero-shot is solved.
- Do not compare K200 directly against STAR as if both were zero-shot.
- Do not describe Qwen3-VL as a precise landmark repair model.
- Do not make K400 the main headline until direct-LoRA K100/K200 full-test numbers are complete; K400 is useful as a scaling/result-ceiling row.

## 7. Next Experiments

Stop spending time on small prediction-space tricks unless they answer a specific reviewer concern. The useful next directions are:

1. Finish official full-test direct-LoRA K100/K200 so the low-label curve can be compared against the residual K100/K200 rows.
   - K100 fixed-test40 pilot: `8.447`, selected checkpoint-500.
   - K200 fixed-test40 pilot: `7.953`, checkpoint-1000.
   - Required next step: fresh p025 flip2 official full cache for K100/K200.
2. Synthetic caricature geometry/image expansion under K100/K200, to test whether the gap to diffusion synthetic is mainly data generation.
3. A true local refinement model, such as patch/heatmap refinement for jaw/mouth/brow, instead of coordinate-output continuation.
4. Better coarse lower-face localization or segmentation, only if it can be converted into stable features without hurting ArtFace/300W.

The current paper table should use:

- zero-shot: 300W `3.300`, ArtFace `4.363`, CariFace `8.227`;
- main few-shot: K100/K200 `7.424 / 7.101`;
- supplementary: residual K400 `7.025`, direct coordinate LoRA K400 `6.819`;
- negative ablations: visual repair `8.196`, meta residual no gain, refinement queue worse.
