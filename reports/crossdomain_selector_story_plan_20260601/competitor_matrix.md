# Competitor Matrix

Date: 2026-06-11

This table separates four resources that are easy to conflate: target labels, target unlabeled images, generated synthetic samples, and whether the source model is changed. The current paper-facing claim should be resource-aware, not a single mixed leaderboard.

## Main Resource Table

| Method | Setting | Source labels | Target labels | Target unlabeled | Synthetic / extra data | 300W Full | ArtFace NME | CariFace NME | FR10 / AUC10 | Positioning |
|---|---|---:|---:|---:|---|---:|---:|---:|---|---|
| STAR | 0-label source-only baseline | real-face landmark datasets | 0 | 0 | none in stylized eval table | - | 6.20 | 7.16 | ArtFace 13.21 / 0.5142; CariFace 13.73 / 0.3875 | strong source-only baseline from the diffusion synthetic comparison table |
| HeLPNet | source-only architecture | WFLW / 300W / COFW benchmarks | 0 | 0 | none for ArtFace/CariFace | reported on standard benchmarks | - | - | - | do not attribute the old `4.64 / 5.54` row to HeLPNet; true HeLPNet is a 2025 general face-alignment architecture |
| FoA | style augmentation | 300W-style labeled faces | 0 landmark labels | 0 target face labels | about 84k WikiArt/non-portrait style images | - | 4.69 | 8.26 | ArtFace 3.75 / 0.5388; CariFace 22.31 / 0.2997 | strong for artwork texture, weak for caricature shape deformation |
| ArtFacePoints | artwork-domain specialized | ArtFace train split | ArtFace train labels | 0 | local part refinement | - | 6.50 | 12.04 | ArtFace 10.62 / 0.4573; CariFace 44.41 / 0.1476 | artwork method, not suitable for extreme caricature transfer |
| CFW / DA | 0 target labels + target images | 3148 labeled 300W | 0 | 3372 unlabeled CariFace | conditional face warping / pseudo labels | 3.20 | - | 7.70 | - | strongest comparison when unlabeled target images are allowed; not pure zero-shot |
| Diffusion synthetic multi-domain | few-shot target labels + synthetic expansion | FFHQ first-stage and mixed data | 112 ArtFace + 100 CariFace inside 984-image small multi-domain set | optional generated/style resources | 10000 generated samples | - | 4.64 | 5.54 | ArtFace 2.26 / 0.5548; CariFace 6.29 / 0.4838 | key few-shot competitor; same-order CariFace labels but much heavier generation/data pipeline |
| CariFace supervised | full target supervision | optional source | 6240 CariFace train | 0 | none required | - | - | 4.54 | CariFace 0.71 / 0.5477 | full-supervised upper bound, not a few-shot baseline |
| Ours zero-shot diagnosis executor | pure zero-shot | 300W train + aug_r32 + source/manual diagnosis SFT | 0 | 0 | 300W shape prior + synthetic noise denoiser only | 3.300 | 4.363 | 8.227 | ArtFace 2.50 / 0.5669; CariFace 20.64 / 0.2651 | clean zero-shot claim: ArtFace strong, 300W retained, CariFace gap diagnosed |
| Ours zero-shot visual repair ablation | pure zero-shot + inference-time visual evidence | same source model | 0 | 0 | Qwen3-VL mouth/chin/face evidence + CV edge executor; no target training | protected path unchanged | 4.363 protected | 8.196 | CariFace 20.51 / 0.2661 | small controlled gain; useful as pipeline ablation, not the main CariFace solution |
| Ours stable/Qwen OOF blend | few-shot labels only | unchanged source model | K=100 / 200 official CariFace train labels | 0 | no image generation; Qwen3-VL only supplies coarse features | source model unchanged | - | 7.424 / 7.101 | FR10 15.77 / 13.52; AUC10 0.3255 / 0.3491 | main paper-facing CariFace few-shot labels-only result |
| Ours K400 scaling | supplementary labels-only scaling | unchanged source model | 398 cached official CariFace train labels | 0 | no image generation; Qwen3-VL coarse features | source model unchanged | - | 7.025 | FR10 13.27; AUC10 0.3543 | supplementary only; beats STAR numerically but uses about 400 target labels |
| Ours K400 direct LoRA + executor | supplementary labels-only scaling | 300W aug_r32 source model | about 400 official CariFace train labels | 0 | no image generation; p025 flip2 executor | source model continued with target labels | - | 6.819 | FR10 9.94; P95 11.842 | current strongest labels-only scaling point; not the low-label headline |

## Internal Ablation Table

| Variant | Target labels | Mean | Median | P95 | FR10 | AUC@10 | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| Official full-face residual | K=25 / 50 / 100 / 200 | 7.668 / 7.535 / 7.454 / 7.224 | 6.601 / 6.565 / 6.496 / 6.317 | 14.240 / 14.064 / 14.070 / 13.390 | 17.40 / 16.15 / 15.64 / 13.39 | 0.3128 / 0.3182 / 0.3231 / 0.3394 | baseline labels-only curve |
| Region-wise stable residual | K=100 / 200 / 400 | 7.432 / 7.148 / 7.046 | 6.490 / 6.246 / 6.222 | 13.994 / 13.232 / 13.264 | 15.77 / 14.02 / 13.27 | 0.3246 / 0.3462 / 0.3530 | strong stable branch |
| Qwen-feature residual | K=100 / 200 / 400 | 7.431 / 7.143 / 7.050 | 6.444 / 6.257 / 6.154 | 14.295 / 13.639 / 13.095 | 15.64 / 13.77 / 13.14 | 0.3250 / 0.3463 / 0.3523 | improves mean only slightly; useful for blending |
| Stable/Qwen OOF blend | K=100 / 200 / 400 | 7.424 / 7.101 / 7.025 | 6.444 / 6.212 / 6.166 | 14.191 / 13.411 / 13.252 | 15.77 / 13.52 / 13.27 | 0.3255 / 0.3491 / 0.3543 | current main K100/K200 and supplementary K400 |
| Direct aug_r32 LoRA fixed-test40 | K=100 / 200 / 400 | 8.447 / 7.953 / 7.857 | 7.251 / 6.759 / 6.591 | - | - | - | corrected target-only pilot curve; fixed subset only |
| Direct aug_r32 LoRA + p025 flip2 | K=400 official full | 6.819 | 5.879 | 11.842 | 9.94 | - | strongest legal labels-only scaling point so far; K100/K200 official full pending |
| Second-stage meta residual | K=100 / 200 | 7.424 / 7.101 | 6.444 / 6.212 | 14.191 / 13.411 | 15.77 / 13.52 | 0.3255 / 0.3491 | selected shrink `0`; no legal gain |
| Refinement / tail trick queue | K=100 / 200 | 7.442 / 7.179 | 6.491 / 6.245 | 14.069 / 13.341 | 16.02 / 13.64 | 0.3235 / 0.3439 | worse than stable/Qwen blend; negative ablation |
| High-label scaling diagnostic | K=800 / 1600 | 6.912 / 6.837 region-wise | 6.130 / - | 12.964 / - | 12.77 / 12.27 | 0.3620 / 0.3664 | not a headline result; shows labels-only adaptation saturates above diffusion synthetic |

## Resource Tiers

| Tier | Target labels | Target images at train time | Synthetic expansion | Main comparisons |
|---|---:|---:|---:|---|
| Pure zero-shot | 0 | 0 | 0 | STAR / source-only; our ArtFace result is the cleanest claim |
| Unsupervised target adaptation | 0 | unlabeled target images | optional pseudo labels | CFW / DA |
| Few-shot labels only | K | K labeled target images | 0 | our stable/Qwen OOF blend |
| Few-shot + synthetic | K | K labeled target images plus generator data | generated images | diffusion synthetic |
| Full supervision | thousands | labeled target train split | optional | CariFace supervised upper bound |

## Interpretation

- The strong publishable zero-shot point is ArtFace: our `4.363` uses no ArtFace labels or target images and is better than the diffusion synthetic table's `4.64`.
- The CariFace zero-shot point is a diagnosis, not a win: `8.227` shows the source-trained coordinate model lacks exaggerated-shape coverage.
- The main CariFace labels-only result is K100/K200 `7.424 / 7.101`. K200 slightly beats STAR's `7.16`, but it uses 200 target labels, so it must not be sold as a zero-shot comparison.
- K400 residual `7.025` and direct-LoRA + executor `6.819` are supplementary scaling rows: extra labels still help, and model-level continuation is stronger than prediction-space residual at K400.
- Diffusion synthetic `5.54` remains much stronger when 10k generated samples are allowed.

## Source Checks

- CFW CVPR 2024 defines the setup as labeled real faces plus unlabeled stylized faces, reports 3148 labeled 300W and 3372 unlabeled CariFace in its DA setting, and reports `Ours` at 300W Full `3.20` and CariFace `7.70`: https://openaccess.thecvf.com/content/CVPR2024/papers/Liang_Generalizable_Face_Landmarking_Guided_by_Conditional_Face_Warping_CVPR_2024_paper.pdf
- Diffusion synthetic reports FFHQ first-stage training, a 984-image small multi-domain set with 112 ArtFace and 100 CariFace images, 10000 generated samples, and Table 1 numbers `4.64 / 5.54`: https://arxiv.org/pdf/2401.13191
- HeLPNet evaluates WFLW, 300W, and COFW, not ArtFace/CariFace in the stylized-domain table: https://www.sciencedirect.com/science/article/pii/S0925231225015322
