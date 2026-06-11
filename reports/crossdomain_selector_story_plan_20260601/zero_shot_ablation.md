# Zero-Shot Ablation Snapshot

Date: 2026-06-01

All numbers below use existing artifacts; no ArtFace/CariFace target-domain labels were used by the current latest method.

## Local Ablation Ladder

| Stage | Uses trained selector? | Executor / aggregation | Target labels | Target unlabeled | Main evidence |
|---|---|---|---:|---:|---|
| base coordinate model | no | single/base route | 0 | 0 | raw source-domain model; current 300W raw mean `3.834` in the latest report |
| flip2 median | no | deterministic test-time flip aggregation | 0 | 0 | ArtFace safe flip2 median `4.363`; CariFace strict flipmedian2 `8.227` |
| trained selector standalone | yes, direct route/controller | selector chooses route directly | 0 | 0 | 300W Common `3.378`, iBUG `6.258`, ArtFace `4.472`; worse than controlled executor |
| diagnosis executor | yes, visual diagnosis only | deterministic executor consumes diagnosis | 0 | 0 | 300W Full `3.351` before final conservative prior/denoiser |
| final strict/safe executor | yes, diagnosis only | flip/median + guarded prior/denoiser | 0 | 0 | 300W Full `3.300`, ArtFace `4.363`, CariFace `8.227` |
| current executor + gated shape repair diagnostic | yes, diagnosis only | current executor plus bounded mouth-shape repair action | 0 | 0 | CariFace current-poststage replay `8.393 -> 8.351`; still worse than strict flipmedian2, diagnostic only |
| strict flip2 + split Qwen3 grounding repair | diagnosis gate + Qwen3VL evidence | strict flip2 plus hard-shape risk gate, split mouth/chin grounding, bounded repair | 0 | 0 | CariFace strict flip2 replay `8.217 -> 8.205` on n=785; early small zero-shot executor gain |
| strict flip2 + mouth-box/CV edge repair | diagnosis gate + Qwen3VL/CV evidence | strict flip2 plus Qwen mouth box and quality-gated CV edge jawline repair | 0 | 0 | current best zero-shot visual-repair ablation `8.217 -> 8.196` on n=785; still too small to solve CariFace |

## Source Domain Retention

| Method / Run | 300W Full | Common | iBUG | Notes |
|---|---:|---:|---:|---|
| raw current coordinate model | 3.834 | - | - | latest report raw no-aggregation number; not the final pipeline |
| r91 + aug_r32 base route | 3.351 | 2.896 | 5.214 | report baseline before final diagnosis executor |
| current latest | 3.300 | 2.860 | 5.104 | diagnosis executor + conservative prior/denoiser |
| direct trained selector standalone | - | 3.378 | 6.258 | worse than controlled diagnosis executor |

Interpretation: the trained selector should not be sold as an unconstrained policy controller. It works better as a visual diagnosis module whose output is consumed by a deterministic executor.

## Cross-Domain Zero-Shot

| Dataset | Run / Policy | n | Mean NME | Median NME | Notes |
|---|---|---:|---:|---:|---|
| ArtFace | safe flip2 median / latest NME-best | 160 | 4.363 | 3.926 | no ArtFace training labels |
| ArtFace | `v9_augr32_39000_artface160` | 160 | 4.472 | 4.100 | selector standalone route from local summary |
| ArtFace | `full160_artface_v6_current_qwen3_68_20260520` | 160 | 4.555 | 3.961 | older full160 variant |
| CariFace | strict flipmedian2 | 785 | 8.227 | 7.292 | report's NME-best zero-shot |
| CariFace | strict flip2 + split Qwen3 grounding repair | 785 | 8.205 | 7.261 | Qwen3VL mouth/chin evidence on 113 hard-shape candidates; zero target labels |
| CariFace | strict flip2 + mouth-box/CV edge repair | 785 | 8.196 | 7.250 | current best zero-shot visual-repair ablation; zero target labels |
| CariFace | current poststage final | 799 | 8.404 | 7.352 | diagnosis executor + prior/denoiser on all cached rows |
| CariFace | current poststage + gated shape repair | 799 | 8.351 | 7.314 | added as executor action; fixed mouth-width repair improves poststage by `-0.042` but does not beat strict flipmedian2 |
| CariFace | current poststage + split Qwen3 grounding repair | 799 | 8.377 | 7.336 | improves current poststage by `-0.016`, but strict flip2 base remains stronger |
| CariFace | all-view/tool oracle | 799 | 8.177 | 7.211 | GT oracle over existing no-training tools; diagnostic only |

Interpretation: ArtFace is already a strong zero-shot story. CariFace still needs target-domain shape adaptation for a large gain, but the split Qwen3 grounding repair is a useful pipeline ablation: it gives a small positive gain on the strongest strict flip2 zero-shot base without target labels. Blind geometric repair is not enough; the safer story is diagnosis-triggered visual evidence plus bounded executor repair.

## Selector Framing

Do not frame the trained selector as a direct landmark policy or a direct view-selection policy. The clean framing is:

> source-trained coordinate model + trained visual diagnosis selector + deterministic executor + few-shot domain adapter

The ablation supports this because direct trained-selector routing underperforms the controlled executor on 300W and ArtFace, while the diagnosis/executor path preserves 300W and gives the strongest current ArtFace zero-shot number.

## CariFace Error Decomposition

| Region | Mean NME | Median | P95 |
|---|---:|---:|---:|
| jaw | 12.94 | 10.74 | 28.92 |
| mouth | 8.26 | 6.68 | 17.87 |
| brow | 8.21 | 7.51 | 13.79 |
| inner | 6.87 | 6.03 | 12.50 |
| nose | 6.32 | 5.26 | 12.09 |
| eyes | 3.85 | 3.32 | 7.61 |

This supports the story that the remaining cross-domain gap is a structured deformation problem, not simply a bad-view problem.
