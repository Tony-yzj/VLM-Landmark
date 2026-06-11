# V9 + Trained VLM 300W Progress Report

- generated_at: 2026-05-28
- current_best_summary: `train/aug-test/artifacts/evalqwen368_frame/check_shape_denoiser_safe_gate/summary.json`
- failure_audit_summary: `train/aug-test/artifacts/evalqwen368_frame/current_best_failure_audit/summary.json`
- protocol: 300W Full = 554 Common + 135 iBUG, NME normalized by eye distance in `eval_qwen3_68_patch` frame

## 1. 目标和约束

目标是从 v9 基座继续压低 300W Full NME，目标线是 `3.3` 以内，最好接近或低于 `3.2`。当前工作明确遵守这些约束：

- 不允许把 eval GT 泄露到可部署决策；GT 只用于评分、oracle 和失败分析。
- VLM 必须是训练后的模型，但不让 VLM 选择 candidate/view/tool。
- VLM 的角色限定为视觉状态诊断，例如 pose、crop、boundary/hard region；执行器是 deterministic。
- 跨域不能退步，尤其 ArtFace group-level 不能出现正向 worst group delta。

## 2. 当前最好结果

![Main 300W Result](nme_progress.png)

| 方法 | Full NME | Common | iBUG | 备注 |
|---|---:|---:|---:|---|
| v9 corrected base | 3.350548 | 2.896349 | 5.214447 | corrected v9 baseline |
| current safe best | 3.299917 | 2.860405 | 5.103545 | trained VLM diagnosis + deterministic executor + safe denoiser |
| named-tool oracle | 3.134398 | 2.718768 | 4.840021 | non-deployable oracle, only for headroom |

![Common iBUG Breakdown](common_ibug_breakdown.png)

当前 safe best 比 v9 base 提升 `-0.050631` Full NME，已经稳定进入 `3.3` 以内。iBUG 贡献更明显：`5.214447 -> 5.103545`。

## 3. 当前方法结构

```mermaid
flowchart LR
    accTitle: Current Safe Pipeline
    accDescr: The trained VLM diagnoses image state only. Candidate selection is not delegated to the VLM; deterministic modules produce the final landmarks.

    image["input image"]
    v9["v9 landmark cache"]
    vlm["trained VLM diagnosis<br/>pose / crop / hard regions"]
    gate["deterministic gate"]
    agg["all-view median blend"]
    prior["jaw/brow shape prior"]
    denoise["safe shape denoiser"]
    out["68 landmarks"]

    image --> v9
    image --> vlm
    v9 --> gate
    vlm --> gate
    gate --> agg
    agg --> prior
    prior --> denoise
    denoise --> out
```

当前 executor 配置：

| 组件 | 配置 | 触发规模 |
|---|---|---:|
| all-view blend | crop in tight/loose 或 left_yaw + brow dispersion >= 0.04, blend 0.70 | Common 57, iBUG 38 |
| jaw prior | dispersion >= 0.0225, blend 0.12 | Common 533, iBUG 135 |
| brow prior | dispersion >= 0.0225, blend 0.12 | Common 311, iBUG 129 |
| safe denoiser | shift <= 0.00575, blend 0.50 | Common 554, iBUG 110 |

## 4. 跨域检查

![ArtFace Cross-Domain Check](artface_deltas.png)

| ArtFace policy | base mean | safe mean | delta | worst group delta |
|---|---:|---:|---:|---:|
| all_median | 0.044478 | 0.044357 | -0.000121 | 0.000000 |
| flip2_median | 0.043735 | 0.043625 | -0.000110 | 0.000000 |

结论：当前 safe denoiser 在 ArtFace 上没有 group-level 退步；worst group delta 为 `0.0`。

## 5. 最近探索结论

![Method Delta Summary](method_deltas.png)

| 方向 | 最好 Full | 相对参考 delta | 结论 |
|---|---:|---:|---|
| current safe best | 3.299917 | -0.050631 vs v9 base | 保留 |
| jaw VLM gate fixed tool | 3.298455 | -0.001462 vs current | 仅 0.001 级，忽略 |
| extra region priors | 3.298815 | -0.001103 vs current | 仅 0.001 级，忽略 |
| jaw completion | 3.296389 | -0.003528 vs current | 仅 0.003 级，忽略 |
| local smoothness | 3.299594 | -0.000324 vs current | 基本无效 |
| point uncertainty prior | 3.297139 | -0.002779 vs current | 弱信号，但不足以主推 |
| PCA shape tool | 3.302605 | 0.002687 vs current | 不优于 current |
| KNN shape tool | 3.309119 | 0.009201 vs current | 不优于 current |

这些探索共同说明：继续做小幅 shape prior、local smoothing、固定 jaw repair，收益基本被压到 `0.00x`，离 `3.2` 需要的约 `0.10` Full gap 差得很远。

## 6. 失败与 oracle headroom

![Top Oracle Gap Region](oracle_gap_region_counts.png)

![Hardest Region Counts](hardest_region_counts.png)

| 集合 | oracle full contribution | 主要 hardest region | 主要 oracle gap region |
|---|---:|---|---|
| top current 50 | 0.027823 | jaw 43/50 | jaw 24/50 |
| top current 100 | 0.046250 | jaw 80/100 | jaw 41/100 |
| top oracle-gap 50 | 0.052640 | jaw 42/50 | jaw 37/50 |
| top oracle-gap 100 | 0.079684 | jaw 81/100 | jaw 69/100 |

关键判断：

- current 到 named-tool oracle 的 Full gap 是 `0.165519`。
- 但 top oracle-gap 100 全吃满也只有 `0.079684` Full contribution，不足以单独到 `3.2`。
- jaw 是主要误差区，但可部署方法不能直接选 oracle candidate；因此简单 region repair 很难稳定放大收益。

## 7. Case 可视化

### Top current NME

![Top Current Contact Sheet](top_current_contact_sheet.png)

### Top oracle-gap

![Top Oracle Gap Contact Sheet](top_oracle_gap_contact_sheet.png)

这些图里黄色工具线经常比当前输出更接近 GT，但这个信息来自 oracle 对比，不能作为部署决策。它说明 headroom 存在，也说明真正困难的是“如何不泄露 GT 地识别可修样本和修正幅度”。

## 8. 汇报结论

当前可以汇报的主结论：

- v9 基座上，训练后的 VLM 只做视觉诊断，配合 deterministic executor，Full 从 `3.3505` 降到 `3.2999`，达到 `3.3` 以内。
- 当前方案跨域 ArtFace 未退步，worst group delta 为 `0.0`。
- named-tool oracle 显示理论 headroom 到 `3.1344`，但这是不可部署上界。
- 最近多条非 selector / 非 view-selection 路线只有 `0.001~0.003` 量级收益，说明继续堆局部先验或修补工具很难到 `3.2`。
- 如果还要冲 `3.2`，下一步不应继续训练 VLM 去选 candidate/view/tool；更合理的是训练 VLM 做更可靠的 visibility / occlusion / boundary-state 诊断，再让 deterministic executor 用这些状态控制修正强度。

## 9. 附录：主要文件

| 文件 | 用途 |
|---|---|
| `check_shape_denoiser_safe_gate/summary.json` | 当前 best + ArtFace 跨域结果 |
| `current_best_failure_audit/summary.json` | 失败和 oracle headroom 审计 |
| `current_best_failure_audit/overlays/*/contact_sheet.png` | case 可视化 |
| `point_uncertainty_prior_fixed_summary.json` | 点级 uncertainty prior 固定最好配置复算 |
| `scan_current_best_local_smoothness/summary.json` | local smoothness 负结果 |
| `scan_current_best_jaw_named_vlm_gate_fast/summary.json` | fixed jaw tool 负结果 |
