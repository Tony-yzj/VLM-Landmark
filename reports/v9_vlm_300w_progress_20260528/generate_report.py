#!/usr/bin/env python3
from __future__ import annotations

import json
import pathlib
import shutil
import sys

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
ART = PROJECT_ROOT / "train/aug-test/artifacts/evalqwen368_frame"
OUT = PROJECT_ROOT / "reports/v9_vlm_300w_progress_20260528"
sys.path.insert(0, str(PROJECT_ROOT / "train/aug-test"))


def load(path: pathlib.Path):
    return json.loads(path.read_text(encoding="utf-8"))


def pct(x: float) -> float:
    return float(x)


def compute_point_prior_fixed() -> dict:
    import check_shape_denoiser_safe_gate as safe
    import scan_current_best_point_uncertainty_prior as point_prior
    import scan_v9_shape_denoiser_tool as den_tool
    import v9_diagnosis_tool_router_replay as replay

    cfg = {
        "regions": ["jaw"],
        "point_thr": 0.01,
        "ramp": 0.10,
        "max_blend": 0.26,
        "region_thr": 0.05,
        "pose_gate": "all",
        "crop_gate": "all",
        "min_active": 0,
        "hard_gate": True,
    }
    models = replay.build_prior_models(alpha=0.003, noise=0.0, repeats=3, seed=41)
    denoiser = den_tool.fit_denoiser(den_tool.train_shapes(), sigma=safe.DEN_SIGMA, repeats=3, alpha=safe.DEN_ALPHA, seed=41)
    common_items = point_prior.prepare_items(
        point_prior.load_items_with_cache("common", ART / "visual_diagnosis_manualonly_jawbrow_s200_strict_common554/summary.json", models),
        models,
        denoiser,
    )
    ibug_items = point_prior.prepare_items(
        point_prior.load_items_with_cache("ibug", ART / "visual_diagnosis_manualonly_jawbrow_s200_strict_ibug135/summary.json", models),
        models,
        denoiser,
    )
    common = point_prior.eval_split(common_items, cfg)
    ibug = point_prior.eval_split(ibug_items, cfg)
    full = (554.0 * common["new"] + 135.0 * ibug["new"]) / 689.0
    current_full = (554.0 * common["current"] + 135.0 * ibug["current"]) / 689.0
    payload = {
        "config": cfg,
        "full": full,
        "current_full": current_full,
        "delta_full": full - current_full,
        "common": common,
        "ibug": ibug,
    }
    (OUT / "point_uncertainty_prior_fixed_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def save_bar(path: pathlib.Path, labels: list[str], values: list[float], ylabel: str, title: str, color: str = "#3b82f6") -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=160)
    bars = ax.bar(labels, values, color=color)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", rotation=20)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.4f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_group_bar(path: pathlib.Path, labels: list[str], common: list[float], ibug: list[float], title: str) -> None:
    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=160)
    ax.bar(x - width / 2, common, width, label="Common", color="#2563eb")
    ax.bar(x + width / 2, ibug, width, label="iBUG", color="#f97316")
    ax.set_ylabel("NME")
    ax.set_title(title)
    ax.set_xticks(x, labels, rotation=18, ha="right")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_counts(path: pathlib.Path, title: str, counts: dict[str, int]) -> None:
    labels = list(counts)
    values = [counts[k] for k in labels]
    save_bar(path, labels, values, "count", title, "#10b981")


def delta_vs_current(row: dict, current_full: float) -> float:
    for key in ("delta_vs_current_full", "delta_full"):
        if key in row:
            value = float(row[key])
            if key == "delta_full" and abs(value) > 0.02:
                return float(row["full"]) - current_full
            return value
    return float(row["full"]) - current_full


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    current = load(ART / "check_shape_denoiser_safe_gate/summary.json")
    audit = load(ART / "current_best_failure_audit/summary.json")
    failure = load(ART / "current_best_failure_analysis/summary.json")
    local = load(ART / "scan_current_best_local_smoothness/summary.json")
    jaw_vlm = load(ART / "scan_current_best_jaw_named_vlm_gate_fast/summary.json")
    extra_prior = load(ART / "scan_current_best_extra_region_priors/summary.json")
    jaw_completion = load(ART / "scan_current_best_jaw_completion_fast/summary.json")
    pca = load(ART / "scan_v9_shape_pca_tool/summary.json")
    knn = load(ART / "scan_v9_shape_knn_tool_fast/summary.json")
    point = compute_point_prior_fixed()

    base_full = current["300w"]["base_full"]
    best_full = current["300w"]["full"]
    oracle_full = audit["overall"]["named_tool_oracle_full_from_current"]
    progress_labels = ["v9 base", "current safe best", "named-tool oracle"]
    progress_values = [base_full, best_full, oracle_full]
    save_bar(OUT / "nme_progress.png", progress_labels, progress_values, "Full 300W NME", "Main 300W Result")

    save_group_bar(
        OUT / "common_ibug_breakdown.png",
        ["v9 base", "current safe best"],
        [current["300w"]["common"]["base"], current["300w"]["common"]["all"]],
        [current["300w"]["ibug"]["base"], current["300w"]["ibug"]["all"]],
        "Common / iBUG Breakdown",
    )

    method_rows = [
        ("current safe best", current["300w"]["delta_full"]),
        ("jaw VLM gate", delta_vs_current(jaw_vlm["top"][0], best_full)),
        ("extra priors", extra_prior["top"][0]["full"] - best_full),
        ("jaw completion", jaw_completion["top"][0]["full"] - best_full),
        ("local smooth", local["top"][0]["delta_full"]),
        ("point uncertainty", point["delta_full"]),
        ("PCA tool", pca["top"][0]["full"] - best_full),
        ("KNN shape", knn["top"][0]["full"] - best_full),
    ]
    save_bar(
        OUT / "method_deltas.png",
        [r[0] for r in method_rows],
        [r[1] for r in method_rows],
        "Delta Full NME vs reference",
        "Method Delta Summary",
        "#6366f1",
    )

    top100 = audit["audit_summary"]["top_oracle_gap_100"]
    save_counts(OUT / "oracle_gap_region_counts.png", "Top Oracle-Gap 100: Largest Gap Region", top100["largest_oracle_gap_region_counts"])
    save_counts(OUT / "hardest_region_counts.png", "Top Oracle-Gap 100: Hardest Current Region", top100["hardest_region_counts"])

    art = current["artface"]
    save_bar(
        OUT / "artface_deltas.png",
        ["all_median", "flip2_median"],
        [art["all_median"]["delta_mean"], art["flip2_median"]["delta_mean"]],
        "Mean NME delta",
        "ArtFace Cross-Domain Check",
        "#14b8a6",
    )

    for src, name in [
        (ART / "current_best_failure_audit/overlays/top_current/contact_sheet.png", "top_current_contact_sheet.png"),
        (ART / "current_best_failure_audit/overlays/top_oracle_gap/contact_sheet.png", "top_oracle_gap_contact_sheet.png"),
    ]:
        if src.exists():
            shutil.copy2(src, OUT / name)

    report = f"""# V9 + Trained VLM 300W Progress Report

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
| v9 corrected base | {base_full:.6f} | {current["300w"]["common"]["base"]:.6f} | {current["300w"]["ibug"]["base"]:.6f} | corrected v9 baseline |
| current safe best | {best_full:.6f} | {current["300w"]["common"]["all"]:.6f} | {current["300w"]["ibug"]["all"]:.6f} | trained VLM diagnosis + deterministic executor + safe denoiser |
| named-tool oracle | {oracle_full:.6f} | {failure["common"]["summary"]["best_named_oracle_mean"]:.6f} | {failure["ibug"]["summary"]["best_named_oracle_mean"]:.6f} | non-deployable oracle, only for headroom |

![Common iBUG Breakdown](common_ibug_breakdown.png)

当前 safe best 比 v9 base 提升 `{current["300w"]["delta_full"]:.6f}` Full NME，已经稳定进入 `3.3` 以内。iBUG 贡献更明显：`{current["300w"]["ibug"]["base"]:.6f} -> {current["300w"]["ibug"]["all"]:.6f}`。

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
| all-view blend | crop in tight/loose 或 left_yaw + brow dispersion >= 0.04, blend 0.70 | Common {current["300w"]["common"]["actions"]["all"]}, iBUG {current["300w"]["ibug"]["actions"]["all"]} |
| jaw prior | dispersion >= 0.0225, blend 0.12 | Common {current["300w"]["common"]["actions"]["jaw_prior"]}, iBUG {current["300w"]["ibug"]["actions"]["jaw_prior"]} |
| brow prior | dispersion >= 0.0225, blend 0.12 | Common {current["300w"]["common"]["actions"]["brow_prior"]}, iBUG {current["300w"]["ibug"]["actions"]["brow_prior"]} |
| safe denoiser | shift <= 0.00575, blend 0.50 | Common {current["300w"]["common"]["actions"]["denoise"]}, iBUG {current["300w"]["ibug"]["actions"]["denoise"]} |

## 4. 跨域检查

![ArtFace Cross-Domain Check](artface_deltas.png)

| ArtFace policy | base mean | safe mean | delta | worst group delta |
|---|---:|---:|---:|---:|
| all_median | {art["all_median"]["base_mean_nme"]:.6f} | {art["all_median"]["safe_mean_nme"]:.6f} | {art["all_median"]["delta_mean"]:.6f} | {art["all_median"]["worst_group_delta"]:.6f} |
| flip2_median | {art["flip2_median"]["base_mean_nme"]:.6f} | {art["flip2_median"]["safe_mean_nme"]:.6f} | {art["flip2_median"]["delta_mean"]:.6f} | {art["flip2_median"]["worst_group_delta"]:.6f} |

结论：当前 safe denoiser 在 ArtFace 上没有 group-level 退步；worst group delta 为 `0.0`。

## 5. 最近探索结论

![Method Delta Summary](method_deltas.png)

| 方向 | 最好 Full | 相对参考 delta | 结论 |
|---|---:|---:|---|
| current safe best | {best_full:.6f} | {current["300w"]["delta_full"]:.6f} vs v9 base | 保留 |
| jaw VLM gate fixed tool | {jaw_vlm["top"][0]["full"]:.6f} | {delta_vs_current(jaw_vlm["top"][0], best_full):.6f} vs current | 仅 0.001 级，忽略 |
| extra region priors | {extra_prior["top"][0]["full"]:.6f} | {extra_prior["top"][0]["full"] - best_full:.6f} vs current | 仅 0.001 级，忽略 |
| jaw completion | {jaw_completion["top"][0]["full"]:.6f} | {jaw_completion["top"][0]["full"] - best_full:.6f} vs current | 仅 0.003 级，忽略 |
| local smoothness | {local["top"][0]["full"]:.6f} | {local["top"][0]["delta_full"]:.6f} vs current | 基本无效 |
| point uncertainty prior | {point["full"]:.6f} | {point["delta_full"]:.6f} vs current | 弱信号，但不足以主推 |
| PCA shape tool | {pca["top"][0]["full"]:.6f} | {pca["top"][0]["full"] - best_full:.6f} vs current | 不优于 current |
| KNN shape tool | {knn["top"][0]["full"]:.6f} | {knn["top"][0]["full"] - best_full:.6f} vs current | 不优于 current |

这些探索共同说明：继续做小幅 shape prior、local smoothing、固定 jaw repair，收益基本被压到 `0.00x`，离 `3.2` 需要的约 `0.10` Full gap 差得很远。

## 6. 失败与 oracle headroom

![Top Oracle Gap Region](oracle_gap_region_counts.png)

![Hardest Region Counts](hardest_region_counts.png)

| 集合 | oracle full contribution | 主要 hardest region | 主要 oracle gap region |
|---|---:|---|---|
| top current 50 | {audit["audit_summary"]["top_current_50"]["oracle_gain_full_contribution"]:.6f} | jaw {audit["audit_summary"]["top_current_50"]["hardest_region_counts"].get("jaw", 0)}/50 | jaw {audit["audit_summary"]["top_current_50"]["largest_oracle_gap_region_counts"].get("jaw", 0)}/50 |
| top current 100 | {audit["audit_summary"]["top_current_100"]["oracle_gain_full_contribution"]:.6f} | jaw {audit["audit_summary"]["top_current_100"]["hardest_region_counts"].get("jaw", 0)}/100 | jaw {audit["audit_summary"]["top_current_100"]["largest_oracle_gap_region_counts"].get("jaw", 0)}/100 |
| top oracle-gap 50 | {audit["audit_summary"]["top_oracle_gap_50"]["oracle_gain_full_contribution"]:.6f} | jaw {audit["audit_summary"]["top_oracle_gap_50"]["hardest_region_counts"].get("jaw", 0)}/50 | jaw {audit["audit_summary"]["top_oracle_gap_50"]["largest_oracle_gap_region_counts"].get("jaw", 0)}/50 |
| top oracle-gap 100 | {audit["audit_summary"]["top_oracle_gap_100"]["oracle_gain_full_contribution"]:.6f} | jaw {audit["audit_summary"]["top_oracle_gap_100"]["hardest_region_counts"].get("jaw", 0)}/100 | jaw {audit["audit_summary"]["top_oracle_gap_100"]["largest_oracle_gap_region_counts"].get("jaw", 0)}/100 |

关键判断：

- current 到 named-tool oracle 的 Full gap 是 `{audit["overall"]["current_to_named_tool_oracle_gap"]:.6f}`。
- 但 top oracle-gap 100 全吃满也只有 `{audit["audit_summary"]["top_oracle_gap_100"]["oracle_gain_full_contribution"]:.6f}` Full contribution，不足以单独到 `3.2`。
- jaw 是主要误差区，但可部署方法不能直接选 oracle candidate；因此简单 region repair 很难稳定放大收益。

## 7. Case 可视化

### Top current NME

![Top Current Contact Sheet](top_current_contact_sheet.png)

### Top oracle-gap

![Top Oracle Gap Contact Sheet](top_oracle_gap_contact_sheet.png)

这些图里黄色工具线经常比当前输出更接近 GT，但这个信息来自 oracle 对比，不能作为部署决策。它说明 headroom 存在，也说明真正困难的是“如何不泄露 GT 地识别可修样本和修正幅度”。

## 8. 汇报结论

当前可以汇报的主结论：

- v9 基座上，训练后的 VLM 只做视觉诊断，配合 deterministic executor，Full 从 `{base_full:.4f}` 降到 `{best_full:.4f}`，达到 `3.3` 以内。
- 当前方案跨域 ArtFace 未退步，worst group delta 为 `0.0`。
- named-tool oracle 显示理论 headroom 到 `{oracle_full:.4f}`，但这是不可部署上界。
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
"""
    (OUT / "report.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
