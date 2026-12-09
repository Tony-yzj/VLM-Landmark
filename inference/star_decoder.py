"""Frozen STAR and the shared 68-point VLMark decoder."""

import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import torch


CONFIG = {
    "crop_factor": 1.20, "crop_y_shift": 0.0, "crop_policy": "current-max",
    "base_heatmap_threshold": 0.055, "base_coordinate_threshold": 0.08,
    "strong_global_threshold": 0.06, "strong_jaw_region_threshold": None,
    "base": {"source": "flip2", "trigger": "global", "mode": "anchor_refine", "alpha": 0.34, "rho_px": 6.0, "eta_px": 12.0, "region_thr": 0.12, "global_thr": 0.08, "min_conf": 0.0, "prior_beta": 0.05, "region_low_thr": None, "global_low_thr": None},
    "coordinate_candidate": {"global_threshold": 0.07, "region_threshold": 0.10, "weight": 0.20, "regions": ["jaw", "brow"], "available_geometries": "flip2 only"},
    "state": {"jaw_default_weight": 0.70, "jaw_need_weight": 0.70, "internal_weight": 0.70, "internal_radius": 5.0, "internal_region_threshold": 0.06, "internal_region_source": "explicit_deformation"},
    "strong_jaw": {"rho_normal": 5.0, "rho_tangent": 10.0, "prior_weight": 0.70, "expert_eta": 32.0},
    "strong_internal": {"rho_normal": 5.0, "rho_tangent": 5.0, "prior_weight": 0.70, "expert_eta": 24.0},
}


REGIONS = {
    "jaw": list(range(0, 17)),
    "brow": list(range(17, 27)),
    "nose": list(range(27, 36)),
    "eyes": list(range(36, 48)),
    "mouth": list(range(48, 68)),
}


FLIP2_KEYS = ("p025_b_f0", "p025_b_f1")


CHAINS = {
    "jaw": list(range(0, 17)),
    "left_brow": list(range(17, 22)),
    "right_brow": list(range(22, 27)),
    "nose_bridge": list(range(27, 31)),
    "nose_base": list(range(31, 36)),
}


YAW = {"left_yaw", "right_yaw", "large_yaw"}
DEFORMATION_REGIONS = {
    "elongated_chin": {"jaw"},
    "wide_jaw": {"jaw"},
    "asymmetric_face": {"jaw", "brow", "eyes"},
    "cheek_bulge": {"jaw"},
    "wide_mouth": {"mouth"},
    "large_open_mouth": {"mouth"},
    "large_mouth": {"mouth"},
    "mouth_shift": {"mouth"},
    "pursed_mouth": {"mouth"},
    "compressed_upper_face": {"brow", "eyes"},
    "oversized_nose": {"nose"},
    "wide_nose": {"nose"},
}


class GetCropMatrix:
    def __init__(self, image_size: int, target_face_scale: float, align_corners: bool = False):
        self.image_size = image_size
        self.target_face_scale = target_face_scale
        self.align_corners = align_corners

    def _compose_rotate_and_scale(self, angle, scale, shift_xy, from_center, to_center):
        cosv = math.cos(angle)
        sinv = math.sin(angle)
        fx, fy = from_center
        tx, ty = to_center
        acos = scale * cosv
        asin = scale * sinv
        return np.array(
            [
                [acos, -asin, tx - acos * fx + asin * fy + shift_xy[0]],
                [asin, acos, ty - asin * fx - acos * fy + shift_xy[1]],
                [0.0, 0.0, 1.0],
            ],
            np.float32,
        )

    def process(self, scale, center_w, center_h):
        to_w = self.image_size - 1 if self.align_corners else self.image_size
        to_h = self.image_size - 1 if self.align_corners else self.image_size
        scale_mu = self.image_size / (scale * self.target_face_scale * 200.0)
        return self._compose_rotate_and_scale(
            0.0,
            scale_mu,
            (0, 0),
            from_center=[center_w, center_h],
            to_center=[to_w / 2.0, to_h / 2.0],
        )


class StarAlignment:
    def __init__(self, model_path: Path, device_id: int, ckpt_dir: Path, star_root: Path):
        # The official STAR package imports the legacy SciPy integration name.
        import scipy.integrate

        if not hasattr(scipy.integrate, "simps"):
            scipy.integrate.simps = scipy.integrate.simpson
        sys.path.insert(0, str(star_root))
        from lib import utility

        self.input_size = 256
        self.target_face_scale = 1.0
        args = SimpleNamespace(
            config_name="alignment",
            data_definition="300W",
            ckpt_dir=str(ckpt_dir),
            image_dir="./",
            annot_dir="./",
        )
        self.config = utility.get_config(args)
        self.config.device_id = device_id
        os.makedirs(self.config.log_dir, exist_ok=True)
        os.makedirs(self.config.model_dir, exist_ok=True)
        utility.set_environment(self.config)
        self.config.init_instance()

        net = utility.get_net(self.config)
        checkpoint = torch.load(str(model_path), map_location="cpu" if device_id < 0 else None, weights_only=False)
        if "net" not in checkpoint:
            raise RuntimeError(f"STAR checkpoint has no 'net' key: {model_path}")
        net.load_state_dict(checkpoint["net"])
        net = net.to(self.config.device)
        net.eval()
        self.net = net
        self.cropper = GetCropMatrix(self.input_size, self.target_face_scale, align_corners=True)

    def denorm_points(self, points, align_corners=False):
        if align_corners:
            scale = torch.tensor([self.input_size - 1, self.input_size - 1], device=points.device).view(1, 1, 2)
            return (points + 1) / 2 * scale
        scale = torch.tensor([self.input_size, self.input_size], device=points.device).view(1, 1, 2)
        return ((points + 1) * scale - 1) / 2


def crop_from_bbox(
    bbox: list[float],
    factor: float,
    y_shift: float = 0.0,
    policy: str = "current-max",
) -> tuple[float, float, float]:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    w = max(x2 - x1, 1.0)
    h = max(y2 - y1, 1.0)
    if policy == "star-demo-min":
        # STAR demo.py converts a detector bbox to scale with the shorter side:
        # scale = min(x2 - x1, y2 - y1) / 200 * 1.05
        side = min(w, h)
    elif policy == "current-max":
        side = max(w, h)
    else:
        raise ValueError(f"Unknown crop policy: {policy}")
    center_w = (x1 + x2) * 0.5
    center_h = (y1 + y2) * 0.5 + y_shift * h
    scale = side * factor / 200.0
    return float(scale), float(center_w), float(center_h)


def crop_from_points(
    points: np.ndarray,
    factor: float,
    y_shift: float = 0.0,
    policy: str = "current-max",
) -> tuple[float, float, float]:
    x1, y1 = points.min(axis=0)
    x2, y2 = points.max(axis=0)
    return crop_from_bbox([x1, y1, x2, y2], factor=factor, y_shift=y_shift, policy=policy)


def aggregate(pred_map: dict[str, np.ndarray], mode: str) -> np.ndarray:
    if mode == "flip2":
        keys = [k for k in FLIP2_KEYS if k in pred_map]
        if not keys:
            keys = sorted(pred_map)[:1]
    elif mode == "all":
        keys = sorted(pred_map)
    else:
        raise ValueError(mode)
    return np.median(np.stack([pred_map[k] for k in keys], axis=0), axis=0)


def eye_norm(pred: np.ndarray) -> float:
    return float(np.linalg.norm(pred[36] - pred[45]))


def blend(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    return (1.0 - alpha) * a + alpha * b


def coordinate_disagreement(a: np.ndarray, b: np.ndarray, idxs: list[int] | None = None) -> float:
    aa = a if idxs is None else a[idxs]
    bb = b if idxs is None else b[idxs]
    return float(np.mean(np.linalg.norm(aa - bb, axis=1)) / max(eye_norm(a), 1e-6))


def apply_fixed_executor(star: np.ndarray, vlm_flip2: np.ndarray, vlm_all: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Reuse the fixed no-target 300W executor idea: weak global + region blend."""
    out = star.copy()
    actions: list[str] = []
    candidates = {"flip2": vlm_flip2, "all": vlm_all}
    global_source = min(candidates, key=lambda k: coordinate_disagreement(star, candidates[k]))
    global_vlm = candidates[global_source]
    if coordinate_disagreement(star, global_vlm) <= 0.07:
        out = blend(out, global_vlm, 0.20)
        actions.append(f"global_{global_source}")
    for region in ["jaw", "brow"]:
        idxs = REGIONS[region]
        source = min(candidates, key=lambda k: coordinate_disagreement(star, candidates[k], idxs))
        vlm = candidates[source]
        if coordinate_disagreement(star, vlm, idxs) <= 0.10:
            out[idxs] = blend(out[idxs], vlm[idxs], 0.20)
            actions.append(f"{region}_{source}")
    return out, actions


def disagreement(expert: np.ndarray, vlm: np.ndarray) -> float:
    denominator = max(float(np.linalg.norm(expert[36] - expert[45])), 1e-8)
    return float(np.mean(np.linalg.norm(vlm - expert, axis=1)) / denominator)


def point_transform(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    pts = np.concatenate([points.astype(np.float64), np.ones((points.shape[0], 1), dtype=np.float64)], axis=1)
    out = pts @ matrix.astype(np.float64).T
    return out[:, :2] / np.maximum(out[:, 2:3], 1e-8)


def crop_grid_for_heatmap(h: int, w: int, input_size: int) -> tuple[np.ndarray, np.ndarray]:
    # STAR decoder maps heatmap grid to [-1, 1], then denorm_points uses
    # ((coord + 1) * input_size - 1) / 2.  Use the same convention here.
    xs_norm = np.arange(w, dtype=np.float64) / max(w - 1, 1) * 2.0 - 1.0
    ys_norm = np.arange(h, dtype=np.float64) / max(h - 1, 1) * 2.0 - 1.0
    xs = ((xs_norm + 1.0) * input_size - 1.0) / 2.0
    ys = ((ys_norm + 1.0) * input_size - 1.0) / 2.0
    return np.meshgrid(xs, ys)


def in_band(value: float, low: float | None, high: float | None) -> bool:
    if low is not None and value < low:
        return False
    if high is not None and value > high:
        return False
    return True


def diagnosis_regions(diag: dict[str, Any]) -> set[str]:
    regions = {r for r in diag.get("hard_regions", []) if r in REGIONS}
    if diag.get("crop_status") in {"tight", "loose", "shifted"}:
        regions.update(["jaw", "brow"])
    if diag.get("pose") in {"left_yaw", "right_yaw", "large_yaw"}:
        regions.add("jaw")
    if diag.get("boundary_risk") in {"medium", "high"}:
        regions.add("jaw")
    if diag.get("symmetry_risk") in {"medium", "high"}:
        regions.add("brow")
    return regions


def local_snap_point(
    heatmap: np.ndarray,
    star_xy: np.ndarray,
    anchor_xy: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    rho_px: float,
    eta_px: float,
    mode: str,
    prior_beta: float,
) -> tuple[np.ndarray, float]:
    dist_anchor = np.sqrt((grid_x - anchor_xy[0]) ** 2 + (grid_y - anchor_xy[1]) ** 2)
    dist_star = np.sqrt((grid_x - star_xy[0]) ** 2 + (grid_y - star_xy[1]) ** 2)
    score = np.maximum(heatmap.astype(np.float64), 0.0)
    if mode == "heatmix":
        star_total = float(score.sum())
        if star_total <= 1e-8:
            star_prob = np.zeros_like(score)
        else:
            star_prob = score / star_total
        prior = np.exp(-0.5 * (dist_anchor / max(rho_px, 1e-6)) ** 2)
        prior_total = float(prior.sum())
        prior_prob = prior / max(prior_total, 1e-8)
        mixed = (1.0 - prior_beta) * star_prob + prior_beta * prior_prob
        total = float(mixed.sum())
        if total <= 1e-8:
            return star_xy.copy(), 0.0
        x = float((mixed * grid_x).sum() / total)
        y = float((mixed * grid_y).sum() / total)
        conf = float(mixed.max() / (star_prob.max() + 1e-8)) if float(star_prob.max()) > 0 else 0.0
        return np.asarray([x, y], dtype=np.float64), conf

    mask = (dist_anchor <= rho_px) & (dist_star <= eta_px)
    if not np.any(mask):
        if mode == "anchor_refine":
            return anchor_xy.copy(), 0.0
        return star_xy.copy(), 0.0

    local = np.where(mask, score, 0.0)
    total = float(local.sum())
    if total <= 1e-8:
        if mode == "anchor_refine":
            return anchor_xy.copy(), 0.0
        return star_xy.copy(), 0.0
    conf = float(local.max() / (score.max() + 1e-8)) if float(score.max()) > 0 else 0.0

    if mode == "anchor_refine":
        prior = np.exp(-0.5 * (dist_anchor / max(rho_px, 1e-6)) ** 2)
        local = np.where(mask, score * prior, 0.0)
        total = float(local.sum())
        if total <= 1e-8:
            return anchor_xy.copy(), 0.0
        local_xy = np.asarray(
            [
                float((local * grid_x).sum() / total),
                float((local * grid_y).sum() / total),
            ],
            dtype=np.float64,
        )
        refined = (1.0 - prior_beta) * anchor_xy + prior_beta * local_xy
        conf = float(local.max() / (score.max() + 1e-8)) if float(score.max()) > 0 else 0.0
        return refined, conf

    if mode == "argmax":
        y, x = np.unravel_index(int(np.argmax(local)), local.shape)
        return np.asarray([grid_x[y, x], grid_y[y, x]], dtype=np.float64), conf
    if mode == "softargmax":
        x = float((local * grid_x).sum() / total)
        y = float((local * grid_y).sum() / total)
        return np.asarray([x, y], dtype=np.float64), conf
    if mode == "posterior":
        prior = np.exp(-0.5 * (dist_anchor / max(rho_px, 1e-6)) ** 2)
        prior *= np.exp(-0.5 * (dist_star / max(eta_px, 1e-6)) ** 2)
        local = np.where(mask, score * prior, 0.0)
        total = float(local.sum())
        if total <= 1e-8:
            return star_xy.copy(), 0.0
        conf = float(local.max() / (score.max() + 1e-8)) if float(score.max()) > 0 else 0.0
        x = float((local * grid_x).sum() / total)
        y = float((local * grid_y).sum() / total)
        return np.asarray([x, y], dtype=np.float64), conf
    raise ValueError(mode)


def analyze_with_heatmap(
    aligner: StarAlignment,
    image_bgr: np.ndarray,
    scale: float,
    center_w: float,
    center_h: float,
) -> dict[str, Any]:
    matrix = aligner.cropper.process(float(scale), float(center_w), float(center_h))
    crop = cv2.warpPerspective(image_bgr, matrix, dsize=(aligner.input_size, aligner.input_size), flags=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(crop[np.newaxis, :]).float().permute(0, 3, 1, 2)
    tensor = tensor / 255.0 * 2.0 - 1.0
    tensor = tensor.to(aligner.config.device)
    with torch.no_grad():
        output, fusionmaps, landmarks = aligner.net(tensor)
    landmarks_crop = aligner.denorm_points(landmarks[0]).detach().cpu().numpy()[0].astype(np.float64)
    heatmap = fusionmaps[-1][0].detach().cpu().numpy().astype(np.float32)
    inv = np.linalg.inv(matrix)
    pred_orig = point_transform(landmarks_crop, inv)
    return {
        "pred_orig": pred_orig,
        "star_crop": landmarks_crop,
        "heatmap": heatmap,
        "matrix": matrix,
        "inv_matrix": inv,
    }


def apply_snap(
    star_orig: np.ndarray,
    star_crop: np.ndarray,
    heatmap: np.ndarray,
    vlm_orig: np.ndarray,
    matrix: np.ndarray,
    inv_matrix: np.ndarray,
    diag: dict[str, Any],
    cfg: dict[str, Any],
    input_size: int,
) -> tuple[np.ndarray, list[str], float]:
    vlm_crop = point_transform(vlm_orig, matrix)
    anchor_crop = (1.0 - cfg["alpha"]) * star_crop + cfg["alpha"] * vlm_crop
    out_crop = star_crop.copy()
    actions: list[str] = []
    confs: list[float] = []
    grid_x, grid_y = crop_grid_for_heatmap(heatmap.shape[1], heatmap.shape[2], input_size)

    if cfg["trigger"] == "global":
        regions = set(REGIONS)
    elif cfg["trigger"] == "diagnosis":
        regions = diagnosis_regions(diag)
    elif cfg["trigger"] == "consensus":
        disagreement = float(np.mean(np.linalg.norm(star_orig - vlm_orig, axis=1)) / max(eye_norm(star_orig), 1e-6))
        regions = set(REGIONS) if in_band(disagreement, cfg.get("global_low_thr"), cfg["global_thr"]) else set()
    elif cfg["trigger"] == "diagnosis_or_consensus":
        disagreement = float(np.mean(np.linalg.norm(star_orig - vlm_orig, axis=1)) / max(eye_norm(star_orig), 1e-6))
        regions = diagnosis_regions(diag)
        if in_band(disagreement, cfg.get("global_low_thr"), cfg["global_thr"]):
            regions.update(REGIONS)
    else:
        raise ValueError(cfg["trigger"])

    for region in regions:
        idxs = REGIONS[region]
        if cfg["region_thr"] is not None:
            rd = float(np.mean(np.linalg.norm(star_orig[idxs] - vlm_orig[idxs], axis=1)) / max(eye_norm(star_orig), 1e-6))
            if not in_band(rd, cfg.get("region_low_thr"), cfg["region_thr"]):
                continue
        region_alpha = cfg.get("region_alpha", {}).get(region, cfg["alpha"])
        region_anchor_crop = (1.0 - region_alpha) * star_crop + region_alpha * vlm_crop
        touched = 0
        for idx in idxs:
            snapped, conf = local_snap_point(
                heatmap[idx],
                star_crop[idx],
                region_anchor_crop[idx],
                grid_x,
                grid_y,
                cfg["rho_px"],
                cfg["eta_px"],
                cfg["mode"],
                cfg["prior_beta"],
            )
            if conf >= cfg["min_conf"]:
                out_crop[idx] = snapped
                confs.append(conf)
                touched += 1
        if touched:
            actions.append(region)
    out_orig = point_transform(out_crop, inv_matrix)
    return out_orig, actions, float(np.mean(confs)) if confs else 0.0


def local_frames(shape: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate local open-contour tangent and normal from an expert shape."""
    tangent = np.zeros_like(shape, dtype=np.float64)
    for indices in CHAINS.values():
        for local_index, point_index in enumerate(indices):
            if local_index == 0:
                previous, following = indices[0], indices[1]
            elif local_index == len(indices) - 1:
                previous, following = indices[-2], indices[-1]
            else:
                previous = indices[local_index - 1]
                following = indices[local_index + 1]
            direction = shape[following] - shape[previous]
            length = float(np.linalg.norm(direction))
            if length > 1e-8:
                tangent[point_index] = direction / length
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    return tangent, normal


def decode_point(
    heatmap: np.ndarray,
    expert_xy: np.ndarray,
    vlm_xy: np.ndarray,
    tangent: np.ndarray,
    normal: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    config: dict[str, Any],
) -> tuple[np.ndarray, dict[str, float]]:
    """Reweight an expert heatmap with an anisotropic VLM-centered prior."""
    score = np.maximum(np.asarray(heatmap, dtype=np.float64), 0.0)
    if float(score.max()) <= 1e-8:
        return expert_xy.copy(), {"shift": 0.0, "fallback": 1.0}

    offset_x = grid_x - vlm_xy[0]
    offset_y = grid_y - vlm_xy[1]
    tangent_offset = offset_x * tangent[0] + offset_y * tangent[1]
    normal_offset = offset_x * normal[0] + offset_y * normal[1]
    ellipse = (
        (normal_offset / float(config["rho_normal"])) ** 2
        + (tangent_offset / float(config["rho_tangent"])) ** 2
    )

    expert_distance = np.sqrt(
        (grid_x - expert_xy[0]) ** 2 + (grid_y - expert_xy[1]) ** 2
    )
    mask = expert_distance <= float(config["expert_eta"])
    if not np.any(mask):
        return expert_xy.copy(), {"shift": 0.0, "fallback": 1.0}

    log_posterior = np.log(score + 1e-12)
    log_posterior -= 0.5 * float(config["prior_weight"]) * ellipse
    log_posterior = np.where(mask, log_posterior, -np.inf)
    peak = float(np.max(log_posterior))
    if not np.isfinite(peak):
        return expert_xy.copy(), {"shift": 0.0, "fallback": 1.0}

    posterior = np.exp(log_posterior - peak)
    total = float(posterior.sum())
    if total <= 1e-12:
        return expert_xy.copy(), {"shift": 0.0, "fallback": 1.0}

    decoded = np.asarray(
        [
            float((posterior * grid_x).sum() / total),
            float((posterior * grid_y).sum() / total),
        ],
        dtype=np.float64,
    )
    return decoded, {
        "shift": float(np.linalg.norm(decoded - expert_xy)),
        "fallback": 0.0,
    }


def state_regions(state: dict[str, Any]) -> tuple[set[str], set[str]]:
    explicit: set[str] = set()
    for deformation in state.get("deformation_types") or []:
        explicit.update(DEFORMATION_REGIONS.get(str(deformation), set()))

    contextual: set[str] = set()
    difficult = state.get("visible_difficult_parts") or state.get("hard_regions") or []
    if isinstance(difficult, str):
        difficult = [difficult]
    contextual.update(str(region) for region in difficult if str(region) in REGIONS)
    if state.get("pose") in YAW:
        contextual.update({"jaw", "brow", "eyes"})
    if state.get("crop_status") in {"tight", "shifted"}:
        contextual.add("jaw")
    if state.get("boundary_risk") in {"medium", "high"}:
        contextual.add("jaw")
    if state.get("symmetry_risk") in {"medium", "high"}:
        contextual.update({"brow", "eyes"})
    if state.get("caricature_shape_risk") == "high" and not explicit:
        contextual.add("jaw")
    return explicit, contextual


def region_disagreement(expert: np.ndarray, vlm: np.ndarray, indices: list[int]) -> float:
    scale = max(float(np.linalg.norm(expert[36] - expert[45])), 1e-8)
    return float(np.mean(np.linalg.norm(vlm[indices] - expert[indices], axis=1)) / scale)


def decode_state_conditioned(
    base_orig: np.ndarray,
    expert_orig: np.ndarray,
    vlm_orig: np.ndarray,
    star_pack: dict[str, Any],
    state: dict[str, Any],
    config: dict[str, Any],
    input_size: int,
    jaw_region_threshold: float | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    base_crop = point_transform(base_orig, star_pack["matrix"])
    expert_crop = point_transform(expert_orig, star_pack["matrix"])
    vlm_crop = point_transform(vlm_orig, star_pack["matrix"])
    tangent, normal = local_frames(expert_crop)
    heatmap = star_pack["heatmap"]
    grid_x, grid_y = crop_grid_for_heatmap(
        heatmap.shape[1], heatmap.shape[2], input_size
    )
    explicit, contextual = state_regions(state)
    need_regions = explicit | contextual
    output_crop = base_crop.copy()
    actions: list[dict[str, Any]] = []

    jaw_disagreement = region_disagreement(expert_orig, vlm_orig, REGIONS["jaw"])
    jaw_weight = (
        float(config["jaw_need_weight"])
        if "jaw" in need_regions
        else float(config["jaw_default_weight"])
    )
    jaw_config = {
        "rho_normal": 5.0,
        "rho_tangent": 10.0,
        "prior_weight": jaw_weight,
        "expert_eta": 32.0,
    }
    jaw_accepted = jaw_region_threshold is None or jaw_disagreement <= jaw_region_threshold
    if jaw_accepted:
        for point_index in REGIONS["jaw"]:
            point, _ = decode_point(
                heatmap[point_index],
                expert_crop[point_index],
                vlm_crop[point_index],
                tangent[point_index],
                normal[point_index],
                grid_x,
                grid_y,
                jaw_config,
            )
            output_crop[point_index] = point
    actions.append(
        {
            "region": "jaw",
            "source": "always_active" if jaw_accepted else "rejected_by_locked_geometry",
            "weight": jaw_weight,
            "disagreement": jaw_disagreement,
        }
    )

    internal_weight = float(config["internal_weight"])
    internal_threshold = config["internal_region_threshold"]
    internal_regions = (
        explicit
        if config.get("internal_region_source", "explicit_deformation")
        == "explicit_deformation"
        else need_regions
    )
    if internal_weight > 0.0:
        for region in ["brow", "nose", "eyes", "mouth"]:
            if region not in internal_regions:
                continue
            indices = REGIONS[region]
            disagreement = region_disagreement(expert_orig, vlm_orig, indices)
            if internal_threshold is not None and disagreement > float(internal_threshold):
                actions.append(
                    {
                        "region": region,
                        "source": "state_rejected_by_geometry",
                        "disagreement": disagreement,
                    }
                )
                continue
            isotropic = {
                "rho_normal": float(config["internal_radius"]),
                "rho_tangent": float(config["internal_radius"]),
                "prior_weight": internal_weight,
                "expert_eta": 24.0,
            }
            for point_index in indices:
                point, _ = decode_point(
                    heatmap[point_index],
                    expert_crop[point_index],
                    vlm_crop[point_index],
                    np.asarray([1.0, 0.0]),
                    np.asarray([0.0, 1.0]),
                    grid_x,
                    grid_y,
                    isotropic,
                )
                output_crop[point_index] = point
            actions.append(
                {
                    "region": region,
                    "source": "explicit_deformation" if region in explicit else "visual_context",
                    "disagreement": disagreement,
                    "weight": internal_weight,
                }
            )

    prediction = point_transform(output_crop, star_pack["inv_matrix"])
    return prediction, {
        "explicit_regions": sorted(explicit),
        "contextual_regions": sorted(contextual),
        "actions": actions,
    }


def decode_one(image, native_expert, geometry_flip2, facial_state, aligner, config, native_pack=None):
    """Decode from the VLM-guided STAR crop or the native CariFace crop."""
    if native_pack is None:
        scale, cx, cy = crop_from_points(
            geometry_flip2, config["crop_factor"], config["crop_y_shift"], policy=config["crop_policy"]
        )
        pack = analyze_with_heatmap(aligner, image, scale, cx, cy)
        crop_expert = pack["pred_orig"]
        crop = {"scale": scale, "center_x": cx, "center_y": cy}
    else:
        pack = native_pack
        crop_expert = native_expert
        crop = None
    base_disagreement = disagreement(crop_expert, geometry_flip2)
    if base_disagreement <= config["base_heatmap_threshold"]:
        base, _, _ = apply_snap(crop_expert, pack["star_crop"], pack["heatmap"], geometry_flip2, pack["matrix"], pack["inv_matrix"], {}, config["base"], aligner.input_size)
        route = "heatmap_anchor_refine"
    elif base_disagreement <= config["base_coordinate_threshold"]:
        base, _ = apply_fixed_executor(crop_expert, geometry_flip2, geometry_flip2)
        route = "coordinate_flip2_candidate"
    else:
        base = geometry_flip2.copy()
        route = "vlm_flip2"
    strong_disagreement = disagreement(native_expert, geometry_flip2)
    prediction = base.copy()
    trace = None
    if strong_disagreement >= config["strong_global_threshold"]:
        prediction, trace = decode_state_conditioned(base, native_expert, geometry_flip2, pack, facial_state, config["state"], aligner.input_size, jaw_region_threshold=config["strong_jaw_region_threshold"])
    return prediction, crop_expert, base, {"base_disagreement": base_disagreement, "strong_disagreement": strong_disagreement, "base_route": route, "strong_trace": trace, "heatmap_crop": crop}
