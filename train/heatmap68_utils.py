import json
import os
from math import hypot

import numpy as np
import torch
from PIL import Image, ImageDraw


REGION_INDICES = {
    "jawline": list(range(0, 17)),
    "eyebrows": list(range(17, 27)),
    "nose": list(range(27, 36)),
    "eyes": list(range(36, 48)),
    "mouth": list(range(48, 68)),
}


def load_annotation(item, dataset_root):
    annotation_data = None
    lm_path = item.get("landmark_path")
    if lm_path is not None:
        if not os.path.isabs(lm_path):
            if os.path.exists(lm_path):
                lm_path = lm_path
            else:
                lm_path = os.path.join(dataset_root, lm_path)
        if os.path.exists(lm_path):
            try:
                annotation_data = np.load(lm_path, allow_pickle=True).item()
            except Exception:
                annotation_data = None
    if annotation_data is None:
        annotation_data = item.get("annotation")
    if annotation_data is None or "landmarks" not in annotation_data:
        return None
    return annotation_data


def pil_to_tensor(image):
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(arr)


def build_heatmaps(points_xy, image_size, heatmap_size, sigma):
    points = np.asarray(points_xy, dtype=np.float32)
    num_points = points.shape[0]
    heatmaps = np.zeros((num_points, heatmap_size, heatmap_size), dtype=np.float32)

    stride = float(image_size) / float(heatmap_size)
    yy, xx = np.meshgrid(
        np.arange(heatmap_size, dtype=np.float32),
        np.arange(heatmap_size, dtype=np.float32),
        indexing="ij",
    )
    for idx, (x, y) in enumerate(points):
        cx = x / stride
        cy = y / stride
        if cx < 0 or cy < 0 or cx > heatmap_size - 1 or cy > heatmap_size - 1:
            continue
        dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
        heatmaps[idx] = np.exp(-dist2 / (2.0 * sigma * sigma))
    return heatmaps


def _as_heatmap_tensor(heatmaps):
    if isinstance(heatmaps, torch.Tensor):
        return heatmaps.detach().float().cpu()
    return torch.as_tensor(heatmaps, dtype=torch.float32)


def _decode_heatmaps_argmax(heatmaps, image_size):
    if isinstance(heatmaps, torch.Tensor):
        heatmaps = heatmaps.detach().cpu().numpy()
    k, h, w = heatmaps.shape
    stride_x = float(image_size) / float(w)
    stride_y = float(image_size) / float(h)
    coords = np.zeros((k, 2), dtype=np.float32)
    for i in range(k):
        flat_idx = int(np.argmax(heatmaps[i]))
        py, px = divmod(flat_idx, w)
        coords[i, 0] = (px + 0.5) * stride_x
        coords[i, 1] = (py + 0.5) * stride_y
    return coords


def _decode_heatmaps_softargmax(heatmaps, image_size, softmax_beta=100.0):
    heatmaps = _as_heatmap_tensor(heatmaps)
    k, h, w = heatmaps.shape
    stride_x = float(image_size) / float(w)
    stride_y = float(image_size) / float(h)

    yy, xx = torch.meshgrid(
        torch.arange(h, dtype=torch.float32),
        torch.arange(w, dtype=torch.float32),
        indexing="ij",
    )
    xx = (xx.reshape(-1) + 0.5) * stride_x
    yy = (yy.reshape(-1) + 0.5) * stride_y

    probs = torch.softmax(heatmaps.reshape(k, -1) * float(softmax_beta), dim=-1)
    coords_x = probs @ xx
    coords_y = probs @ yy
    coords = torch.stack([coords_x, coords_y], dim=-1)
    return coords.cpu().numpy().astype(np.float32)


def decode_heatmaps(heatmaps, image_size, method="argmax", softmax_beta=100.0):
    method = str(method).lower()
    if method == "argmax":
        return _decode_heatmaps_argmax(heatmaps, image_size=image_size)
    if method in {"softargmax", "soft-argmax"}:
        return _decode_heatmaps_softargmax(
            heatmaps,
            image_size=image_size,
            softmax_beta=softmax_beta,
        )
    raise ValueError(f"unsupported heatmap decode method: {method}")


def batch_decode_heatmaps(heatmaps, image_size, method="argmax", softmax_beta=100.0):
    if isinstance(heatmaps, torch.Tensor):
        heatmaps = heatmaps.detach().cpu().numpy()
    return np.stack(
        [
            decode_heatmaps(
                hm,
                image_size=image_size,
                method=method,
                softmax_beta=softmax_beta,
            )
            for hm in heatmaps
        ],
        axis=0,
    )


def normalized_mean_error(pred_xy, gt_xy, norm_factor):
    pred = np.asarray(pred_xy, dtype=np.float32)
    gt = np.asarray(gt_xy, dtype=np.float32)
    dists = np.linalg.norm(pred - gt, axis=1)
    return float(dists.mean() / max(float(norm_factor), 1e-6))


def region_nmes(pred_xy, gt_xy, norm_factor):
    pred = np.asarray(pred_xy, dtype=np.float32)
    gt = np.asarray(gt_xy, dtype=np.float32)
    metrics = {}
    for name, idxs in REGION_INDICES.items():
        dists = np.linalg.norm(pred[idxs] - gt[idxs], axis=1)
        metrics[name] = float(dists.mean() / max(float(norm_factor), 1e-6))
    return metrics


def eye_norm_factor(points_xy):
    pts = np.asarray(points_xy, dtype=np.float32)
    return hypot(float(pts[36, 0] - pts[45, 0]), float(pts[36, 1] - pts[45, 1]))


def dump_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def draw_landmarks(image, pred_xy=None, gt_xy=None, radius=2):
    vis = image.convert("RGB").copy()
    draw = ImageDraw.Draw(vis)
    if gt_xy is not None:
        for x, y in gt_xy:
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill="lime", outline="lime")
    if pred_xy is not None:
        for x, y in pred_xy:
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill="red", outline="red")
    return vis
