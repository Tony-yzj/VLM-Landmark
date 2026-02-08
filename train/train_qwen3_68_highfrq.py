import os
import json
import csv
import torch
import torch.nn as nn
import torch.nn.functional as F
import pathlib
import numpy as np
import random
import time
from concurrent.futures import ThreadPoolExecutor
from torch.utils.data import Dataset
from PIL import Image, ImageFilter
from transformers import (
    Qwen3VLForConditionalGeneration,
    AutoTokenizer,
    AutoProcessor,
)
from qwen_vl_utils import process_vision_info
from transformers import TrainingArguments, Trainer, TrainerCallback
from peft import LoraConfig, get_peft_model, TaskType
import swanlab
from swanlab.integration.transformers import SwanLabCallback
from process_point import square_crop, global2patch, get_bounding_box

# ------------------ 配置参数 ------------------
DATASET_ROOT = "./dataset/ibug"
model_name = "Qwen/Qwen3-VL-4B-Instruct"
BATCH_SIZE = 1
NUM_EPOCHS = 20
LEARNING_RATE = 1e-5
MAX_LENGTH = 1024
IMAGE_SIZE = 448
out_size = 512
HF_APPLY_PROB = 1.0
HF_BLEND_ALPHA = 0.35
HF_CUTOFF_RATIO = 0.12
AUGMENT_MODE = "edge_boost"  # choices: edge_boost, fft, none
EDGE_BOOST_BETA = 1.2
EDGE_BLUR_RADIUS = 1.4
EDGE_THRESHOLD = 0.2
LAMBDA_COORD = 0.10
LAMBDA_EDGE = 0.20
LAMBDA_SMOOTH = 0.10
PREP_NUM_WORKERS = max(1, min(8, (os.cpu_count() or 1) // 2))
PREP_LOG_EVERY = 200
LOSS_LOG_EVERY = 10
DISABLE_TQDM = False
PRINT_LOSS_TO_CONSOLE = False
READABLE_LOSS_CSV = "./model/model_output_qwen3_edgeboost/logs/loss_breakdown.csv"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
processor = AutoProcessor.from_pretrained(model_name, use_fast=True, local_files_only=True)
tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, local_files_only=True)

SYSTEM_PROMPT_68 = (
    "You are a facial landmark detection system.\n"
    "Reply ONLY in this format:\n"
    "x0 y0 | x1 y1 | ... | x67 y67 (exactly 68 items)\n"
    "Rules:\n"
    "1) Exactly 68 items separated by ' | '.\n"
    "2) Each item: x y (integers in [0,1000]).\n"
    "3) No other text."
)
USER_PROMPT_68 = (
    "Locate the 68 facial landmarks on the given face image. "
    "Use the viewer's perspective for left and right. "
    "Output in EXACT order: indices 0 to 67.\n"
)


def build_gt_response_68(landmarks_0_1000):
    """
    landmarks_0_1000: (68,2) list/np array, values already in [0,1000] ints
    return: string like 'x0 y0 | x1 y1 | ... | x67 y67'
    """
    parts = []
    for x, y in landmarks_0_1000:
        x = int(max(0, min(1000, x)))
        y = int(max(0, min(1000, y)))
        parts.append(f"{x} {y}")
    return " | ".join(parts)


def build_point_token_spans(response_text):
    """
    返回 68 个点在 response token 序列中的 [start, end) span（基于 tokenizer）。
    """
    parts = response_text.split(" | ")
    spans = []
    offset = 0
    for idx, part in enumerate(parts):
        seg = part + (" | " if idx < len(parts) - 1 else "")
        tok_ids = tokenizer(seg, add_special_tokens=False)["input_ids"]
        seg_len = len(tok_ids)
        spans.append((offset, offset + seg_len))
        offset += seg_len
    return spans


def build_edge_map(image: Image.Image) -> torch.Tensor:
    """
    基于灰度梯度构建结构边缘图，范围 [0,1]，shape=(H,W)。
    """
    image_np = np.asarray(image, dtype=np.float32)
    gray = 0.299 * image_np[:, :, 0] + 0.587 * image_np[:, :, 1] + 0.114 * image_np[:, :, 2]
    gx, gy = np.gradient(gray)
    mag = np.sqrt(gx * gx + gy * gy).astype(np.float32)
    mag = mag / (float(mag.max()) + 1e-6)
    return torch.from_numpy(mag)


def _extract_high_frequency_image(image_np, cutoff_ratio=HF_CUTOFF_RATIO):
    """
    对 RGB 图像做 FFT 高通，返回归一化后的高频图（float32, 0~255）。
    """
    h, w, _ = image_np.shape
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h / 2.0, w / 2.0
    dist2 = (yy - cy) ** 2 + (xx - cx) ** 2
    d0 = max(1.0, min(h, w) * float(cutoff_ratio))
    high_pass = 1.0 - np.exp(-dist2 / (2.0 * d0 * d0))

    hf = np.zeros_like(image_np, dtype=np.float32)
    for c in range(3):
        f = np.fft.fft2(image_np[:, :, c])
        f_shift = np.fft.fftshift(f)
        f_high = f_shift * high_pass
        inv = np.fft.ifft2(np.fft.ifftshift(f_high))
        hf[:, :, c] = np.real(inv)

    c_min = hf.min(axis=(0, 1), keepdims=True)
    c_max = hf.max(axis=(0, 1), keepdims=True)
    hf = (hf - c_min) / np.clip(c_max - c_min, 1e-6, None) * 255.0
    return hf.astype(np.float32)


def apply_high_frequency_mix(image, alpha=HF_BLEND_ALPHA, cutoff_ratio=HF_CUTOFF_RATIO):
    """
    高频增强：I_mix = (1-alpha) * I + alpha * I_hf
    """
    image_np = np.asarray(image, dtype=np.float32)
    hf_np = _extract_high_frequency_image(image_np, cutoff_ratio=cutoff_ratio)
    mixed = (1.0 - float(alpha)) * image_np + float(alpha) * hf_np
    mixed = np.clip(mixed, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(mixed, mode="RGB")


def _compute_edge_gate(gray_np: np.ndarray, threshold: float = EDGE_THRESHOLD) -> np.ndarray:
    gx, gy = np.gradient(gray_np.astype(np.float32))
    mag = np.sqrt(gx * gx + gy * gy)
    mag = mag / (float(mag.max()) + 1e-6)
    gate = (mag - float(threshold)) / max(1e-6, 1.0 - float(threshold))
    return np.clip(gate, 0.0, 1.0).astype(np.float32)


def apply_edge_boost(
    image: Image.Image,
    beta: float = EDGE_BOOST_BETA,
    blur_radius: float = EDGE_BLUR_RADIUS,
    edge_threshold: float = EDGE_THRESHOLD,
) -> Image.Image:
    """
    边缘门控高提升：enhanced = img + beta * (img - blur(img)) * edge_gate
    """
    image_np = np.asarray(image, dtype=np.float32)
    blur_np = np.asarray(image.filter(ImageFilter.GaussianBlur(radius=blur_radius)), dtype=np.float32)
    detail = image_np - blur_np

    gray = 0.299 * image_np[:, :, 0] + 0.587 * image_np[:, :, 1] + 0.114 * image_np[:, :, 2]
    gate = _compute_edge_gate(gray, threshold=edge_threshold)

    enhanced = image_np + float(beta) * detail * gate[:, :, None]
    enhanced = np.clip(enhanced, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(enhanced, mode="RGB")


def apply_training_augmentation(image: Image.Image) -> Image.Image:
    if AUGMENT_MODE == "none":
        return image
    if AUGMENT_MODE == "fft":
        return apply_high_frequency_mix(
            image,
            alpha=HF_BLEND_ALPHA,
            cutoff_ratio=HF_CUTOFF_RATIO,
        )
    if AUGMENT_MODE == "edge_boost":
        return apply_edge_boost(
            image,
            beta=EDGE_BOOST_BETA,
            blur_radius=EDGE_BLUR_RADIUS,
            edge_threshold=EDGE_THRESHOLD,
        )
    return image


def _infer_hidden_size(model) -> int:
    cfg = getattr(model, "config", None)
    if cfg is None:
        raise ValueError("model.config is missing; cannot infer hidden size.")

    hidden_size = None
    text_cfg = getattr(cfg, "text_config", None)
    if text_cfg is not None:
        hidden_size = getattr(text_cfg, "hidden_size", None)
    if hidden_size is None:
        hidden_size = getattr(cfg, "hidden_size", None)
    if hidden_size is None:
        raise ValueError("Cannot infer text hidden size from model config.")
    return int(hidden_size)


def _get_coord_head(model: nn.Module) -> nn.Module:
    if hasattr(model, "coord_head"):
        return model.coord_head
    if hasattr(model, "get_base_model"):
        base_model = model.get_base_model()
        if hasattr(base_model, "coord_head"):
            return base_model.coord_head
    raise AttributeError("coord_head is not found on model.")


swanlab.init(
    experiment_name="qwen-vl-face-landmark-edgeboost",
    description="Finetune Qwen3-VL with edge-aware frequency augmentation",
    config={
        "batch_size": BATCH_SIZE,
        "num_epochs": NUM_EPOCHS,
        "image_size": IMAGE_SIZE,
        "learning_rate": LEARNING_RATE,
        "lora_rank": 16,
        "augment_mode": AUGMENT_MODE,
        "hf_apply_prob": HF_APPLY_PROB,
        "hf_blend_alpha": HF_BLEND_ALPHA,
        "hf_cutoff_ratio": HF_CUTOFF_RATIO,
        "edge_boost_beta": EDGE_BOOST_BETA,
        "edge_blur_radius": EDGE_BLUR_RADIUS,
        "edge_threshold": EDGE_THRESHOLD,
        "lambda_coord": LAMBDA_COORD,
        "lambda_edge": LAMBDA_EDGE,
        "lambda_smooth": LAMBDA_SMOOTH,
        "prep_num_workers": PREP_NUM_WORKERS,
    }
)


def _build_sample(item):
    try:
        image_path = os.path.join(DATASET_ROOT, item["image_path"])
        if not os.path.exists(image_path):
            return None

        # load annotation
        annotation_data = None
        lm_path = item.get("landmark_path", None)
        if lm_path is not None:
            lm_path = lm_path if os.path.isabs(lm_path) else os.path.join(DATASET_ROOT, lm_path)
            if os.path.exists(lm_path):
                try:
                    annotation_data = np.load(lm_path, allow_pickle=True).item()
                except Exception:
                    annotation_data = None

        if annotation_data is None:
            annotation_data = item.get("annotation", None)
            if annotation_data is None:
                return None

        if "landmarks" not in annotation_data:
            return None

        landmarks = annotation_data["landmarks"]  # (68,2) global coords

        # load image
        try:
            img = Image.open(image_path).convert("RGB")
        except Exception:
            return None

        # crop patch
        bbox = get_bounding_box(landmarks)
        patch, nx1, ny1, scale = square_crop(img, bbox, pad=0.25, out_size=out_size)
        if random.random() < HF_APPLY_PROB:
            patch = apply_training_augmentation(patch)
        landmarks = global2patch(landmarks, nx1, ny1, scale, out_size)

        # normalize to [0,1000]
        landmarks = np.asarray(landmarks, dtype=np.float32)
        if landmarks.shape != (68, 2):
            return None
        landmarks[:, 0] = landmarks[:, 0] / out_size * 1000.0
        landmarks[:, 1] = landmarks[:, 1] / out_size * 1000.0

        response_text = build_gt_response_68(landmarks)
        return {
            "image": image_path,
            "width": out_size,
            "height": out_size,
            "gt_coords_0_1000": landmarks.astype(np.float32).tolist(),
            "conversations": [
                {"role": "system", "content": SYSTEM_PROMPT_68},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": USER_PROMPT_68},
                        {"type": "image", "image": patch},
                    ],
                },
                {"role": "assistant", "content": response_text},
            ],
        }
    except Exception:
        return None


def prepare_dataset(metadata_path):
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Metadata文件不存在：{metadata_path}")

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    total = len(metadata)
    start_t = time.time()
    print(
        f"[prepare_dataset] start: total={total}, workers={PREP_NUM_WORKERS}, "
        f"augment_mode={AUGMENT_MODE}, prob={HF_APPLY_PROB}"
    )

    dataset = []
    processed = 0

    if PREP_NUM_WORKERS > 1:
        with ThreadPoolExecutor(max_workers=PREP_NUM_WORKERS) as executor:
            for sample in executor.map(_build_sample, metadata):
                processed += 1
                if sample is not None:
                    dataset.append(sample)
                if PREP_LOG_EVERY > 0 and processed % PREP_LOG_EVERY == 0:
                    elapsed = max(time.time() - start_t, 1e-6)
                    print(
                        f"[prepare_dataset] {processed}/{total}, kept={len(dataset)}, "
                        f"speed={processed/elapsed:.1f} samples/s"
                    )
    else:
        for item in metadata:
            sample = _build_sample(item)
            processed += 1
            if sample is not None:
                dataset.append(sample)
            if PREP_LOG_EVERY > 0 and processed % PREP_LOG_EVERY == 0:
                elapsed = max(time.time() - start_t, 1e-6)
                print(
                    f"[prepare_dataset] {processed}/{total}, kept={len(dataset)}, "
                    f"speed={processed/elapsed:.1f} samples/s"
                )

    random.shuffle(dataset)
    if len(dataset) == 0:
        raise ValueError("数据集为空，请检查metadata.json和标注文件路径")

    elapsed = time.time() - start_t
    print(f"[prepare_dataset] done: kept {len(dataset)}/{total}, elapsed={elapsed:.1f}s")
    return dataset


# ------------------ 数据集类 ------------------
class FaceDataset(Dataset):
    def __init__(self, meta_path, processor, max_length=MAX_LENGTH):
        self.dataset = prepare_dataset(meta_path)
        assert len(self.dataset) > 0, "数据集不能为空，检查metadata.json或npy文件路径"
        self.processor = processor
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        
        full_conversation = item["conversations"]
        input_messages = full_conversation[:-1]  # system + user
        assistant_content = full_conversation[-1]["content"]  # 助手回答

        text = self.processor.apply_chat_template(
            input_messages,
            tokenize=False,
            add_generation_prompt=True
        )

        image_inputs, __ = process_vision_info(input_messages)

        inputs = self.processor(
            text=[text],
            images=image_inputs,
            return_tensors="pt",
            padding=False,
        )

        response = self.tokenizer(
            assistant_content,
            add_special_tokens=False
        )
        point_spans = build_point_token_spans(assistant_content)

        # 获取 user 输入中的 patch 图，构建结构边缘图
        patch_image = input_messages[1]["content"][1]["image"]
        edge_map = build_edge_map(patch_image)

        return {
            "input_ids": inputs.input_ids.squeeze(),
            "attention_mask": inputs.attention_mask.squeeze(),
            "pixel_values": inputs.pixel_values.squeeze(),
            "image_grid_thw": inputs.image_grid_thw.squeeze(),
            "response_input_ids": response["input_ids"],
            "response_attention_mask": response["attention_mask"],
            "point_spans": point_spans,
            "gt_coords_0_1000": item["gt_coords_0_1000"],
            "edge_map": edge_map,
        }


def process_func_batch(examples):
    batch = {
        k: []
        for k in [
            "input_ids",
            "attention_mask",
            "labels",
            "pixel_values",
            "image_grid_thw",
            "point_starts",
            "point_ends",
            "gt_coords_0_1000",
            "edge_maps",
        ]
    }
    
    for item in examples:
        input_ids = item["input_ids"].tolist()
        attn_mask = item["attention_mask"].tolist()
        pixel_vals = item["pixel_values"]
        grid_thw = item["image_grid_thw"]
        
        resp_ids = item["response_input_ids"]
        resp_mask = item["response_attention_mask"]
        point_spans = item["point_spans"]
        gt_coords = item["gt_coords_0_1000"]
        edge_map = item["edge_map"]
        
        remaining = MAX_LENGTH - len(input_ids) - 1
        if remaining < 0:
            keep_ratio = 0.3  # 至少保留部分 system
            min_system_len = int(len(input_ids) * keep_ratio)
            trunc_len = MAX_LENGTH - 1 - min_system_len
            input_ids = input_ids[:min_system_len] + input_ids[-trunc_len:]
            attn_mask = attn_mask[:min_system_len] + attn_mask[-trunc_len:]
            remaining = 0
        
        resp_ids = resp_ids[:remaining]
        resp_mask = resp_mask[:remaining]

        point_starts = [-1] * 68
        point_ends = [-1] * 68
        prompt_len = len(input_ids)
        for idx, (s, e) in enumerate(point_spans[:68]):
            if s >= len(resp_ids):
                continue
            e = min(e, len(resp_ids))
            if e <= s:
                continue
            point_starts[idx] = prompt_len + s
            point_ends[idx] = prompt_len + e

        final_input_ids = input_ids + resp_ids + [tokenizer.eos_token_id]
        final_attn_mask = attn_mask + resp_mask + [1]
        final_labels = [-100] * len(input_ids) + resp_ids + [tokenizer.eos_token_id]
        
        pad_len = MAX_LENGTH - len(final_input_ids)
        if pad_len > 0:
            final_input_ids += [tokenizer.pad_token_id] * pad_len
            final_attn_mask += [0] * pad_len
            final_labels += [-100] * pad_len
        elif pad_len < 0:
            # 超长直接跳过
            continue
        
        batch["input_ids"].append(final_input_ids)
        batch["attention_mask"].append(final_attn_mask)
        batch["labels"].append(final_labels)
        batch["pixel_values"].append(pixel_vals)
        batch["image_grid_thw"].append(grid_thw)
        batch["point_starts"].append(point_starts)
        batch["point_ends"].append(point_ends)
        batch["gt_coords_0_1000"].append(gt_coords)
        batch["edge_maps"].append(edge_map)
    
    return {
        "input_ids": torch.tensor(batch["input_ids"], dtype=torch.long),
        "attention_mask": torch.tensor(batch["attention_mask"], dtype=torch.long),
        "labels": torch.tensor(batch["labels"], dtype=torch.long),
        "pixel_values": torch.stack(batch["pixel_values"]),
        "image_grid_thw": torch.stack(batch["image_grid_thw"]),
        "point_starts": torch.tensor(batch["point_starts"], dtype=torch.long),
        "point_ends": torch.tensor(batch["point_ends"], dtype=torch.long),
        "gt_coords_0_1000": torch.tensor(batch["gt_coords_0_1000"], dtype=torch.float32),
        "edge_maps": torch.stack(batch["edge_maps"]).float(),
    }


class StructureAwareTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._last_loss_log_step = -1

    @staticmethod
    def _edge_alignment_loss(jaw_pred_0_1, edge_maps):
        # jaw_pred_0_1: (B,17,2), edge_maps: (B,H,W)
        if edge_maps.dim() == 3:
            edge_maps = edge_maps.unsqueeze(1)

        coords = jaw_pred_0_1.clamp(0.0, 1.0)
        grid_x = coords[:, :, 0] * 2.0 - 1.0
        grid_y = coords[:, :, 1] * 2.0 - 1.0
        grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(2)  # (B,17,1,2)

        sampled = F.grid_sample(
            edge_maps,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )  # (B,1,17,1)
        edge_values = sampled.squeeze(1).squeeze(-1)  # (B,17)
        return (1.0 - edge_values).mean()

    @staticmethod
    def _smoothness_loss(jaw_pred_0_1):
        # 二阶差分平滑
        if jaw_pred_0_1.size(1) < 3:
            return jaw_pred_0_1.sum() * 0.0
        second_diff = jaw_pred_0_1[:, 2:, :] - 2.0 * jaw_pred_0_1[:, 1:-1, :] + jaw_pred_0_1[:, :-2, :]
        return torch.norm(second_diff, dim=-1).mean()

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        point_starts = inputs.pop("point_starts")
        point_ends = inputs.pop("point_ends")
        gt_coords_0_1000 = inputs.pop("gt_coords_0_1000")
        edge_maps = inputs.pop("edge_maps")

        outputs = model(
            **inputs,
            labels=labels,
            output_hidden_states=True,
            return_dict=True,
        )
        text_loss = outputs.loss
        hidden = outputs.hidden_states[-1]  # (B,L,H)

        batch_size, _, hidden_size = hidden.shape
        pooled = torch.zeros(batch_size, 68, hidden_size, device=hidden.device, dtype=hidden.dtype)
        valid = torch.zeros(batch_size, 68, device=hidden.device, dtype=torch.bool)

        for b in range(batch_size):
            for i in range(68):
                s = int(point_starts[b, i].item())
                e = int(point_ends[b, i].item())
                if s < 0 or e <= s or e > hidden.size(1):
                    continue
                pooled[b, i] = hidden[b, s:e].mean(dim=0)
                valid[b, i] = True

        coord_head = _get_coord_head(model)
        pred_coords_0_1 = torch.sigmoid(coord_head(pooled.float()))  # (B,68,2)
        gt_coords_0_1 = (gt_coords_0_1000.to(pred_coords_0_1.device) / 1000.0).clamp(0.0, 1.0)

        if valid.any():
            coord_loss = F.smooth_l1_loss(pred_coords_0_1[valid], gt_coords_0_1[valid], reduction="mean")
        else:
            coord_loss = pred_coords_0_1.sum() * 0.0

        jaw_pred = pred_coords_0_1[:, :17, :]
        edge_loss = self._edge_alignment_loss(jaw_pred, edge_maps.to(pred_coords_0_1.device))
        smooth_loss = self._smoothness_loss(jaw_pred)

        loss = text_loss + LAMBDA_COORD * coord_loss + LAMBDA_EDGE * edge_loss + LAMBDA_SMOOTH * smooth_loss

        step = int(self.state.global_step)
        should_log_breakdown = (
            model.training
            and step >= 0
            and step % max(1, LOSS_LOG_EVERY) == 0
            and step != self._last_loss_log_step
        )
        if should_log_breakdown:
            self.log(
                {
                    "loss_total": float(loss.detach().item()),
                    "loss_text": float(text_loss.detach().item()),
                    "loss_coord_raw": float(coord_loss.detach().item()),
                    "loss_edge_raw": float(edge_loss.detach().item()),
                    "loss_smooth_raw": float(smooth_loss.detach().item()),
                    "loss_coord_weighted": float((LAMBDA_COORD * coord_loss).detach().item()),
                    "loss_edge_weighted": float((LAMBDA_EDGE * edge_loss).detach().item()),
                    "loss_smooth_weighted": float((LAMBDA_SMOOTH * smooth_loss).detach().item()),
                    "coord_valid_ratio": float(valid.float().mean().detach().item()),
                }
            )
            self._last_loss_log_step = step

        return (loss, outputs) if return_outputs else loss


class ReadableLossLoggerCallback(TrainerCallback):
    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self._header_written = False
        self._fields = [
            "step",
            "epoch",
            "loss_total",
            "loss_text",
            "loss_coord_raw",
            "loss_edge_raw",
            "loss_smooth_raw",
            "loss_coord_weighted",
            "loss_edge_weighted",
            "loss_smooth_weighted",
            "coord_valid_ratio",
            "learning_rate",
        ]

    def _ensure_header(self):
        if self._header_written:
            return
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self._fields)
            writer.writeheader()
        self._header_written = True

    def on_train_begin(self, args, state, control, **kwargs):
        self._ensure_header()
        print(f"[train] readable loss log file: {self.csv_path}")
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return control
        if "loss_total" not in logs:
            return control

        self._ensure_header()
        row = {
            "step": int(state.global_step),
            "epoch": float(state.epoch or 0.0),
            "loss_total": float(logs.get("loss_total", 0.0)),
            "loss_text": float(logs.get("loss_text", 0.0)),
            "loss_coord_raw": float(logs.get("loss_coord_raw", 0.0)),
            "loss_edge_raw": float(logs.get("loss_edge_raw", 0.0)),
            "loss_smooth_raw": float(logs.get("loss_smooth_raw", 0.0)),
            "loss_coord_weighted": float(logs.get("loss_coord_weighted", 0.0)),
            "loss_edge_weighted": float(logs.get("loss_edge_weighted", 0.0)),
            "loss_smooth_weighted": float(logs.get("loss_smooth_weighted", 0.0)),
            "coord_valid_ratio": float(logs.get("coord_valid_ratio", 0.0)),
            "learning_rate": float(logs.get("learning_rate", 0.0)),
        }

        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self._fields)
            writer.writerow(row)

        if PRINT_LOSS_TO_CONSOLE:
            print(
                "[loss] "
                f"step={row['step']:>6} "
                f"total={row['loss_total']:.4f} "
                f"text={row['loss_text']:.4f} "
                f"coord={row['loss_coord_raw']:.4f} "
                f"edge={row['loss_edge_raw']:.4f} "
                f"smooth={row['loss_smooth_raw']:.4f} "
                f"valid={row['coord_valid_ratio']:.2f}"
            )
        return control


# ------------------ 模型和训练函数 ------------------
def train_model():
    assert torch.cuda.is_available(), "必须使用CUDA设备！"
    print(f"当前设备：{torch.cuda.get_device_name(0)}，显存：{torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map=device,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    model.enable_input_require_grads() 

    hidden_size = _infer_hidden_size(model)
    coord_head_hidden = max(256, hidden_size // 4)
    model.coord_head = nn.Sequential(
        nn.Linear(hidden_size, coord_head_hidden),
        nn.SiLU(),
        nn.Linear(coord_head_hidden, 2),
    ).to(device=device, dtype=torch.float32)
    print(f"[train] coord_head attached: in={hidden_size}, hidden={coord_head_hidden}, out=2")

    # 冻结视觉编码器（除 merger 外）
    for name, param in model.named_parameters():
        if name.startswith("visual") and not name.startswith("visual.merger"):
            param.requires_grad = False

    # LLM LoRA
    llm_target_modules = [
        "q_proj", 
        "k_proj", 
        "v_proj", 
        "o_proj", 
        "gate_proj", 
        "up_proj", 
        "down_proj"
    ]

    projection_modules_to_save = [
        "coord_head",
        "visual.merger.ln_q",
        "visual.merger.mlp.0",
        "visual.merger.mlp.2",
    ]

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=llm_target_modules,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        modules_to_save=projection_modules_to_save 
    )

    model = get_peft_model(model, lora_config)
    model.config.use_cache = False
    model.print_trainable_parameters()

    print("检查可训练参数:")
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"可训练参数: {name}")

    print(
        "[train] loss formula: "
        f"total = text + {LAMBDA_COORD}*coord + {LAMBDA_EDGE}*edge + {LAMBDA_SMOOTH}*smooth"
    )
    print(
        f"[train] component log cadence: every {LOSS_LOG_EVERY} optimizer steps "
        f"(csv: {READABLE_LOSS_CSV})"
    )
    
    print("[train] building training dataset...")
    train_dataset = FaceDataset(os.path.join(DATASET_ROOT, "train.json"), processor, MAX_LENGTH)
    print(f"[train] dataset ready: {len(train_dataset)} samples")
    
    training_args = TrainingArguments(
        output_dir="./model/model_output_qwen3_edgeboost/output",
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=4,
        learning_rate=LEARNING_RATE,
        num_train_epochs=NUM_EPOCHS,
        dataloader_num_workers=0, 
        ddp_find_unused_parameters=False,
        gradient_checkpointing=True,
        logging_dir='./model/model_output_qwen3_edgeboost/logs',
        logging_steps=10,
        save_steps=500,
        save_total_limit=2,
        warmup_ratio=0.03,
        bf16=True,
        remove_unused_columns=False,
        optim="adamw_torch",
        disable_tqdm=DISABLE_TQDM,
        logging_first_step=True,
    )
    
    trainer = StructureAwareTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=process_func_batch,
        callbacks=[
            ReadableLossLoggerCallback(READABLE_LOSS_CSV),
            SwanLabCallback(
                project="qwen-vl-face-landmark",
                experiment_name="edgeboost-68",
                settings=swanlab.Settings(
                    logdir="./model/model_output_qwen3_edgeboost/swanlog",
                )
            ),
        ],
    )

    print("[train] starting Trainer.train()")
    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    
    model.save_pretrained("./model/model_output_qwen3_edgeboost/face_landmark_model")
    processor.save_pretrained("./model/model_output_qwen3_edgeboost/face_landmark_model")
    coord_head = _get_coord_head(model)
    torch.save(
        coord_head.state_dict(),
        "./model/model_output_qwen3_edgeboost/face_landmark_model/coord_head.pth",
    )
    print("[train] saved coord head: ./model/model_output_qwen3_edgeboost/face_landmark_model/coord_head.pth")


if __name__ == "__main__":
    train_model()
