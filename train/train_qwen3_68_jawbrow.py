import os
import json
import torch
import pathlib
import numpy as np
import random
from torch.utils.data import Dataset
from PIL import Image
from transformers import (
    Qwen3VLForConditionalGeneration,
    AutoTokenizer,
    AutoProcessor,
)
from qwen_vl_utils import process_vision_info
from transformers import TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, TaskType
import swanlab
from swanlab.integration.transformers import SwanLabCallback
from process_point import square_crop, global2patch, get_bounding_box

# ------------------ Config ------------------
DATASET_ROOT = "./dataset/ibug"
model_name = "Qwen/Qwen3-VL-4B-Instruct"
BATCH_SIZE = 1
NUM_EPOCHS = 20
LEARNING_RATE = 1e-5
MAX_LENGTH = 1024
IMAGE_SIZE = 448
out_size = 512
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
processor = AutoProcessor.from_pretrained(model_name, use_fast=True, local_files_only=True)
tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, local_files_only=True)

# Jawline + brow optimization
JAWLINE_SAMPLE_PROB = 0.35
BROW_SAMPLE_PROB = 0.35
JAWLINE_INDICES = list(range(0, 17))
BROW_INDICES = list(range(17, 27))

# Crop expansion/jitter
CROP_PAD = 0.10
CROP_TOP_RATIO = 0.25
CROP_BOTTOM_RATIO = 0.25
CROP_LEFT_RATIO = 0.15
CROP_RIGHT_RATIO = 0.15
CROP_JITTER = 0.05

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

SYSTEM_PROMPT_JAWLINE = (
    "You are a facial landmark detection system.\n"
    "Reply ONLY in this format:\n"
    "x0 y0 | x1 y1 | ... | x16 y16 (exactly 17 items)\n"
    "Rules:\n"
    "1) Exactly 17 items separated by ' | '.\n"
    "2) Each item: x y (integers in [0,1000]).\n"
    "3) No other text."
)
USER_PROMPT_JAWLINE = (
    "Locate the jawline landmarks (indices 0 to 16) on the given face image. "
    "Use the viewer's perspective for left and right. "
    "Output in EXACT order: indices 0 to 16.\n"
)

SYSTEM_PROMPT_BROWS = (
    "You are a facial landmark detection system.\n"
    "Reply ONLY in this format:\n"
    "x17 y17 | x18 y18 | ... | x26 y26 (exactly 10 items)\n"
    "Rules:\n"
    "1) Exactly 10 items separated by ' | '.\n"
    "2) Each item: x y (integers in [0,1000]).\n"
    "3) No other text."
)
USER_PROMPT_BROWS = (
    "Locate the eyebrow landmarks (indices 17 to 26) on the given face image. "
    "Use the viewer's perspective for left and right. "
    "Output in EXACT order: indices 17 to 26.\n"
)


def build_gt_response_68(landmarks_0_1000):
    parts = []
    for x, y in landmarks_0_1000:
        x = int(max(0, min(1000, x)))
        y = int(max(0, min(1000, y)))
        parts.append(f"{x} {y}")
    return " | ".join(parts)


def build_gt_response_subset(landmarks_0_1000, indices):
    parts = []
    for idx in indices:
        x = int(max(0, min(1000, landmarks_0_1000[idx][0])))
        y = int(max(0, min(1000, landmarks_0_1000[idx][1])))
        parts.append(f"{x} {y}")
    return " | ".join(parts)


def expand_bbox(bbox, img_w, img_h):
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1
    if w <= 1 or h <= 1:
        return bbox

    x1 -= w * CROP_LEFT_RATIO
    x2 += w * CROP_RIGHT_RATIO
    y1 -= h * CROP_TOP_RATIO
    y2 += h * CROP_BOTTOM_RATIO

    if CROP_JITTER > 0:
        dx = random.uniform(-CROP_JITTER, CROP_JITTER) * w
        dy = random.uniform(-CROP_JITTER, CROP_JITTER) * h
        x1 += dx
        x2 += dx
        y1 += dy
        y2 += dy

    x1 = max(0, int(round(x1)))
    y1 = max(0, int(round(y1)))
    x2 = min(img_w - 1, int(round(x2)))
    y2 = min(img_h - 1, int(round(y2)))

    if x2 <= x1 or y2 <= y1:
        return bbox
    return (x1, y1, x2, y2)


swanlab.init(
    experiment_name="qwen-vl-face-landmark-jawbrow",
    description="Finetune Qwen3-VL with jawline/brow focus",
    config={
        "batch_size": BATCH_SIZE,
        "num_epochs": NUM_EPOCHS,
        "image_size": IMAGE_SIZE,
        "learning_rate": LEARNING_RATE,
        "jawline_prob": JAWLINE_SAMPLE_PROB,
        "brow_prob": BROW_SAMPLE_PROB,
    }
)


def prepare_dataset(metadata_path):
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Metadata not found: {metadata_path}")

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    dataset = []
    for item in metadata:
        image_path = os.path.join(DATASET_ROOT, item["image_path"])
        if not os.path.exists(image_path):
            continue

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
                continue

        if "landmarks" not in annotation_data:
            continue

        landmarks = annotation_data["landmarks"]

        try:
            img = Image.open(image_path).convert("RGB")
        except Exception:
            continue

        bbox = get_bounding_box(landmarks)
        bbox = expand_bbox(bbox, img.width, img.height)
        patch, nx1, ny1, scale = square_crop(img, bbox, pad=CROP_PAD, out_size=out_size)
        landmarks = global2patch(landmarks, nx1, ny1, scale, out_size)

        landmarks = np.asarray(landmarks, dtype=np.float32)
        if landmarks.shape != (68, 2):
            continue
        landmarks[:, 0] = landmarks[:, 0] / out_size * 1000.0
        landmarks[:, 1] = landmarks[:, 1] / out_size * 1000.0

        response_text = build_gt_response_68(landmarks)
        dataset.append({
            "image": image_path,
            "width": out_size,
            "height": out_size,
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
        })

        if random.random() < JAWLINE_SAMPLE_PROB:
            response_text = build_gt_response_subset(landmarks, JAWLINE_INDICES)
            dataset.append({
                "image": image_path,
                "width": out_size,
                "height": out_size,
                "conversations": [
                    {"role": "system", "content": SYSTEM_PROMPT_JAWLINE},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": USER_PROMPT_JAWLINE},
                            {"type": "image", "image": patch},
                        ],
                    },
                    {"role": "assistant", "content": response_text},
                ],
            })

        if random.random() < BROW_SAMPLE_PROB:
            response_text = build_gt_response_subset(landmarks, BROW_INDICES)
            dataset.append({
                "image": image_path,
                "width": out_size,
                "height": out_size,
                "conversations": [
                    {"role": "system", "content": SYSTEM_PROMPT_BROWS},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": USER_PROMPT_BROWS},
                            {"type": "image", "image": patch},
                        ],
                    },
                    {"role": "assistant", "content": response_text},
                ],
            })

    random.shuffle(dataset)
    if len(dataset) == 0:
        raise ValueError("Dataset is empty. Check metadata paths.")
    return dataset


class FaceDataset(Dataset):
    def __init__(self, meta_path, processor, max_length=MAX_LENGTH):
        self.dataset = prepare_dataset(meta_path)
        assert len(self.dataset) > 0, "Dataset empty."
        self.processor = processor
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]

        full_conversation = item["conversations"]
        input_messages = full_conversation[:-1]
        assistant_content = full_conversation[-1]["content"]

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

        return {
            "input_ids": inputs.input_ids.squeeze(),
            "attention_mask": inputs.attention_mask.squeeze(),
            "pixel_values": inputs.pixel_values.squeeze(),
            "image_grid_thw": inputs.image_grid_thw.squeeze(),
            "response_input_ids": response["input_ids"],
            "response_attention_mask": response["attention_mask"]
        }


def process_func_batch(examples):
    batch = {k: [] for k in ["input_ids", "attention_mask", "labels", "pixel_values", "image_grid_thw"]}

    for item in examples:
        input_ids = item["input_ids"].tolist()
        attn_mask = item["attention_mask"].tolist()
        pixel_vals = item["pixel_values"]
        grid_thw = item["image_grid_thw"]

        resp_ids = item["response_input_ids"]
        resp_mask = item["response_attention_mask"]

        remaining = MAX_LENGTH - len(input_ids) - 1
        if remaining < 0:
            keep_ratio = 0.3
            min_system_len = int(len(input_ids) * keep_ratio)
            trunc_len = MAX_LENGTH - 1 - min_system_len
            input_ids = input_ids[:min_system_len] + input_ids[-trunc_len:]
            attn_mask = attn_mask[:min_system_len] + attn_mask[-trunc_len:]
            remaining = 0

        resp_ids = resp_ids[:remaining]
        resp_mask = resp_mask[:remaining]

        final_input_ids = input_ids + resp_ids + [tokenizer.eos_token_id]
        final_attn_mask = attn_mask + resp_mask + [1]
        final_labels = [-100] * len(input_ids) + resp_ids + [tokenizer.eos_token_id]

        pad_len = MAX_LENGTH - len(final_input_ids)
        if pad_len > 0:
            final_input_ids += [tokenizer.pad_token_id] * pad_len
            final_attn_mask += [0] * pad_len
            final_labels += [-100] * pad_len
        elif pad_len < 0:
            continue

        batch["input_ids"].append(final_input_ids)
        batch["attention_mask"].append(final_attn_mask)
        batch["labels"].append(final_labels)
        batch["pixel_values"].append(pixel_vals)
        batch["image_grid_thw"].append(grid_thw)

    return {
        "input_ids": torch.tensor(batch["input_ids"], dtype=torch.long),
        "attention_mask": torch.tensor(batch["attention_mask"], dtype=torch.long),
        "labels": torch.tensor(batch["labels"], dtype=torch.long),
        "pixel_values": torch.stack(batch["pixel_values"]),
        "image_grid_thw": torch.stack(batch["image_grid_thw"])
    }


def train_model():
    assert torch.cuda.is_available(), "CUDA device required."
    print(f"Device: {torch.cuda.get_device_name(0)}")

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map=device,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    model.enable_input_require_grads()

    for name, param in model.named_parameters():
        if name.startswith("visual") and not name.startswith("visual.merger"):
            param.requires_grad = False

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

    train_dataset = FaceDataset(os.path.join(DATASET_ROOT, "train.json"), processor, MAX_LENGTH)

    training_args = TrainingArguments(
        output_dir="./model/model_output_qwen3_jawbrow/output",
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=4,
        learning_rate=LEARNING_RATE,
        num_train_epochs=NUM_EPOCHS,
        dataloader_num_workers=0,
        ddp_find_unused_parameters=False,
        gradient_checkpointing=True,
        logging_dir="./model/model_output_qwen3_jawbrow/logs",
        logging_steps=10,
        save_steps=500,
        save_total_limit=2,
        warmup_ratio=0.03,
        bf16=True,
        remove_unused_columns=False,
        optim="adamw_torch"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=process_func_batch,
        callbacks=[SwanLabCallback(
            project="qwen-vl-face-landmark",
            experiment_name="jawbrow",
            settings=swanlab.Settings(
                logdir="./model/model_output_qwen3_jawbrow/swanlog",
            )
        )]
    )

    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    model.save_pretrained("./model/model_output_qwen3_jawbrow/face_landmark_model")
    processor.save_pretrained("./model/model_output_qwen3_jawbrow/face_landmark_model")


if __name__ == "__main__":
    train_model()
