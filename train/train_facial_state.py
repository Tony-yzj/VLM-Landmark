"""Train the final facial-state LoRA adapter on 200 annotated 300W images."""

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
from typing import Dict, List

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from PIL import Image
import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import Dataset
from transformers import (
    AutoProcessor,
    AutoTokenizer,
    Qwen3VLForConditionalGeneration,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)


TRAIN_DIR = Path(__file__).resolve().parent
DATA = TRAIN_DIR / "facial_state_300w_200.json"
CORPUS_SHA256 = "3736d63b68688d85f37737bc367d51019a86ded55d8e1997a8e5580f05eaeef3"
STEPS, ACC, SEED, LR = 300, 4, 42, 2e-6
MAX_LENGTH, IMAGE_MAX_SIZE = 4608, 896
SCHEMA = {
    "pose", "crop_status", "appearance_risk", "boundary_risk",
    "symmetry_risk", "visible_difficult_parts", "caricature_shape_risk",
    "deformation_types",
}


def fingerprint(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


@dataclass
class StructureSample:
    """One source image paired with a coordinate-free facial-state target."""

    image_path: str
    prompt: str
    target: str
    combo_key: str


def build_samples(examples: dict, image_root: Path) -> List[StructureSample]:
    """Load the exact source records used for the final adapter."""
    rows = examples["examples"]
    assert len(rows) == len({row["image_path"] for row in rows}) == 200
    assert len({row["prompt"] for row in rows}) == 1
    samples = []
    for row in rows:
        target = json.loads(row["target"])
        assert row["split"] == "train" and set(target) == SCHEMA
        assert all(isinstance(value, str) or (
            isinstance(value, list) and all(isinstance(item, str) for item in value)
        ) for value in target.values())
        sample = StructureSample(
            image_path=str(row["image_path"]).strip(),
            prompt=str(row["prompt"]).strip(),
            target=str(row["target"]).strip(),
            combo_key=str(row.get("best_action", "unknown")),
        )
        image_path = image_root / sample.image_path
        if not image_path.is_file():
            raise FileNotFoundError(f"Missing 300W training image {image_path}")
        samples.append(sample)

    random.shuffle(samples)
    return samples


class StructureDataset(Dataset):
    """Encode an image and prompt before target JSON is appended."""

    def __init__(
        self,
        samples: List[StructureSample],
        processor: AutoProcessor,
        tokenizer: AutoTokenizer,
        image_root: Path,
        system_prompt: str,
    ):
        self.samples = samples
        self.processor = processor
        self.tokenizer = tokenizer
        self.image_root = image_root
        self.system_prompt = system_prompt

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]
        image_path = Path(sample.image_path).expanduser()
        if not image_path.is_absolute():
            image_path = self.image_root / image_path
        with Image.open(image_path) as img:
            image = img.convert("RGB")
        if IMAGE_MAX_SIZE > 0:
            w, h = image.size
            longest = max(w, h)
            if longest > IMAGE_MAX_SIZE:
                scale = float(IMAGE_MAX_SIZE) / float(longest)
                new_size = (
                    max(1, int(round(w * scale))),
                    max(1, int(round(h * scale))),
                )
                image = image.resize(new_size, Image.Resampling.BICUBIC)
        conv = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": sample.prompt},
                    {"type": "image", "image": image},
                ],
            },
        ]
        prompt = self.processor.apply_chat_template(
            conv, tokenize=False, add_generation_prompt=True
        )
        model_inputs = self.processor(
            text=[prompt],
            images=[image],
            return_tensors="pt",
            padding=False,
        )
        mm_types = getattr(model_inputs, "mm_token_type_ids", None)
        if mm_types is not None:
            mm_types = mm_types.squeeze(0)
        else:
            # Some processor revisions do not emit mm_token_type_ids.
            mm_types = torch.zeros_like(model_inputs.input_ids.squeeze(0), dtype=torch.long)
        target_ids = self.tokenizer(sample.target, add_special_tokens=False)["input_ids"]
        return {
            "input_ids": model_inputs.input_ids.squeeze(0),
            "attention_mask": model_inputs.attention_mask.squeeze(0),
            "mm_token_type_ids": mm_types,
            "pixel_values": model_inputs.pixel_values.squeeze(0),
            "image_grid_thw": model_inputs.image_grid_thw.squeeze(0),
            "target_ids": target_ids,
        }


class StructureCollator:
    """Append target JSON and mask prompt/image tokens from the LM loss."""

    def __init__(self, tokenizer: AutoTokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.eos_id = tokenizer.eos_token_id
        if self.eos_id is None:
            raise ValueError("tokenizer.eos_token_id is None")

    def __call__(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        packed = []
        pixel_values_batch = []
        image_grid_batch = []
        pad_id = (
            self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.eos_id
        )

        for item in batch:
            prompt_ids = item["input_ids"].tolist()
            prompt_mask = item["attention_mask"].tolist()
            mm_types = item["mm_token_type_ids"].tolist()
            target_ids = list(item["target_ids"])

            # Never truncate prompt/image tokens, otherwise visual token alignment breaks.
            if len(prompt_ids) != len(prompt_mask) or len(prompt_ids) != len(mm_types):
                raise ValueError("prompt/input mask/mm token lengths are inconsistent")
            if len(prompt_ids) + 1 > self.max_length:
                raise ValueError(
                    f"prompt length {len(prompt_ids)} exceeds max_length={self.max_length}; "
                    "increase VLMARK_STATE_MAX_LENGTH"
                )
            remain = self.max_length - len(prompt_ids) - 1
            if remain < 0:
                remain = 0
            if len(target_ids) > remain:
                target_ids = target_ids[:remain]

            full_ids = prompt_ids + target_ids + [self.eos_id]
            full_mask = prompt_mask + [1] * len(target_ids) + [1]
            labels = [-100] * len(prompt_ids) + target_ids + [self.eos_id]
            full_mm_types = mm_types + [0] * (len(target_ids) + 1)
            packed.append((full_ids, full_mask, labels, full_mm_types))
            pixel_values_batch.append(item["pixel_values"])
            image_grid_batch.append(item["image_grid_thw"])

        batch_max = max(len(x[0]) for x in packed)
        batch_max = min(batch_max, self.max_length)

        input_ids_batch = []
        attention_mask_batch = []
        labels_batch = []
        mm_token_type_ids_batch = []
        for full_ids, full_mask, labels, full_mm_types in packed:
            if len(full_ids) > batch_max:
                # We only trim target tail (never prompt/image section) by construction.
                full_ids = full_ids[:batch_max]
                full_mask = full_mask[:batch_max]
                labels = labels[:batch_max]
                full_mm_types = full_mm_types[:batch_max]
            pad_len = batch_max - len(full_ids)
            if pad_len > 0:
                full_ids = full_ids + [pad_id] * pad_len
                full_mask = full_mask + [0] * pad_len
                labels = labels + [-100] * pad_len
                full_mm_types = full_mm_types + [0] * pad_len
            input_ids_batch.append(full_ids)
            attention_mask_batch.append(full_mask)
            labels_batch.append(labels)
            mm_token_type_ids_batch.append(full_mm_types)

        return {
            "input_ids": torch.tensor(input_ids_batch, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask_batch, dtype=torch.long),
            "labels": torch.tensor(labels_batch, dtype=torch.long),
            "mm_token_type_ids": torch.tensor(mm_token_type_ids_batch, dtype=torch.long),
            "pixel_values": torch.stack(pixel_values_batch),
            "image_grid_thw": torch.stack(image_grid_batch),
        }


class SeenDataset(StructureDataset):
    def __init__(self, *args):
        super().__init__(*args)
        self.seen = []

    def __getitem__(self, i):
        item = super().__getitem__(i)
        if len(item["input_ids"]) + len(item["target_ids"]) + 1 > MAX_LENGTH:
            raise ValueError("Training target would be truncated")
        self.seen.append(self.samples[i].image_path)
        item["_photo"] = self.samples[i].image_path
        return item


class Log(TrainerCallback):
    def __init__(self, out):
        self.path = out/"progress.jsonl"

    def on_log(self, args, state, control, logs=None, **kwargs):
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(dict(logs or {}, step=state.global_step))+"\n")


class AuditedTrainer(Trainer):
    def training_step(self, model, inputs, *args, **kwargs):
        paths = inputs.pop("_photos")
        loss = super().training_step(model, inputs, *args, **kwargs)
        self.used_photos.extend(paths)
        return loss


def load_trainable_model(base: Path):
    """Load Qwen3-VL and attach the facial-state LoRA adapter."""
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(base),
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    for name, param in model.named_parameters():
        if name.startswith("visual") and not name.startswith("visual.merger"):
            param.requires_grad = False
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        modules_to_save=[
            "visual.merger.ln_q",
            "visual.merger.mlp.0",
            "visual.merger.mlp.2",
        ],
    )
    model = get_peft_model(model, lora_cfg)
    model.config.use_cache = False
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Local Qwen3-VL-4B-Instruct snapshot")
    parser.add_argument("--output", type=Path, required=True, help="New training output directory")
    parser.add_argument("--image-root", type=Path, default=TRAIN_DIR.parent / "dataset" / "ibug",
                        help="Directory containing the 300W afw, helen, and lfpw image directories")
    args = parser.parse_args()

    base = args.base.expanduser().resolve()
    out = args.output.expanduser().resolve()
    image_root = args.image_root.expanduser().resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or int(os.getenv("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("This single-GPU experiment requires exactly one available CUDA device")
    if fingerprint(DATA) != CORPUS_SHA256:
        raise ValueError(f"Unexpected training corpus contents in {DATA}")

    examples = json.loads(DATA.read_bytes())
    set_seed(SEED)
    samples = build_samples(examples, image_root)
    processor = AutoProcessor.from_pretrained(str(base), local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(str(base), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    data = SeenDataset(samples, processor, tokenizer, image_root, examples["system_prompt"])
    collate = StructureCollator(tokenizer, MAX_LENGTH)

    def batch(items):
        packed = collate(items)
        packed["_photos"] = [x["_photo"] for x in items]
        return packed
    # Check the actual supervised tokens once, before paying for a 300-update run.
    item = data[0]
    labels = batch([item])["labels"][0]
    given = labels[labels != -100].tolist()
    assert given[:len(item["target_ids"])] == item["target_ids"] and len(given) == len(item["target_ids"]) + 1
    data.seen.clear()
    out.mkdir(parents=True)
    cfg = dict(single_stage=True, init_adapter=None, base=str(base), corpus=str(DATA.relative_to(TRAIN_DIR.parent)),
               corpus_sha256=fingerprint(DATA), steps=STEPS, images=200, seed=SEED, batch=1, accumulation=ACC,
               learning_rate=LR, scheduler="linear", warmup_steps=0, weight_decay=0, optimizer="adamw_torch",
               epochs=6, expected_presentations=STEPS*ACC, schema=sorted(SCHEMA), holdout=100,
               checkpoint_policy="save final adapter only", gradient_checkpointing="non-reentrant",
               input_model_selection="fixed step 300, no target validation",
               geometry_inference=False, gpu=torch.cuda.get_device_name(0),
               supervised_smoke_tokens=len(given), script_sha256=fingerprint(Path(__file__)))
    save(out/"protocol.json", cfg)
    print(json.dumps(cfg), flush=True)
    model = load_trainable_model(base).to("cuda")
    lora = model.peft_config["default"]
    assert (lora.r, lora.lora_alpha, lora.lora_dropout) == (16, 32, 0.05)
    args = TrainingArguments(output_dir=str(out), per_device_train_batch_size=1,
        gradient_accumulation_steps=ACC, max_steps=STEPS, learning_rate=LR, optim="adamw_torch",
        lr_scheduler_type="linear", warmup_steps=0, weight_decay=0, seed=SEED,
        bf16=True, remove_unused_columns=False, dataloader_num_workers=0, save_strategy="no",
        logging_steps=10, logging_first_step=True, disable_tqdm=True, report_to=[], gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False})
    trainer = AuditedTrainer(model=model, args=args, train_dataset=data, data_collator=batch, callbacks=[Log(out)])
    trainer.used_photos = []
    trainer.train()
    model.save_pretrained(str(out/"adapter"), save_embedding_layers=False)
    processor.save_pretrained(str(out/"adapter"))
    trainer.save_state()
    used = trainer.used_photos
    passes = [used[i:i+200] for i in range(0, len(used), 200)]
    counts = Counter(used)
    assert trainer.state.global_step == STEPS and len(used) == STEPS*ACC
    assert len(passes) == 6 and all(len(set(seq)) == len(seq) == 200 for seq in passes)
    assert len(counts) == 200 and set(counts.values()) == {6}
    save(out/"sampling.json", dict(steps=trainer.state.global_step, presentations=len(used),
        dataset_reads=len(data.seen), per_epoch_unique=[len(set(seq)) for seq in passes],
        frequency_histogram=dict(Counter(counts.values())), order=passes,
        adapter_sha256=fingerprint(out/"adapter/adapter_model.safetensors")))
    print("Complete: one stage, 300 optimizer steps, six full passes, saved final adapter", flush=True)


if __name__ == "__main__":
    main()
