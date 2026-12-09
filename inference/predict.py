"""Predict 68 facial landmarks from an image and its face bounding box."""

import argparse
import gc
import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


SYSTEM_PROMPT_68 = (
    "You are a facial landmark detection system.\n"
    "Reply ONLY in this format:\n"
    "x0 y0 | x1 y1 | ... | x67 y67 (exactly 68 items)\n"
    "Rules:\n"
    "1) Exactly 68 items separated by ' | '.\n"
    "2) Each item: x y (integers in [0,1000]).\n"
    "3) No other text."
)


USER_PROMPT_68_BASELINE = (
    "Locate the 68 facial landmarks on the given face image. "
    "Use the viewer's perspective for left and right. "
    "Output in EXACT order: indices 0 to 67.\n"
)


FLIP_68_INDICES = [
    16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
    26, 25, 24, 23, 22, 21, 20, 19, 18, 17,
    27, 28, 29, 30,
    35, 34, 33, 32, 31,
    45, 44, 43, 42, 47, 46,
    39, 38, 37, 36, 41, 40,
    54, 53, 52, 51, 50, 49, 48,
    59, 58, 57, 56, 55,
    64, 63, 62, 61, 60, 67, 66, 65,
]


def patch_to_global(points_patch_px: np.ndarray, nx1: float, ny1: float, scale: float, out_size: int) -> np.ndarray:
    points = np.asarray(points_patch_px, dtype=np.float32).copy()
    points[:, 0] = points[:, 0] / float(out_size) * float(scale) + float(nx1)
    points[:, 1] = points[:, 1] / float(out_size) * float(scale) + float(ny1)
    return points


def unflip_patch_predictions(points_patch_px: np.ndarray, out_size: int) -> np.ndarray:
    points = np.asarray(points_patch_px, dtype=np.float32).copy()
    points[:, 0] = float(out_size) - points[:, 0]
    return points[FLIP_68_INDICES]


def parse_output(text: str):
    points = []
    for chunk in text.strip().split("|"):
        match = re.match(r"^\s*(-?\d+)\s+(-?\d+)\s*$", chunk.strip())
        if not match:
            continue
        x = max(0, min(1000, int(match.group(1))))
        y = max(0, min(1000, int(match.group(2))))
        points.append([x, y])
    return points if points else None


REQUIRED_FIELDS = {
    "pose",
    "crop_status",
    "appearance_risk",
    "boundary_risk",
    "symmetry_risk",
    "visible_difficult_parts",
    "caricature_shape_risk",
    "deformation_types",
}


def parse_state(raw: str) -> tuple[dict[str, Any], str]:
    text = raw.strip()
    if text.startswith("```json"):
        text = text[7:]
    elif text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    try:
        state = json.loads(text.strip())
    except json.JSONDecodeError:
        return {}, "invalid_json"
    if not isinstance(state, dict):
        return {}, "not_object"
    missing = sorted(REQUIRED_FIELDS - set(state))
    return state, "ok" if not missing else "missing:" + ",".join(missing)


def add_model_arguments(parser, *, required):
    parser.add_argument("--base", type=Path, required=required, help="Local Qwen3-VL-4B-Instruct snapshot")
    parser.add_argument("--landmark-adapter", type=Path, required=required, help="300W landmark LoRA")
    parser.add_argument("--state-adapter", type=Path, required=required, help="300-step facial-state LoRA")
    parser.add_argument("--star-root", type=Path, required=required, help="Official STAR checkout")
    parser.add_argument("--star-weights", type=Path, required=required, help="Official STAR_300W.pkl")


def validate_model_arguments(parser, args):
    files = {
        "base": "config.json",
        "landmark_adapter": "adapter_model.safetensors",
        "state_adapter": "adapter_model.safetensors",
        "star_root": "lib/utility.py",
        "star_weights": None,
    }
    for name, filename in files.items():
        path = getattr(args, name)
        if path is None:
            parser.error(f"--{name.replace('_', '-')} is required for model inference")
        path = path.expanduser().resolve()
        if not (path / filename if filename else path).is_file():
            parser.error(f"Required file is missing: {path / filename if filename else path}")
        setattr(args, name, path)


def validate_bbox(bbox):
    if len(bbox) != 4:
        raise ValueError("The face box must contain four coordinates")
    x1, y1, x2, y2 = bbox
    if not (all(math.isfinite(value) for value in bbox) and x2 > x1 and y2 > y1):
        raise ValueError("The face box must be finite with positive width and height")
    return bbox


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument(
        "--bbox", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"), required=True,
        help="Face bounding box in original-image pixels",
    )
    add_model_arguments(parser, required=True)
    parser.add_argument(
        "--crop", choices=("vlm", "native"), default="vlm",
        help="Use the VLM-guided STAR crop for ArtFace and FSW, or the native crop for CariFace",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        validate_bbox(args.bbox)
    except ValueError as error:
        parser.error(str(error))
    args.image = args.image.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if not args.image.is_file():
        parser.error(f"Image file is missing: {args.image}")
    validate_model_arguments(parser, args)
    return args


def load_geometry_observer(base, adapter):
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    backbone = Qwen3VLForConditionalGeneration.from_pretrained(
        str(base), torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True,
    )
    model = PeftModel.from_pretrained(backbone, str(adapter), is_trainable=False).to("cuda").eval()
    processor = AutoProcessor.from_pretrained(str(adapter), local_files_only=True)
    processor.tokenizer.padding_side = "left"
    return model, processor


def predict_geometry(image, bbox, observer):
    from PIL import Image
    from qwen_vl_utils import process_vision_info

    from process_point import square_crop
    from star_decoder import FLIP2_KEYS, aggregate

    patch, nx, ny, side = square_crop(image, bbox, pad=0.25, out_size=512)
    views = (patch, patch.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
    conversations = [
        [{"role": "system", "content": SYSTEM_PROMPT_68},
         {"role": "user", "content": [{"type": "text", "text": USER_PROMPT_68_BASELINE},
                                     {"type": "image", "image": view}]}]
        for view in views
    ]
    model, processor = observer
    texts = [processor.apply_chat_template(view, tokenize=False, add_generation_prompt=True) for view in conversations]
    images = [process_vision_info(view)[0][0] for view in conversations]
    inputs = processor(text=texts, images=images, return_tensors="pt", padding=True).to(model.device)
    eos_id = processor.tokenizer.eos_token_id
    with torch.inference_mode():
        outputs = model.generate(
            **inputs, max_new_tokens=616, eos_token_id=eos_id, pad_token_id=eos_id,
            do_sample=False, num_beams=1, use_cache=True,
        )
    trimmed = [output[len(input_ids):] for input_ids, output in zip(inputs.input_ids, outputs)]
    responses = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    predictions = {}
    for index, (name, response) in enumerate(zip(FLIP2_KEYS, responses)):
        points = parse_output(response)
        if points is None or len(points) != 68:
            continue
        points = np.asarray(points, dtype=np.float32) / 1000.0 * 512
        if index == 1:
            points = unflip_patch_predictions(points, 512)
        predictions[name] = patch_to_global(points, nx, ny, side, 512).astype(np.float64)
    return aggregate(predictions, "flip2") if predictions else None


def load_state_observer(base, adapter):
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    labels = json.loads((ROOT / "train/facial_state_300w_200.json").read_text(encoding="utf-8"))
    backbone = Qwen3VLForConditionalGeneration.from_pretrained(
        str(base), dtype=torch.bfloat16, local_files_only=True,
    )
    model = PeftModel.from_pretrained(backbone, str(adapter), is_trainable=False).to("cuda").eval()
    processor = AutoProcessor.from_pretrained(str(base), local_files_only=True)
    processor.tokenizer.padding_side = "left"
    return model, processor, labels


def predict_state(image, observer):
    from PIL import Image

    model, processor, labels = observer
    side = max(image.size)
    if side > 896:
        image = image.resize(
            tuple(max(1, round(value * 896 / side)) for value in image.size),
            Image.Resampling.BICUBIC,
        )
    conversation = [
        {"role": "system", "content": labels["system_prompt"]},
        {"role": "user", "content": [{"type": "text", "text": labels["examples"][0]["prompt"]},
                                    {"type": "image", "image": image}]},
    ]
    prompt = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
    encoded = processor(text=[prompt], images=[image], padding=True, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        generated = model.generate(
            **encoded, max_new_tokens=192, do_sample=False, num_beams=1,
            pad_token_id=processor.tokenizer.eos_token_id,
        )
    text, = processor.tokenizer.batch_decode(
        generated[:, encoded["input_ids"].shape[1]:], skip_special_tokens=True,
    )
    state, status = parse_state(text)
    if status != "ok":
        raise ValueError(f"Facial-state decoding failed: {status}")
    return state


def configure_runtime():
    sys.path.insert(0, str(ROOT / "train"))
    if not torch.cuda.is_available():
        raise RuntimeError("VLMark inference requires a CUDA device")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")


def read_rgb(path):
    from PIL import Image

    with Image.open(path) as source:
        return source.convert("RGB")


def load_star(args, temporary):
    from star_decoder import StarAlignment

    aligner = StarAlignment(args.star_weights, 0, Path(temporary), args.star_root)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return aligner


def refine_landmarks(image_path, bbox, crop_mode, geometry, aligner, state_for_image):
    import cv2
    from star_decoder import CONFIG, analyze_with_heatmap, crop_from_bbox, decode_one, disagreement

    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise ValueError(f"Cannot read image: {image_path}")
    factor = 1.10 if crop_mode == "native" else 1.25
    crop = crop_from_bbox(bbox, factor)
    native_pack = analyze_with_heatmap(aligner, image_bgr, *crop)
    expert = native_pack["pred_orig"]
    state = {}
    if geometry is None:
        prediction = expert
        trace = {"base_route": "missing_geometry"}
    else:
        if disagreement(expert, geometry) >= CONFIG["strong_global_threshold"]:
            state = state_for_image(image_path)
        with torch.inference_mode():
            prediction, _, _, trace = decode_one(
                image_bgr, expert, geometry, state, aligner, CONFIG,
                native_pack=native_pack if crop_mode == "native" else None,
            )
    return prediction, expert, state, trace


def main():
    args = arguments()
    configure_runtime()
    image = read_rgb(args.image)
    observer = load_geometry_observer(args.base, args.landmark_adapter)
    geometry = predict_geometry(image, args.bbox, observer)
    del observer
    gc.collect()
    torch.cuda.empty_cache()

    def state_for_image(_path):
        return predict_state(image, load_state_observer(args.base, args.state_adapter))

    with TemporaryDirectory(prefix="vlmark-star-") as temporary:
        aligner = load_star(args, temporary)
        prediction, _, state, trace = refine_landmarks(
            args.image, args.bbox, args.crop, geometry, aligner, state_for_image,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"landmarks": prediction.tolist(), "facial_state": state, "trace": trace},
                   indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
