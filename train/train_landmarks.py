"""Train the 68-point 300W or 29-point COFW landmark model."""

import argparse
import os
import pathlib
import runpy
import sys

# COFW uses its original prompt, mirror metadata and training configuration.
REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
RUN_DIR = REPO_ROOT / "train" / "crossdomain-test" / "runs" / "cofw29_doubledmirror_mild_r32_lr1e5_e20_20260705"
# The training list includes each COFW face and its explicit mirrored sample.
DOUBLED_META = RUN_DIR / "cofw_train_doubled_force_mirror.json"


COFW_SYSTEM_PROMPT = (
    "You are a facial landmark detection system.\n"
    "The task is COFW 29-point facial landmark localization on a cropped face.\n"
    "All coordinates must be integers in [0,1000].\n"
    "Use the viewer's perspective for left and right.\n"
    "For occluded landmarks, infer the anatomically consistent position from visible structure and symmetry.\n"
    "Output only coordinates in the requested format. Do not output explanations, labels, JSON, or extra text."
)


def cofw_user_prompt(num_points: int, layout_name: str) -> str:
    if int(num_points) != 29:
        raise ValueError(f"COFW launcher expected 29 points, got {num_points}")
    return (
        "The input is already a cropped single face prepared for facial landmark detection.\n"
        "Locate the 29 landmarks in the COFW facial landmark layout.\n"
        "The landmarks cover the face boundary, eyebrows, eyes, nose, and mouth, and some may be occluded.\n"
        "Keep a coherent face geometry under occlusion; do not place landmarks on background or occluders.\n"
        "Use viewer left/right.\n"
        "Reply ONLY in this format:\n"
        "x0 y0 | x1 y1 | ... | x28 y28\n"
        "Rules:\n"
        "1) Exactly 29 items separated by ' | '.\n"
        "2) Each item must be two integers x y in [0,1000].\n"
        "3) Output in exact index order from 0 to 28.\n"
        "4) Do not repeat points, skip points, add labels, or add extra text.\n"
        "5) Output one single line only."
    )


def set_default_env() -> None:
    defaults = {
        "QWEN_MULTI_VERSION": "cofw29_doubledmirror_mild_r32_lr1e5_e20_20260705",
        "QWEN_MULTI_OUTPUT_DIR": str(RUN_DIR),
        "QWEN_MULTI_MODEL_NAME": "Qwen/Qwen3-VL-4B-Instruct",
        "QWEN_MULTI_DATASETS": "COFW",
        "QWEN_MULTI_COFW_ROOT": str(REPO_ROOT / "dataset" / "COFW"),
        "QWEN_MULTI_COFW_TRAIN_META": str(DOUBLED_META),
        "QWEN_MULTI_SAMPLE_RATIO": "1.0",
        "QWEN_MULTI_MAX_SAMPLES_PER_DATASET": "0",
        "QWEN_MULTI_SAMPLING_MODE": "by_size",
        "QWEN_MULTI_PROMPT_STYLE": "cofw29",
        "QWEN_MULTI_TRAIN_AUG": "1",
        "QWEN_MULTI_AUG_MODE": "gentle",
        # The explicit mirrored samples already provide horizontal flips.
        "QWEN_MULTI_AUG_RANDOM_HFLIP_PROB": "0.0",
        "QWEN_MULTI_AUG_PAD_CHOICES": "0.20,0.25,0.30",
        "QWEN_MULTI_AUG_PAD_WEIGHTS": "0.25,0.50,0.25",
        "QWEN_MULTI_LORA_R": "32",
        "QWEN_MULTI_LORA_ALPHA": "64",
        "QWEN_MULTI_LORA_DROPOUT": "0.05",
        "QWEN_MULTI_LR": "1e-5",
        "QWEN_MULTI_NUM_EPOCHS": "20",
        "QWEN_MULTI_BATCH_SIZE": "1",
        "QWEN_MULTI_GRAD_ACCUM": "4",
        "QWEN_MULTI_MAX_LENGTH": "1024",
        "QWEN_MULTI_SAVE_STEPS": "500",
        "QWEN_MULTI_SAVE_TOTAL_LIMIT": "4",
        "QWEN_MULTI_LOGGING_STEPS": "20",
        "QWEN_MULTI_USE_SWANLAB": "0",
        "QWEN_MULTI_LOCAL_FILES_ONLY": "1",
        "QWEN_MULTI_AUTO_RESUME": "1",
        "QWEN_MULTI_PREFLIGHT_PREVIEW_SAMPLES": "3",
        "QWEN_MULTI_VERBOSE_LOGS": "1",
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, value)


def prepare_cofw_metadata() -> None:
    if not DOUBLED_META.exists():
        builder = REPO_ROOT / "train/crossdomain-test/build_cofw29_force_mirror_meta.py"
        runpy.run_path(str(builder), run_name="__main__")


def configure_training() -> str:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("300w", "cofw"), required=True)
    parser.add_argument("--base", type=pathlib.Path, help="Local Qwen3-VL-4B-Instruct snapshot")
    parser.add_argument("--output", type=pathlib.Path, help="Training output directory")
    args = parser.parse_args()

    if args.dataset == "300w":
        os.environ.setdefault("QWEN68_LORA_R", "32")
        os.environ.setdefault("QWEN68_MAX_STEPS", "39000")
        os.environ.setdefault("QWEN68_PROJECT_ROOT", os.environ.get("AUGTEST_PROJECT_ROOT", str(REPO_ROOT)))
        model_key, output_key = "QWEN68_BASE_MODEL", "QWEN68_OUTPUT_ROOT"
    else:
        model_key, output_key = "QWEN_MULTI_MODEL_NAME", "QWEN_MULTI_OUTPUT_DIR"
    if args.base is not None:
        os.environ[model_key] = str(args.base.expanduser().resolve())
    if args.output is not None:
        os.environ[output_key] = str(args.output.expanduser().resolve())

    os.chdir(REPO_ROOT)
    return args.dataset


if __name__ == "__main__" and configure_training() == "cofw":
    prepare_cofw_metadata()
    set_default_env()
    if not DOUBLED_META.exists():
        raise FileNotFoundError(f"Missing doubled COFW metadata: {DOUBLED_META}")

    # Original COFW trainer.
    import json
    import math
    import os
    import pathlib
    import random
    import sys
    import time
    from dataclasses import dataclass
    from typing import Dict, List

    import numpy as np
    import torch
    from PIL import Image
    from PIL import ImageEnhance, ImageFilter
    from torch.utils.data import DataLoader, Dataset, IterableDataset
    from transformers import AutoImageProcessor, AutoProcessor, AutoTokenizer, Qwen2VLProcessor, Trainer, TrainingArguments
    from transformers.trainer_callback import ProgressCallback, TrainerCallback
    from tqdm.auto import tqdm

    TRAIN_DIR = pathlib.Path(__file__).resolve().parent
    TRAIN_ROOT = TRAIN_DIR.parent
    if str(TRAIN_DIR) not in sys.path:
        sys.path.insert(0, str(TRAIN_DIR))
    if str(TRAIN_ROOT) not in sys.path:
        sys.path.insert(0, str(TRAIN_ROOT))

    try:
        from transformers import Qwen3VLForConditionalGeneration as QwenVLForConditionalGeneration
        from transformers import Qwen3VLForConditionalGeneration
    except ImportError:
        Qwen3VLForConditionalGeneration = None
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration as QwenVLForConditionalGeneration
        except ImportError:
            from transformers import Qwen2VLForConditionalGeneration as QwenVLForConditionalGeneration

    try:
        from qwen_vl_utils import process_vision_info
    except ImportError:
        def process_vision_info(messages):
            images = []
            for message in messages:
                content = message.get("content", [])
                if not isinstance(content, list):
                    continue
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "image" and "image" in item:
                        images.append(item["image"])
            return images, None

    from heatmap68_utils import load_annotation
    from process_point import get_bounding_box, global2patch, square_crop


    def _env_flag(name: str, default: bool) -> bool:
        value = os.getenv(name)
        if value is None:
            return default
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}


    def log_info(message: str) -> None:
        if _env_flag("QWEN_MULTI_VERBOSE_LOGS", False):
            print(message)


    PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
    EXPERIMENT_VERSION = os.getenv("QWEN_MULTI_VERSION", "v2").strip()

    MODEL_NAME = os.getenv("QWEN_MULTI_MODEL_NAME", "Qwen/Qwen3-VL-4B-Instruct")
    OUTPUT_DIR = pathlib.Path(
        os.getenv(
            "QWEN_MULTI_OUTPUT_DIR",
            str(PROJECT_ROOT / "model" / f"model_output_qwen3_multi_prompt_4b_smallfit_{EXPERIMENT_VERSION}"),
        )
    )

    IMAGE_SIZE = int(os.getenv("QWEN_MULTI_IMAGE_SIZE", "448"))
    CROP_SIZE = int(os.getenv("QWEN_MULTI_CROP_SIZE", "512"))
    PAD_RATIO = float(os.getenv("QWEN_MULTI_PAD", "0.25"))
    MAX_LENGTH = int(os.getenv("QWEN_MULTI_MAX_LENGTH", "1536"))

    BATCH_SIZE = int(os.getenv("QWEN_MULTI_BATCH_SIZE", "1"))
    GRAD_ACCUM_STEPS = int(os.getenv("QWEN_MULTI_GRAD_ACCUM", "4"))
    NUM_EPOCHS = int(os.getenv("QWEN_MULTI_NUM_EPOCHS", "5"))
    LEARNING_RATE = float(os.getenv("QWEN_MULTI_LR", "1e-5"))
    WARMUP_RATIO = float(os.getenv("QWEN_MULTI_WARMUP_RATIO", "0.03"))
    SAVE_STEPS = int(os.getenv("QWEN_MULTI_SAVE_STEPS", "500"))
    SAVE_TOTAL_LIMIT = int(os.getenv("QWEN_MULTI_SAVE_TOTAL_LIMIT", "2"))
    LOGGING_STEPS = int(os.getenv("QWEN_MULTI_LOGGING_STEPS", "10"))
    NUM_WORKERS = int(os.getenv("QWEN_MULTI_NUM_WORKERS", "0"))
    SEED = int(os.getenv("QWEN_MULTI_SEED", "13"))

    LOCAL_FILES_ONLY = _env_flag("QWEN_MULTI_LOCAL_FILES_ONLY", True)
    ENABLE_SWANLAB = _env_flag("QWEN_MULTI_USE_SWANLAB", False)
    AUTO_RESUME = _env_flag("QWEN_MULTI_AUTO_RESUME", True)
    USE_TQDM = _env_flag("QWEN_MULTI_USE_TQDM", True)

    # The small-sample fit uses 10% of each dataset by default.
    SAMPLE_RATIO = float(os.getenv("QWEN_MULTI_SAMPLE_RATIO", "0.1"))
    MAX_SAMPLES_PER_DATASET = int(os.getenv("QWEN_MULTI_MAX_SAMPLES_PER_DATASET", "0"))
    PROMPT_STYLE = os.getenv("QWEN_MULTI_PROMPT_STYLE", "baseline").strip().lower()

    ENABLE_TRAIN_AUG = _env_flag("QWEN_MULTI_TRAIN_AUG", False)
    AUG_MODE = os.getenv("QWEN_MULTI_AUG_MODE", "gentle").strip().lower()
    AUG_RANDOM_HFLIP_PROB = float(os.getenv("QWEN_MULTI_AUG_RANDOM_HFLIP_PROB", "0.0"))
    AUG_PAD_CHOICES = [
        float(x.strip())
        for x in os.getenv("QWEN_MULTI_AUG_PAD_CHOICES", "").split(",")
        if x.strip()
    ]
    AUG_PAD_WEIGHTS = [
        float(x.strip())
        for x in os.getenv("QWEN_MULTI_AUG_PAD_WEIGHTS", "").split(",")
        if x.strip()
    ]

    # Use the observed mixture for the small-sample run and keep dataset rebalancing disabled.
    SAMPLING_MODE = os.getenv("QWEN_MULTI_SAMPLING_MODE", "by_size").strip().lower()
    PREFLIGHT_PREVIEW_SAMPLES = int(os.getenv("QWEN_MULTI_PREFLIGHT_PREVIEW_SAMPLES", "2"))

    LORA_R = int(os.getenv("QWEN_MULTI_LORA_R", "16"))
    LORA_ALPHA = int(os.getenv("QWEN_MULTI_LORA_ALPHA", "32"))
    LORA_DROPOUT = float(os.getenv("QWEN_MULTI_LORA_DROPOUT", "0.05"))

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    processor = AutoProcessor.from_pretrained(MODEL_NAME, use_fast=True, local_files_only=LOCAL_FILES_ONLY)


    def build_processor_and_tokenizer(model_name: str, local_files_only: bool):
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=True,
            local_files_only=local_files_only,
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

        try:
            processor = AutoProcessor.from_pretrained(
                model_name,
                use_fast=True,
                local_files_only=local_files_only,
            )
            if hasattr(processor, "image_processor") and callable(getattr(processor, "apply_chat_template", None)):
                return processor, tokenizer
        except Exception:
            pass

        image_processor = AutoImageProcessor.from_pretrained(
            model_name,
            use_fast=True,
            local_files_only=local_files_only,
        )
        processor = Qwen2VLProcessor(image_processor=image_processor, tokenizer=tokenizer)
        processor.chat_template = getattr(tokenizer, "chat_template", None)
        if not processor.chat_template:
            raise ValueError("processor chat template is missing")
        return processor, tokenizer


    processor, tokenizer = build_processor_and_tokenizer(MODEL_NAME, LOCAL_FILES_ONLY)


    @dataclass
    class DatasetSpec:
        name: str
        dataset_root: pathlib.Path
        train_meta: pathlib.Path
        layout_name: str


    DEFAULT_DATASET_SPECS: Dict[str, DatasetSpec] = {
        "300W": DatasetSpec(
            name="300W",
            dataset_root=pathlib.Path(os.getenv("QWEN_MULTI_300W_ROOT", str(PROJECT_ROOT / "dataset" / "ibug"))),
            train_meta=pathlib.Path(
                os.getenv("QWEN_MULTI_300W_TRAIN_META", str(PROJECT_ROOT / "dataset" / "ibug" / "train.json"))
            ),
            layout_name="300W / dlib 68-point facial landmark layout",
        ),
        "WFLW": DatasetSpec(
            name="WFLW",
            dataset_root=pathlib.Path(os.getenv("QWEN_MULTI_WFLW_ROOT", str(PROJECT_ROOT / "dataset" / "WFLW"))),
            train_meta=pathlib.Path(
                os.getenv("QWEN_MULTI_WFLW_TRAIN_META", str(PROJECT_ROOT / "dataset" / "WFLW" / "train.json"))
            ),
            layout_name="WFLW 98-point facial landmark layout",
        ),
        "COFW": DatasetSpec(
            name="COFW",
            dataset_root=pathlib.Path(os.getenv("QWEN_MULTI_COFW_ROOT", str(PROJECT_ROOT / "dataset" / "COFW"))),
            train_meta=pathlib.Path(
                os.getenv("QWEN_MULTI_COFW_TRAIN_META", str(PROJECT_ROOT / "dataset" / "COFW" / "train.json"))
            ),
            layout_name="COFW facial landmark layout",
        ),
        "SYNREAL68": DatasetSpec(
            name="SYNREAL68",
            dataset_root=pathlib.Path(os.getenv("QWEN_MULTI_SYNREAL68_ROOT", str(PROJECT_ROOT))),
            train_meta=pathlib.Path(
                os.getenv(
                    "QWEN_MULTI_SYNREAL68_TRAIN_META",
                    str(PROJECT_ROOT / "dataset" / "SynReal68" / "qwen68_train_meta_corrected.json"),
                )
            ),
            layout_name="300W / dlib 68-point facial landmark layout",
        ),
    }


    SYSTEM_PROMPT = (
        "You are a facial landmark detection system.\n"
        "All coordinates must be integers in [0,1000].\n"
        "Output only coordinates in the requested format.\n"
        "Do not output explanations, labels, JSON, or extra text."
    )

    FLIP_68_INDICES = np.array(
        [
            16,
            15,
            14,
            13,
            12,
            11,
            10,
            9,
            8,
            7,
            6,
            5,
            4,
            3,
            2,
            1,
            0,
            26,
            25,
            24,
            23,
            22,
            21,
            20,
            19,
            18,
            17,
            27,
            28,
            29,
            30,
            35,
            34,
            33,
            32,
            31,
            45,
            44,
            43,
            42,
            47,
            46,
            39,
            38,
            37,
            36,
            41,
            40,
            54,
            53,
            52,
            51,
            50,
            49,
            48,
            59,
            58,
            57,
            56,
            55,
            64,
            63,
            62,
            61,
            60,
            67,
            66,
            65,
        ],
        dtype=np.int64,
    )

    FLIP_COFW29_INDICES = np.array(
        [
            1,
            0,
            3,
            2,
            6,
            7,
            4,
            5,
            9,
            8,
            11,
            10,
            14,
            15,
            12,
            13,
            17,
            16,
            19,
            18,
            20,
            21,
            23,
            22,
            24,
            25,
            26,
            27,
            28,
        ],
        dtype=np.int64,
    )

    FLIP_WFLW98_INDICES = np.array(
        [
            32,
            31,
            30,
            29,
            28,
            27,
            26,
            25,
            24,
            23,
            22,
            21,
            20,
            19,
            18,
            17,
            16,
            15,
            14,
            13,
            12,
            11,
            10,
            9,
            8,
            7,
            6,
            5,
            4,
            3,
            2,
            1,
            0,
            46,
            45,
            44,
            43,
            42,
            50,
            49,
            48,
            47,
            37,
            36,
            35,
            34,
            33,
            41,
            40,
            39,
            38,
            51,
            52,
            53,
            54,
            59,
            58,
            57,
            56,
            55,
            72,
            71,
            70,
            69,
            68,
            75,
            74,
            73,
            64,
            63,
            62,
            61,
            60,
            67,
            66,
            65,
            82,
            81,
            80,
            79,
            78,
            77,
            76,
            87,
            86,
            85,
            84,
            83,
            92,
            91,
            90,
            89,
            88,
            95,
            94,
            93,
            97,
            96,
        ],
        dtype=np.int64,
    )


    def choose_crop_pad() -> float:
        if not ENABLE_TRAIN_AUG or not AUG_PAD_CHOICES:
            return PAD_RATIO
        weights = AUG_PAD_WEIGHTS if len(AUG_PAD_WEIGHTS) == len(AUG_PAD_CHOICES) else None
        return float(random.choices(AUG_PAD_CHOICES, weights=weights, k=1)[0])


    def maybe_hflip_patch(patch: Image.Image, landmarks: np.ndarray, force: bool) -> tuple[Image.Image, np.ndarray]:
        do_flip = bool(force)
        if ENABLE_TRAIN_AUG and AUG_RANDOM_HFLIP_PROB > 0 and random.random() < AUG_RANDOM_HFLIP_PROB:
            do_flip = not do_flip
        if not do_flip:
            return patch, landmarks

        patch = patch.transpose(Image.FLIP_LEFT_RIGHT)
        landmarks = landmarks.copy()
        landmarks[:, 0] = float(CROP_SIZE) - landmarks[:, 0]
        if landmarks.shape[0] == 68:
            landmarks = landmarks[FLIP_68_INDICES]
        elif landmarks.shape[0] == 29:
            landmarks = landmarks[FLIP_COFW29_INDICES]
        elif landmarks.shape[0] == 98:
            landmarks = landmarks[FLIP_WFLW98_INDICES]
        return patch, landmarks


    def apply_train_photometric_aug(patch: Image.Image) -> Image.Image:
        if not ENABLE_TRAIN_AUG:
            return patch

        mode = AUG_MODE
        if mode in {"none", "off", "0"}:
            return patch

        if mode == "strong":
            brightness = (0.82, 1.18)
            contrast = (0.82, 1.20)
            color = (0.82, 1.18)
            blur_p = 0.16
            sharpen_p = 0.14
        else:
            brightness = (0.90, 1.10)
            contrast = (0.90, 1.12)
            color = (0.90, 1.10)
            blur_p = 0.08
            sharpen_p = 0.08

        patch = ImageEnhance.Brightness(patch).enhance(random.uniform(*brightness))
        patch = ImageEnhance.Contrast(patch).enhance(random.uniform(*contrast))
        patch = ImageEnhance.Color(patch).enhance(random.uniform(*color))

        draw = random.random()
        if draw < blur_p:
            radius = random.uniform(0.15, 0.45 if mode != "strong" else 0.75)
            patch = patch.filter(ImageFilter.GaussianBlur(radius=radius))
        elif draw < blur_p + sharpen_p:
            patch = patch.filter(ImageFilter.SHARPEN)
        return patch


    def build_user_prompt(num_points: int, layout_name: str) -> str:
        if PROMPT_STYLE == "standard68":
            if int(num_points) != 68:
                raise ValueError("PROMPT_STYLE=standard68 only supports 68-point samples")
            return (
                "Locate the 68 facial landmarks on the given face image. "
                "Use the viewer's perspective for left and right. "
                "Output in EXACT order: indices 0 to 67.\n"
            )
        if PROMPT_STYLE == "compact":
            return (
                f"Locate all {num_points} landmarks for the {layout_name} on this cropped face.\n"
                "Use viewer left/right.\n"
                f"Output indices 0 to {num_points - 1} in order as x y | x y | ...\n"
                "Output one line only with no extra text."
            )
        if PROMPT_STYLE == "precision":
            return (
                "The input is already a cropped single face prepared for facial landmark detection.\n"
                f"Locate the {num_points} facial landmarks defined by the {layout_name} on this cropped face.\n"
                "Every landmark must lie on a real facial contour or facial feature, not on background.\n"
                "Pay extra attention to contour turns, eye corners, brow peaks, nose wings, and mouth corners.\n"
                "Use the viewer's perspective for left and right.\n"
                "Reply ONLY in this format:\n"
                f"x0 y0 | x1 y1 | ... | x{num_points - 1} y{num_points - 1}\n"
                "Rules:\n"
                f"1) Exactly {num_points} items separated by ' | '.\n"
                "2) Each item must be two integers x y in [0,1000].\n"
                "3) Never put two points inside one item.\n"
                f"4) Output in EXACT order: indices 0 to {num_points - 1}.\n"
                f"5) Cover the full {layout_name}.\n"
                "6) Do not repeat points.\n"
                "7) Do not add any extra coordinates or text.\n"
                "8) Output one single line only."
            )
        return (
            "The input is already a cropped single face prepared for facial landmark detection.\n"
            f"Locate the {num_points} facial landmarks defined by the {layout_name} on this cropped face.\n"
            "Every landmark must lie on a real facial contour or facial feature, not on background.\n"
            "Use the viewer's perspective for left and right.\n"
            "Reply ONLY in this format:\n"
            f"x0 y0 | x1 y1 | ... | x{num_points - 1} y{num_points - 1}\n"
            "Rules:\n"
            f"1) Exactly {num_points} items separated by ' | '.\n"
            "2) Each item must be two integers x y in [0,1000].\n"
            "3) Never put four numbers or two points inside one item.\n"
            f"4) Output in EXACT order: indices 0 to {num_points - 1}.\n"
            f"5) Cover the full {layout_name}.\n"
            "6) Do not repeat points.\n"
            "7) Stop immediately after the last coordinate pair.\n"
            "8) Do not add any extra coordinates or text.\n"
            "9) Output one single line only."
        )


    def build_gt_response(landmarks_0_1000: np.ndarray) -> str:
        parts = []
        for x, y in landmarks_0_1000:
            x = int(max(0, min(1000, x)))
            y = int(max(0, min(1000, y)))
            parts.append(f"{x} {y}")
        return " | ".join(parts)


    def build_system_prompt(num_points: int) -> str:
        if PROMPT_STYLE == "standard68":
            if int(num_points) != 68:
                raise ValueError("PROMPT_STYLE=standard68 only supports 68-point samples")
            return (
                "You are a facial landmark detection system.\n"
                "Reply ONLY in this format:\n"
                "x0 y0 | x1 y1 | ... | x67 y67 (exactly 68 items)\n"
                "Rules:\n"
                "1) Exactly 68 items separated by ' | '.\n"
                "2) Each item: x y (integers in [0,1000]).\n"
                "3) No other text."
            )
        return SYSTEM_PROMPT


    def set_seed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


    def _normalize_path_text(path_text: str) -> str:
        return os.path.normpath(str(path_text).replace("\\", os.sep))


    def resolve_path(path_text: str, dataset_root: pathlib.Path, meta_path: pathlib.Path) -> pathlib.Path:
        normalized = pathlib.Path(_normalize_path_text(path_text))
        if normalized.is_absolute():
            return normalized.expanduser().absolute()

        normalized_text = str(normalized).replace("\\", "/")
        if normalized_text.startswith("./dataset/") or normalized_text.startswith("dataset/"):
            return (PROJECT_ROOT / normalized).expanduser().absolute()
        if normalized_text.startswith("./") and "dataset/" in normalized_text:
            return (PROJECT_ROOT / normalized).expanduser().absolute()
        return (dataset_root / normalized).expanduser().absolute()


    class PromptConstrainedLandmarkDataset(Dataset):
        def __init__(self, spec: DatasetSpec):
            self.spec = spec
            self.total_valid_samples = 0
            self.samples = self._load_samples()

        def _load_samples(self) -> List[Dict]:
            if not self.spec.train_meta.exists():
                raise FileNotFoundError(f"train metadata not found: {self.spec.train_meta}")

            with open(self.spec.train_meta, "r", encoding="utf-8") as f:
                metadata = json.load(f)

            samples = []
            point_counts = set()

            for meta_index, item in enumerate(metadata):
                annotation = load_annotation(item, str(self.spec.dataset_root))
                if annotation is None:
                    continue

                landmarks = np.asarray(annotation["landmarks"], dtype=np.float32)
                if landmarks.ndim != 2 or landmarks.shape[1] != 2 or len(landmarks) == 0:
                    continue

                image_path = resolve_path(item["image_path"], self.spec.dataset_root, self.spec.train_meta)
                if not image_path.exists():
                    continue

                point_counts.add(int(landmarks.shape[0]))
                samples.append(
                    {
                        "meta_index": int(meta_index),
                        "meta_item": item,
                        "image_path": str(image_path),
                        "landmarks": landmarks,
                        "point_count": int(landmarks.shape[0]),
                    }
                )

            if not samples:
                raise ValueError(f"empty dataset for {self.spec.name}: {self.spec.train_meta}")

            self.total_valid_samples = len(samples)
            random.shuffle(samples)

            # Apply the sampling ratio before the absolute sample limit.
            if SAMPLE_RATIO < 1.0:
                keep_n = max(1, int(len(samples) * SAMPLE_RATIO))
                samples = samples[:keep_n]

            if MAX_SAMPLES_PER_DATASET > 0:
                samples = samples[:MAX_SAMPLES_PER_DATASET]

            log_info(
                f"[dataset] {self.spec.name}: samples={len(samples)} "
                f"point_counts={sorted(point_counts)} meta={self.spec.train_meta}"
            )
            return samples

        def __len__(self) -> int:
            return len(self.samples)

        def __getitem__(self, idx: int) -> Dict:
            sample = self.samples[idx]
            image = Image.open(sample["image_path"]).convert("RGB")
            landmarks = sample["landmarks"].copy()

            bbox = get_bounding_box(landmarks)
            crop_pad = choose_crop_pad()
            patch, nx1, ny1, scale = square_crop(
                image,
                bbox,
                pad=crop_pad,
                out_size=CROP_SIZE,
            )
            patch_landmarks = np.asarray(
                global2patch(landmarks, nx1, ny1, scale, CROP_SIZE),
                dtype=np.float32,
            )
            patch_landmarks = np.clip(patch_landmarks, 0, CROP_SIZE - 1)
            force_mirror = bool(sample["meta_item"].get("force_mirror", False))
            patch, patch_landmarks = maybe_hflip_patch(patch, patch_landmarks, force=force_mirror)
            patch = apply_train_photometric_aug(patch)

            landmarks_0_1000 = patch_landmarks / float(CROP_SIZE) * 1000.0
            response_text = build_gt_response(landmarks_0_1000)
            prompt_text = build_user_prompt(
                num_points=int(sample["point_count"]),
                layout_name=self.spec.layout_name,
            )

            input_messages = [
                {"role": "system", "content": build_system_prompt(sample["point_count"])},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_text},
                        {"type": "image", "image": patch},
                    ],
                },
            ]

            prompt = processor.apply_chat_template(
                input_messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            image_inputs, _ = process_vision_info(input_messages)
            inputs = processor(
                text=[prompt],
                images=image_inputs,
                return_tensors="pt",
                padding=False,
            )

            response = tokenizer(response_text, add_special_tokens=False)

            pixel_values = inputs.pixel_values
            if pixel_values.ndim == 3 and pixel_values.shape[0] == 1:
                pixel_values = pixel_values.squeeze(0)

            image_grid_thw = inputs.image_grid_thw
            if image_grid_thw.ndim == 1:
                image_grid_thw = image_grid_thw.unsqueeze(0)

            mm_token_type_ids = getattr(inputs, "mm_token_type_ids", None)
            if mm_token_type_ids is not None:
                mm_token_type_ids = mm_token_type_ids.squeeze(0)

            return {
                "dataset_name": self.spec.name,
                "input_ids": inputs.input_ids.squeeze(0),
                "attention_mask": inputs.attention_mask.squeeze(0),
                "pixel_values": pixel_values,
                "image_grid_thw": image_grid_thw,
                "mm_token_type_ids": mm_token_type_ids,
                "response_input_ids": response["input_ids"],
                "response_attention_mask": response["attention_mask"],
                "point_count": int(sample["point_count"]),
                "response_text": response_text,
            }


    def collate_examples(examples: List[Dict]) -> Dict[str, torch.Tensor]:
        batch = {
            "input_ids": [],
            "attention_mask": [],
            "labels": [],
            "pixel_values": [],
            "image_grid_thw": [],
            "mm_token_type_ids": [],
        }
        has_mm_token_type_ids = all(item.get("mm_token_type_ids") is not None for item in examples)

        for item in examples:
            input_ids = item["input_ids"].tolist()
            attn_mask = item["attention_mask"].tolist()
            mm_token_type_ids = item["mm_token_type_ids"].tolist() if has_mm_token_type_ids else None
            resp_ids = list(item["response_input_ids"])
            resp_mask = list(item["response_attention_mask"])

            remaining = MAX_LENGTH - len(input_ids) - 1
            if remaining < 0:
                raise ValueError(
                    f"prompt length overflow: dataset={item.get('dataset_name')} "
                    f"point_count={item.get('point_count')} prompt_tokens={len(input_ids)} "
                    f"max_length={MAX_LENGTH}"
                )
            if len(resp_ids) > remaining:
                raise ValueError(
                    f"response would be truncated: dataset={item.get('dataset_name')} "
                    f"point_count={item.get('point_count')} prompt_tokens={len(input_ids)} "
                    f"response_tokens={len(resp_ids)} remaining={remaining} "
                    f"max_length={MAX_LENGTH}"
                )

            final_input_ids = input_ids + resp_ids + [tokenizer.eos_token_id]
            final_attn_mask = attn_mask + resp_mask + [1]
            final_labels = [-100] * len(input_ids) + resp_ids + [tokenizer.eos_token_id]
            if mm_token_type_ids is not None:
                final_mm_token_type_ids = mm_token_type_ids + [0] * (len(resp_ids) + 1)

            pad_len = MAX_LENGTH - len(final_input_ids)
            if pad_len < 0:
                continue
            if pad_len > 0:
                final_input_ids += [tokenizer.pad_token_id] * pad_len
                final_attn_mask += [0] * pad_len
                final_labels += [-100] * pad_len
                if mm_token_type_ids is not None:
                    final_mm_token_type_ids += [0] * pad_len

            batch["input_ids"].append(final_input_ids)
            batch["attention_mask"].append(final_attn_mask)
            batch["labels"].append(final_labels)
            batch["pixel_values"].append(item["pixel_values"])
            batch["image_grid_thw"].append(item["image_grid_thw"])
            if mm_token_type_ids is not None:
                batch["mm_token_type_ids"].append(final_mm_token_type_ids)

        if not batch["input_ids"]:
            raise ValueError("empty batch after collation; increase MAX_LENGTH or inspect prompts")

        output = {
            "input_ids": torch.tensor(batch["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(batch["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(batch["labels"], dtype=torch.long),
            "pixel_values": torch.cat(batch["pixel_values"], dim=0),
            "image_grid_thw": torch.cat(batch["image_grid_thw"], dim=0),
        }
        if has_mm_token_type_ids:
            output["mm_token_type_ids"] = torch.tensor(batch["mm_token_type_ids"], dtype=torch.long)
        return output


    def _count_response_points(response_text: str) -> int:
        return len([chunk for chunk in response_text.split("|") if chunk.strip()])


    def _tail_preview(response_text: str, keep_items: int = 3) -> str:
        parts = [chunk.strip() for chunk in response_text.split("|") if chunk.strip()]
        if not parts:
            return ""
        return " | ".join(parts[-keep_items:])


    def run_preflight_checks(datasets: Dict[str, Dataset]) -> None:
        print("\n[preflight] Checking training sample lengths and landmark counts")
        print(
            f"[preflight] MAX_LENGTH={MAX_LENGTH} CROP_SIZE={CROP_SIZE} "
            f"PAD_RATIO={PAD_RATIO} SAMPLE_RATIO={SAMPLE_RATIO} "
            f"PROMPT_STYLE={PROMPT_STYLE} SAMPLING_MODE={SAMPLING_MODE} "
            f"VERSION={EXPERIMENT_VERSION} TRAIN_AUG={ENABLE_TRAIN_AUG} "
            f"AUG_MODE={AUG_MODE} AUG_RANDOM_HFLIP_PROB={AUG_RANDOM_HFLIP_PROB} "
            f"AUG_PAD_CHOICES={AUG_PAD_CHOICES or [PAD_RATIO]}"
        )

        for name, dataset in datasets.items():
            preview_count = min(PREFLIGHT_PREVIEW_SAMPLES, len(dataset))
            print(f"[preflight] dataset={name} samples={len(dataset)} preview={preview_count}")
            for preview_idx in range(preview_count):
                item = dataset[preview_idx]
                prompt_tokens = int(item["input_ids"].shape[0])
                response_tokens = len(item["response_input_ids"])
                total_tokens = prompt_tokens + response_tokens + 1
                remaining = MAX_LENGTH - prompt_tokens - 1
                truncated = response_tokens > remaining
                point_count = int(item["point_count"])
                parsed_points = _count_response_points(item["response_text"])
                status = "OK"

                if parsed_points != point_count:
                    status = "POINT_COUNT_MISMATCH"
                elif remaining < 0:
                    status = "PROMPT_OVERFLOW"
                elif truncated:
                    status = "RESPONSE_TRUNCATED"

                print(
                    f"[preflight] {name} sample={preview_idx + 1}/{preview_count} "
                    f"points={parsed_points}/{point_count} "
                    f"prompt_tokens={prompt_tokens} response_tokens={response_tokens} "
                    f"total_tokens={total_tokens} remaining={remaining} status={status}"
                )
                print(f"[preflight] {name} sample={preview_idx + 1} gt_tail={_tail_preview(item['response_text'])}")

                if status != "OK":
                    raise ValueError(
                        f"preflight failed: dataset={name} sample={preview_idx + 1} status={status}. "
                        f"Increase MAX_LENGTH or inspect prompt/response formatting."
                    )

        try:
            answer = input("\n[preflight] Preflight passed. Enter y to start training or any other key to exit: ").strip().lower()
        except EOFError as e:
            raise RuntimeError("preflight confirmation requires an interactive terminal") from e

        if answer not in {"y", "yes"}:
            raise SystemExit("training cancelled by user after preflight")


    def export_train_subset_manifest(datasets: Dict[str, PromptConstrainedLandmarkDataset]) -> pathlib.Path:
        manifest_path = OUTPUT_DIR / "train_subset_manifest.json"
        payload = {
            "experiment_version": EXPERIMENT_VERSION,
            "sample_ratio": SAMPLE_RATIO,
            "max_samples_per_dataset": MAX_SAMPLES_PER_DATASET,
            "sampling_mode": SAMPLING_MODE,
            "prompt_style": PROMPT_STYLE,
            "seed": SEED,
            "datasets": {},
        }
        for name, dataset in datasets.items():
            payload["datasets"][name] = {
                "dataset_root": str(dataset.spec.dataset_root),
                "train_meta": str(dataset.spec.train_meta),
                "layout_name": dataset.spec.layout_name,
                "num_selected_samples": len(dataset.samples),
                "num_valid_samples_before_sampling": int(dataset.total_valid_samples),
                "samples": [
                    {
                        "meta_index": int(sample["meta_index"]),
                        "image_path": sample["image_path"],
                        "point_count": int(sample["point_count"]),
                        "meta_item": sample["meta_item"],
                    }
                    for sample in dataset.samples
                ],
            }
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return manifest_path


    def build_enabled_specs() -> List[DatasetSpec]:
        enabled_names = [
            name.strip().upper()
            for name in os.getenv("QWEN_MULTI_DATASETS", "300W,WFLW,COFW").split(",")
            if name.strip()
        ]
        name_map = {k.upper(): v for k, v in DEFAULT_DATASET_SPECS.items()}

        specs = []
        for name in enabled_names:
            if name not in name_map:
                raise ValueError(f"unsupported dataset name: {name}")
            specs.append(name_map[name])
        return specs


    class RoundRobinBatchIterableDataset(IterableDataset):
        def __init__(
            self,
            datasets: Dict[str, Dataset],
            batch_size: int,
            collate_fn,
            seed: int,
            sampling_mode: str = "equal_dataset",
        ):
            self.datasets = datasets
            self.dataset_names = list(datasets.keys())
            self.batch_size = max(1, int(batch_size))
            self.collate_fn = collate_fn
            self.seed = int(seed)
            self.epoch = 0
            self.sampling_mode = str(sampling_mode).strip().lower()
            if self.sampling_mode not in {"equal_dataset", "by_size", "sqrt_size"}:
                raise ValueError(f"unsupported sampling mode: {self.sampling_mode}")

        def set_epoch(self, epoch: int) -> None:
            self.epoch = int(epoch)

        def set_batch_size(self, batch_size: int) -> None:
            self.batch_size = max(1, int(batch_size))

        def __len__(self) -> int:
            batch_counts = [math.ceil(len(dataset) / self.batch_size) for dataset in self.datasets.values()]
            total_batches = sum(batch_counts)
            return total_batches

        def _compute_target_counts(self, base_counts: Dict[str, int]) -> Dict[str, int]:
            total_batches = sum(base_counts.values())

            if self.sampling_mode == "by_size":
                return dict(base_counts)

            if self.sampling_mode == "equal_dataset":
                dataset_count = len(self.dataset_names)
                base_target = total_batches // dataset_count
                remainder = total_batches % dataset_count
                return {
                    name: base_target + (1 if offset < remainder else 0)
                    for offset, name in enumerate(self.dataset_names)
                }

            # sqrt_size
            weights = {name: math.sqrt(float(count)) for name, count in base_counts.items()}
            weight_sum = sum(weights.values())
            raw_targets = {
                name: (weights[name] / weight_sum) * total_batches
                for name in self.dataset_names
            }
            target_counts = {
                name: max(1, int(math.floor(raw_targets[name])))
                for name in self.dataset_names
            }

            assigned = sum(target_counts.values())
            if assigned < total_batches:
                remainders = sorted(
                    self.dataset_names,
                    key=lambda name: (raw_targets[name] - target_counts[name], raw_targets[name]),
                    reverse=True,
                )
                for idx in range(total_batches - assigned):
                    target_counts[remainders[idx % len(remainders)]] += 1
            elif assigned > total_batches:
                remainders = sorted(
                    self.dataset_names,
                    key=lambda name: (target_counts[name] - raw_targets[name], target_counts[name]),
                    reverse=True,
                )
                remaining = assigned - total_batches
                for name in remainders:
                    if remaining <= 0:
                        break
                    reducible = min(remaining, max(0, target_counts[name] - 1))
                    target_counts[name] -= reducible
                    remaining -= reducible

            return target_counts

        def _make_shuffled_batches(self, name: str, offset: int, cycle_idx: int) -> List[List[int]]:
            dataset = self.datasets[name]
            rng = np.random.default_rng(
                self.seed + self.epoch * 100003 + offset * 1009 + cycle_idx * 7919
            )
            indices = rng.permutation(len(dataset)).tolist()
            return [indices[i: i + self.batch_size] for i in range(0, len(indices), self.batch_size)]

        def __iter__(self):
            worker_info = torch.utils.data.get_worker_info()
            if worker_info is not None and worker_info.num_workers != 1:
                raise RuntimeError("RoundRobinBatchIterableDataset only supports dataloader_num_workers=0.")

            per_dataset_batches = {}
            base_counts = {}

            for offset, name in enumerate(self.dataset_names):
                batches = self._make_shuffled_batches(name, offset=offset, cycle_idx=0)
                per_dataset_batches[name] = batches
                base_counts[name] = len(batches)

            target_counts = self._compute_target_counts(base_counts)

            if self.sampling_mode != "by_size":
                for offset, name in enumerate(self.dataset_names):
                    cycle_idx = 1
                    while len(per_dataset_batches[name]) < target_counts[name]:
                        per_dataset_batches[name].extend(
                            self._make_shuffled_batches(name, offset=offset, cycle_idx=cycle_idx)
                        )
                        cycle_idx += 1
                    per_dataset_batches[name] = per_dataset_batches[name][: target_counts[name]]

            positions = {name: 0 for name in self.dataset_names}
            active_names = list(self.dataset_names)

            while active_names:
                for name in list(active_names):
                    batches = per_dataset_batches[name]
                    position = positions[name]
                    if position >= target_counts[name]:
                        active_names.remove(name)
                        continue

                    batch_indices = batches[position]
                    positions[name] += 1
                    examples = [self.datasets[name][idx] for idx in batch_indices]
                    yield self.collate_fn(examples)


    class StepSummaryProgressCallback(TrainerCallback):
        def __init__(self, num_epochs: int):
            self.num_epochs = int(num_epochs)
            self.train_start_time = None
            self.training_bar = None
            self.current_step = 0

        def on_train_begin(self, args, state, control, **kwargs):
            self.train_start_time = time.time()
            if state.is_world_process_zero:
                self.training_bar = tqdm(total=state.max_steps, dynamic_ncols=True)
            self.current_step = 0
            return control

        def on_step_end(self, args, state, control, **kwargs):
            if state.is_world_process_zero and self.training_bar is not None:
                self.training_bar.update(state.global_step - self.current_step)
                self.current_step = state.global_step
            return control

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not state.is_world_process_zero or self.training_bar is None or not logs:
                return control

            loss = logs.get("loss")
            learning_rate = logs.get("learning_rate")
            if loss is None or learning_rate is None:
                return control

            elapsed = 0.0 if self.train_start_time is None else time.time() - self.train_start_time
            epoch_value = float(logs.get("epoch", state.epoch or 0.0))
            epoch_index = min(self.num_epochs, max(1, int(math.ceil(max(epoch_value, 1e-12) - 1e-12))))

            self.training_bar.set_postfix(loss=f"{float(loss):.6f}", lr=f"{float(learning_rate):.2e}")
            self.training_bar.write(
                f"[step {int(state.global_step)}] epoch={epoch_index}/{self.num_epochs} "
                f"avg_loss={float(loss):.6f} lr={float(learning_rate):.2e} "
                f"elapsed={elapsed / 60.0:.1f}m"
            )
            return control

        def on_train_end(self, args, state, control, **kwargs):
            if state.is_world_process_zero and self.training_bar is not None:
                self.training_bar.close()
                self.training_bar = None
            return control


    class RoundRobinTrainer(Trainer):
        def get_train_dataloader(self) -> DataLoader:
            if self.train_dataset is None:
                raise ValueError("Trainer: training requires a train_dataset.")

            if not isinstance(self.train_dataset, RoundRobinBatchIterableDataset):
                raise TypeError("RoundRobinTrainer expects RoundRobinBatchIterableDataset as train_dataset.")

            if self.args.dataloader_num_workers != 0:
                raise ValueError("RoundRobinTrainer currently requires dataloader_num_workers=0.")

            self.train_dataset.set_batch_size(self._train_batch_size)
            dataloader = DataLoader(
                self.train_dataset,
                batch_size=None,
                num_workers=0,
                pin_memory=self.args.dataloader_pin_memory,
            )
            setattr(dataloader, "set_epoch", self.train_dataset.set_epoch)
            return dataloader


    def create_model(resume_dir: pathlib.Path | None = None) -> torch.nn.Module:
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model

        assert torch.cuda.is_available(), "A CUDA device is required."
        log_info(
            f"[device] {torch.cuda.get_device_name(0)} "
            f"memory={torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB"
        )

        model_kwargs = {
            "torch_dtype": torch.bfloat16,
            "low_cpu_mem_usage": True,
            "local_files_only": LOCAL_FILES_ONLY,
        }

        if "Qwen3-VL" in MODEL_NAME and Qwen3VLForConditionalGeneration is not None:
            model = Qwen3VLForConditionalGeneration.from_pretrained(
                MODEL_NAME,
                **model_kwargs,
            )
        else:
            model = QwenVLForConditionalGeneration.from_pretrained(
                MODEL_NAME,
                **model_kwargs,
            )
        model.to(DEVICE)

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
            "down_proj",
        ]
        projection_modules_to_save = [
            "visual.merger.ln_q",
            "visual.merger.mlp.0",
            "visual.merger.mlp.2",
        ]

        if resume_dir is not None:
            try:
                model = PeftModel.from_pretrained(model, str(resume_dir), is_trainable=True)
            except TypeError:
                model = PeftModel.from_pretrained(model, str(resume_dir))
                for name, param in model.named_parameters():
                    if "lora_" in name or "modules_to_save" in name:
                        param.requires_grad = True
        else:
            lora_config = LoraConfig(
                r=LORA_R,
                lora_alpha=LORA_ALPHA,
                target_modules=llm_target_modules,
                lora_dropout=LORA_DROPOUT,
                bias="none",
                task_type=TaskType.CAUSAL_LM,
                inference_mode=False,
                modules_to_save=projection_modules_to_save,
            )
            model = get_peft_model(model, lora_config)

        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

        if _env_flag("QWEN_MULTI_VERBOSE_LOGS", False):
            model.print_trainable_parameters()

        return model


    def find_trainer_resume_checkpoint(output_dir: pathlib.Path) -> pathlib.Path | None:
        explicit = os.getenv("QWEN_MULTI_RESUME_DIR")
        if explicit:
            candidate = pathlib.Path(explicit).expanduser().resolve()
            if candidate.is_dir():
                return candidate
            raise FileNotFoundError(f"resume checkpoint not found: {candidate}")

        if not AUTO_RESUME or not output_dir.exists():
            return None

        checkpoints = []
        for child in output_dir.iterdir():
            if not child.is_dir() or not child.name.startswith("checkpoint-"):
                continue
            try:
                step = int(child.name.split("-")[-1])
            except ValueError:
                continue
            checkpoints.append((step, child.stat().st_mtime, child))

        if not checkpoints:
            return None

        checkpoints.sort(key=lambda item: (item[0], item[1]))
        return checkpoints[-1][2]


    def train_model() -> None:
        set_seed(SEED)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        specs = build_enabled_specs()
        datasets = {}
        dataset_counts = {}

        for spec in specs:
            if not spec.train_meta.exists():
                print(f"[skip] {spec.name}: missing metadata {spec.train_meta}")
                continue

            dataset = PromptConstrainedLandmarkDataset(spec)
            datasets[spec.name] = dataset
            dataset_counts[spec.name] = len(dataset)

        if not datasets:
            raise ValueError("No usable datasets found. Check the 300W, WFLW, or COFW train.json paths.")

        run_preflight_checks(datasets)
        manifest_path = export_train_subset_manifest(datasets)

        with open(OUTPUT_DIR / "dataset_summary.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "experiment_version": EXPERIMENT_VERSION,
                    "sample_ratio": SAMPLE_RATIO,
                    "max_samples_per_dataset": MAX_SAMPLES_PER_DATASET,
                    "sampling_mode": SAMPLING_MODE,
                    "prompt_style": PROMPT_STYLE,
                    "train_subset_manifest": str(manifest_path),
                    "dataset_counts": dataset_counts,
                    "dataset_total_valid_counts": {
                        name: int(dataset.total_valid_samples)
                        for name, dataset in datasets.items()
                    },
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

        if NUM_WORKERS != 0:
            raise ValueError("This version of RoundRobinTrainer requires QWEN_MULTI_NUM_WORKERS=0.")

        train_dataset = RoundRobinBatchIterableDataset(
            datasets=datasets,
            batch_size=BATCH_SIZE,
            collate_fn=collate_examples,
            seed=SEED,
            sampling_mode=SAMPLING_MODE,
        )

        log_info(
            f"[train] sampling_mode={SAMPLING_MODE} "
            f"micro_batches_per_epoch={len(train_dataset)}"
        )

        model = create_model()

        trainer_output_dir = OUTPUT_DIR / "output"
        training_args = TrainingArguments(
            output_dir=str(trainer_output_dir),
            per_device_train_batch_size=BATCH_SIZE,
            gradient_accumulation_steps=GRAD_ACCUM_STEPS,
            learning_rate=LEARNING_RATE,
            num_train_epochs=NUM_EPOCHS,
            dataloader_num_workers=0,
            ddp_find_unused_parameters=False,
            gradient_checkpointing=True,
            logging_dir=str(OUTPUT_DIR / "logs"),
            logging_steps=LOGGING_STEPS,
            save_steps=SAVE_STEPS,
            save_total_limit=SAVE_TOTAL_LIMIT,
            warmup_ratio=WARMUP_RATIO,
            bf16=True,
            remove_unused_columns=False,
            optim="adamw_torch",
            disable_tqdm=not USE_TQDM,
            report_to=[],
        )

        callbacks = []
        if USE_TQDM:
            callbacks.append(StepSummaryProgressCallback(NUM_EPOCHS))

        trainer = RoundRobinTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            data_collator=collate_examples,
            callbacks=callbacks,
        )

        if USE_TQDM:
            trainer.remove_callback(ProgressCallback)

        resume_checkpoint = find_trainer_resume_checkpoint(trainer_output_dir)
        if resume_checkpoint is not None:
            trainer.train(resume_from_checkpoint=str(resume_checkpoint))
        else:
            trainer.train()

        final_dir = OUTPUT_DIR / "face_landmark_model"
        model.save_pretrained(str(final_dir))
        processor.save_pretrained(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))



    SYSTEM_PROMPT = COFW_SYSTEM_PROMPT
    build_system_prompt = lambda num_points: COFW_SYSTEM_PROMPT
    build_user_prompt = cofw_user_prompt
    print("[cofw-doubled-mirror] run_dir=", RUN_DIR)
    print("[cofw-doubled-mirror] train_meta=", os.environ["QWEN_MULTI_COFW_TRAIN_META"])
    print("[cofw-doubled-mirror] hflip_prob=", os.environ["QWEN_MULTI_AUG_RANDOM_HFLIP_PROB"])
    print("[cofw-doubled-mirror] epochs=", os.environ["QWEN_MULTI_NUM_EPOCHS"])
    train_model()
    sys.exit(0)

if __name__ == "__main__":
    # Resolve process_point from the same directory as the original 300W script.
    sys.path.insert(0, str(REPO_ROOT / "train/aug-test"))


# Original 300W model and training code follows.
import os
import json
import torch
import pathlib
import numpy as np
import random
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch import nn
import torch.nn.functional as F
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from transformers import (
    Qwen3VLForConditionalGeneration,
    AutoImageProcessor,
    AutoTokenizer,
    AutoProcessor,
    AutoConfig
)
from qwen_vl_utils import process_vision_info
from transformers import TrainingArguments, Trainer
from peft import LoraConfig, PeftModel, get_peft_model, TaskType
import swanlab
from swanlab.integration.transformers import SwanLabCallback
from process_point import convert_to_qwen25vl_format, square_crop, global2patch, get_bounding_box

# ------------------ Configuration ------------------
PROJECT_ROOT = pathlib.Path(os.getenv("QWEN68_PROJECT_ROOT", os.getenv("AUGTEST_PROJECT_ROOT", os.environ.get("PWD", "."))).strip())
DATASET_ROOT = PROJECT_ROOT / "dataset" / "300W"
# The 300W metadata stores image paths relative to the iBUG image directory.
IMAGE_ROOT = PROJECT_ROOT / "dataset" / "ibug"
# model_name = "Qwen/Qwen2.5-VL-3B-Instruct"  # Alternative 3B base model
model_name = os.getenv("QWEN68_BASE_MODEL", "Qwen/Qwen3-VL-4B-Instruct").strip()
BATCH_SIZE = int(os.getenv("QWEN68_BATCH_SIZE", "1"))  # Adjust to fit available GPU memory.
NUM_EPOCHS = int(os.getenv("QWEN68_NUM_EPOCHS", "40"))
LEARNING_RATE = float(os.getenv("QWEN68_LR", "1e-5"))
MAX_LENGTH = 1024
WINDOW_SIZE = 14
IMAGE_SIZE = 448  # Match the Qwen-VL input size.
SAMPLES_PER_IMAGE = 8
out_size = 512
AUGMENT_TRAIN = os.getenv("QWEN68_AUGMENT_TRAIN", "1") != "0"
RUN_SUFFIX = os.getenv("QWEN68_RUN_SUFFIX", "aug").strip()
OUTPUT_ROOT = os.getenv("QWEN68_OUTPUT_ROOT", f"./model/model_output_qwen3_{RUN_SUFFIX}").strip()
MAX_STEPS_OVERRIDE = int(os.getenv("QWEN68_MAX_STEPS", "0"))
# Checkpoint steps count optimizer updates after gradient accumulation.
SAVE_STEPS = int(os.getenv("QWEN68_SAVE_STEPS", "500"))
SAVE_TOTAL_LIMIT = int(os.getenv("QWEN68_SAVE_TOTAL_LIMIT", "1"))
GRAD_ACCUM_STEPS = int(os.getenv("QWEN68_GRAD_ACCUM", "4"))
OVERSAMPLE_HELEN = int(os.getenv("QWEN68_OVERSAMPLE_HELEN", "1"))
OVERSAMPLE_LFPW = int(os.getenv("QWEN68_OVERSAMPLE_LFPW", "1"))
OVERSAMPLE_AFW = int(os.getenv("QWEN68_OVERSAMPLE_AFW", "1"))
INIT_ADAPTER = os.getenv("QWEN68_INIT_ADAPTER", "").strip()
USE_SWANLAB = False
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
processor = AutoProcessor.from_pretrained(model_name, use_fast=True, local_files_only=True)
tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, local_files_only=True)

# system_prompt = """
# You are a facial landmark detection specialist. You must respond ONLY with coordinates in the exact format "x y" where x and y are integers.
# Example of a valid response: 0123 0456
# Example of an invalid response: The coordinate is 123, 456.
# Do not include any additional text or explanation.
# """

# special tokens for location encoding
N_POS = 1000  # Coordinate range [0, 1000]
LOC_START_TOKEN = "[LOC_START]"
LOC_END_TOKEN = "[LOC_END]"

system_prompt = ""
user_prompt = (
    "point to left mouth corner of the human face, output the coordinates in JSON format."
)

# Map semantically distinct dlib 68-point landmarks.

# 15 anchors. Use the fixed short label for each dlib index.
# ANCHOR_LABELS = [
#     (8,  "ChinTip"),
#     (17, "LEBrowIn"),
#     (21, "LEBrowOut"),
#     (22, "REBrowIn"),
#     (26, "REBrowOut"),
#     (27, "NoseBridgeTop"),
#     (33, "NoseTip"),
#     (36, "LEyeOut"),
#     (39, "LEyeIn"),
#     (42, "REyeIn"),
#     (45, "REyeOut"),
#     (48, "LMouth"),
#     (51, "UpperLip"),
#     (54, "RMouth"),
#     (57, "LowerLip"),
# ]
# 23 anchors. Use the fixed short label for each dlib index.
ANCHOR_LABELS = [
    # ---- jaw / face width constraints ----
    (0,  "JawTopLeft"),
    (2,  "CheekLeft"),
    (4,  "JawAngleLeft"),
    (6,  "JawMidLeft"),
    (8,  "ChinTip"),
    (10, "JawMidRight"),
    (12, "JawAngleRight"),
    (14, "CheekRight"),
    (16, "JawTopRight"),

    # ---- brows ----
    (17, "LEBrowIn"),
    (21, "LEBrowOut"),
    (22, "REBrowIn"),
    (26, "REBrowOut"),

    # ---- nose ----
    (27, "NoseBridgeTop"),
    (31, "NostrilLeft"),
    (33, "NoseTip"),
    (35, "NostrilRight"),

    # ---- eyes ----
    (36, "LEyeOut"),
    (39, "LEyeIn"),
    (42, "REyeIn"),
    (45, "REyeOut"),

    # ---- mouth ----
    (48, "LMouth"),
    (51, "UpperLip"),
    (54, "RMouth"),
    (57, "LowerLip"),
]

LABEL_ORDER = [lab for _, lab in ANCHOR_LABELS]
INDEX_BY_LABEL = {lab: idx for idx, lab in ANCHOR_LABELS}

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
USER_PROMPT_68_PRECISION = (
    "Locate all 68 facial landmarks with maximum geometric precision. "
    "Pay extra attention to jawline, eyebrows, eye corners, nose wings, and mouth corners. "
    "Use viewer left/right. "
    "Output indices 0..67 in exact order as x y | x y | ... with no extra text.\n"
)


# def generate_grounding_prompt_with_index():
#     """
#     Sample a semantic facial landmark and return its prompt and dlib index.
    
#     Returns:
#         tuple: (prompt_string, dlib_index)
#     """
#     # Select a random index from the mapping.
#     dlib_index = random.choice(list(FACIAL_LANDMARKS_MAPPING.keys()))
    
#     # Look up the semantic label.
#     selected_landmark = FACIAL_LANDMARKS_MAPPING[dlib_index]
    
#     # Generic prompt template.
#     # Return the index for supervision and omit it from the prompt.
#     # prompt_template = (
#     #     f"Point to the **{selected_landmark}** of the human face, "
#     #     "and output the coordinates in JSON format."
#     # )
#     prompt_template = (
#         f"Point to the **{selected_landmark}** of the human face. "
#         "Use the viewer's perspective for 'left' and 'right'. "
#         "You must reply **only** with the exact JSON format below, no extra keys, no explanation:\n"
#         '```json\n[{"point_2d": [x, y]}]\n```'
#     )
#     # prompt_template = (
#     #     f"Point to the **{selected_landmark}** of the human face. "
#     #     "Use the viewer's perspective for 'left' and 'right'. "
#     #     f"You must reply **only** with the coordinate sequence in the format: "
#     #     f"{LOC_START_TOKEN} [LOC_X] [LOC_Y] {LOC_END_TOKEN} (X, Y are integers from 0 to {N_POS})."
#     # )
    
#     return prompt_template, dlib_index
SYSTEM_PROMPT_MULTI = (
    "You are a facial landmark detection system.\n\n"
    "Reply ONLY in the following format:\n"
    "<Label> <x> <y> | <Label> <x> <y> | ... (exactly 15 items)\n\n"
    "Rules:\n"
    "1) Output exactly 15 items separated by \" | \".\n"
    "2) Each item must contain exactly 3 tokens: Label, x, y.\n"
    "3) x and y must be integers in [0, 1000].\n"
    "4) Use ONLY the allowed labels exactly (case-sensitive).\n"
    "5) Do NOT output any other text, symbols, explanations, or markdown.\n\n"
    "Allowed labels (exact):\n"
    + " ".join(LABEL_ORDER)
)

USER_PROMPT_MULTI = (
    "Locate the following facial landmarks on the given face image. "
    "Use the viewer's perspective for left and right.\n\n"
    "Output the landmarks in EXACTLY this order:\n"
    + " | ".join(LABEL_ORDER)
)

def build_gt_response_15(landmarks_0_1000):
    """
    landmarks_0_1000: (68,2) list/np array, values already in [0,1000] ints
    return: string like 'ChinTip 123 456 | ... | LowerLip 789 012'
    """
    parts = []
    for dlib_idx, label in ANCHOR_LABELS:
        x = int(landmarks_0_1000[dlib_idx][0])
        y = int(landmarks_0_1000[dlib_idx][1])
        # clamp for safety
        x = max(0, min(1000, x))
        y = max(0, min(1000, y))
        parts.append(f"{label} {x} {y}")
    return " | ".join(parts)

def build_gt_response_68(landmarks_0_1000):
    """
    landmarks_0_1000: (68,2) list/np array, values already in [0,1000] ints
    return: string like 'x0 y0 | x1 y1 | ... | x67 y67'
    """
    parts = []
    for x, y in landmarks_0_1000:
        # clamp for safety
        x = int(max(0, min(1000, x)))
        y = int(max(0, min(1000, y)))
        parts.append(f"{x} {y}")
    return " | ".join(parts)

def generate_grounding_prompt_with_index():
    """Pick a semantic facial landmark and return its short prompt."""
    dlib_index = random.randint(0, 67)
    # selected_landmark = FACIAL_LANDMARKS_MAPPING[dlib_index]

    # Short prompt template.
    prompt_template = f"Point to the index {dlib_index} of the human face. Reply only with coordinates x y."
    
    return prompt_template, dlib_index

if USE_SWANLAB:
    swanlab.init(
        experiment_name="qwen-vl-face-landmark",
        description="Finetune Qwen3-VL for facial landmark detection",
        config={
            "batch_size": BATCH_SIZE,
            "num_epochs": NUM_EPOCHS,
            "image_size": IMAGE_SIZE,
            "learning_rate": LEARNING_RATE,
            "lora_rank": 16,
            "run_suffix": RUN_SUFFIX,
            "max_steps_override": MAX_STEPS_OVERRIDE,
        }
    )


MIRROR_68 = np.array([
    16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
    26, 25, 24, 23, 22, 21, 20, 19, 18, 17,
    27, 28, 29, 30,
    35, 34, 33, 32, 31,
    45, 44, 43, 42, 47, 46,
    39, 38, 37, 36, 41, 40,
    54, 53, 52, 51, 50, 49, 48,
    59, 58, 57, 56, 55,
    64, 63, 62, 61, 60,
    67, 66, 65,
], dtype=np.int64)


def flip_68_landmarks(image, landmarks, out_size=512):
    image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    landmarks = np.asarray(landmarks, dtype=np.float32).copy()
    landmarks[:, 0] = out_size - landmarks[:, 0]
    landmarks = landmarks[MIRROR_68]
    return image, landmarks


AUG_MODE = os.getenv("QWEN68_AUG_MODE", "strong")  # "strong", "medium", "gentle", or "none"
CROP_PAD = float(os.getenv("QWEN68_CROP_PAD", "0.25"))
CROP_PAD_CHOICES = [
    float(x.strip())
    for x in os.getenv("QWEN68_CROP_PAD_CHOICES", "").split(",")
    if x.strip()
]
CROP_PAD_WEIGHTS = [
    float(x.strip())
    for x in os.getenv("QWEN68_CROP_PAD_WEIGHTS", "").split(",")
    if x.strip()
]
HARD_FOCUS_ENABLE = os.getenv("QWEN68_HARD_FOCUS_ENABLE", "0") == "1"
HARD_FOCUS_SCORE_THRESHOLD = float(os.getenv("QWEN68_HARD_FOCUS_SCORE_THRESHOLD", "0.55"))
HARD_FOCUS_REPEAT_MAX = int(os.getenv("QWEN68_HARD_FOCUS_REPEAT_MAX", "3"))
HARD_FOCUS_PAD_CHOICES = [
    float(x.strip())
    for x in os.getenv("QWEN68_HARD_FOCUS_PAD_CHOICES", "0.20,0.25,0.30,0.35").split(",")
    if x.strip()
]
HARD_FOCUS_PAD_WEIGHTS = [
    float(x.strip())
    for x in os.getenv("QWEN68_HARD_FOCUS_PAD_WEIGHTS", "").split(",")
    if x.strip()
]
HARD_FOCUS_AUG_MODE = os.getenv("QWEN68_HARD_FOCUS_AUG_MODE", "ibug").strip()
HARD_FOCUS_PRECISION_PROMPT = os.getenv("QWEN68_HARD_FOCUS_PRECISION_PROMPT", "0") == "1"

def weighted_choice(values, weights=None):
    if not values:
        raise ValueError("weighted_choice requires at least one value")
    if weights and len(weights) == len(values) and sum(weights) > 0:
        return random.choices(values, weights=weights, k=1)[0]
    return random.choice(values)

def augment_patch_and_landmarks(image, landmarks, out_size=512, aug_mode=None):
    """Apply online train-time augmentation in patch coordinates."""
    landmarks = np.asarray(landmarks, dtype=np.float32)

    mode = AUG_MODE if aug_mode is None else str(aug_mode)

    if mode == "none":
        return image, landmarks

    if random.random() < 0.5:
        image, landmarks = flip_68_landmarks(image, landmarks, out_size=out_size)

    if mode == "gentle":
        # Gentler augmentation: lower intensity, no CoarseDropout, less frequent blur
        aug = A.Compose(
            [
                A.ShiftScaleRotate(
                    shift_limit=0.03,
                    scale_limit=0.05,
                    rotate_limit=10,
                    border_mode=0,
                    fill=0,
                    p=0.5,
                ),
                A.OneOf(
                    [
                        A.MotionBlur(blur_limit=3, p=1.0),
                        A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                    ],
                    p=0.15,
                ),
                A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.3),
                A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=10, val_shift_limit=10, p=0.2),
            ],
            keypoint_params=A.KeypointParams(format="xy", remove_invisible=False),
        )
    elif mode == "medium":
        aug = A.Compose(
            [
                A.ShiftScaleRotate(
                    shift_limit=0.035,
                    scale_limit=0.06,
                    rotate_limit=15,
                    border_mode=0,
                    fill=0,
                    p=0.5,
                ),
                A.OneOf(
                    [
                        A.MotionBlur(blur_limit=3, p=1.0),
                        A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                        A.ImageCompression(quality_range=(55, 95), p=1.0),
                    ],
                    p=0.2,
                ),
                A.OneOf(
                    [
                        A.RandomBrightnessContrast(brightness_limit=0.16, contrast_limit=0.16, p=1.0),
                        A.HueSaturationValue(hue_shift_limit=6, sat_shift_limit=14, val_shift_limit=12, p=1.0),
                    ],
                    p=0.3,
                ),
                A.CoarseDropout(
                    num_holes_range=(1, 3),
                    hole_height_range=(0.03, 0.10),
                    hole_width_range=(0.03, 0.10),
                    fill=0,
                    p=0.12,
                ),
            ],
            keypoint_params=A.KeypointParams(format="xy", remove_invisible=False),
        )
    elif mode == "ibug":
        # Geometry-first hard-case augmentation for challenging 300W train faces.
        # Keep color changes moderate; ibug failures are mostly pose/crop/local-boundary driven.
        aug = A.Compose(
            [
                A.ShiftScaleRotate(
                    shift_limit=0.055,
                    scale_limit=0.08,
                    rotate_limit=18,
                    border_mode=0,
                    fill=0,
                    p=0.65,
                ),
                A.OneOf(
                    [
                        A.MotionBlur(blur_limit=5, p=1.0),
                        A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                        A.ImageCompression(quality_range=(45, 92), p=1.0),
                    ],
                    p=0.25,
                ),
                A.RandomBrightnessContrast(brightness_limit=0.16, contrast_limit=0.18, p=0.28),
                A.CoarseDropout(
                    num_holes_range=(1, 4),
                    hole_height_range=(0.035, 0.13),
                    hole_width_range=(0.035, 0.13),
                    fill=0,
                    p=0.18,
                ),
            ],
            keypoint_params=A.KeypointParams(format="xy", remove_invisible=False),
        )
    else:
        # Strong augmentation (original)
        aug = A.Compose(
            [
                A.ShiftScaleRotate(
                    shift_limit=0.04,
                    scale_limit=0.08,
                    rotate_limit=20,
                    border_mode=0,
                    fill=0,
                    p=0.5,
                ),
                A.OneOf(
                    [
                        A.MotionBlur(blur_limit=5, p=1.0),
                        A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                        A.ImageCompression(quality_range=(45, 90), p=1.0),
                    ],
                    p=0.25,
                ),
                A.OneOf(
                    [
                        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=1.0),
                        A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=20, val_shift_limit=15, p=1.0),
                        A.ToGray(p=1.0),
                    ],
                    p=0.35,
                ),
                A.CoarseDropout(
                    num_holes_range=(1, 6),
                    hole_height_range=(0.04, 0.16),
                    hole_width_range=(0.04, 0.16),
                    fill=0,
                    p=0.25,
                ),
            ],
            keypoint_params=A.KeypointParams(format="xy", remove_invisible=False),
        )

    transformed = aug(image=np.asarray(image), keypoints=[tuple(pt) for pt in landmarks])
    aug_image = Image.fromarray(transformed["image"])
    aug_landmarks = np.asarray(transformed["keypoints"], dtype=np.float32)
    aug_landmarks[:, 0] = np.clip(aug_landmarks[:, 0], 0, out_size)
    aug_landmarks[:, 1] = np.clip(aug_landmarks[:, 1], 0, out_size)
    return aug_image, aug_landmarks

def hard_focus_score(landmarks, image_width, image_height):
    """Train-only geometric proxy for ibug-like difficulty; does not use base predictions."""
    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.shape != (68, 2):
        return 0.0, {}
    eye_dist = float(np.linalg.norm(pts[36] - pts[45]))
    if not np.isfinite(eye_dist) or eye_dist <= 1e-6:
        return 0.0, {}

    x1, y1, x2, y2 = get_bounding_box(pts)
    bw = max(1.0, float(x2 - x1))
    bh = max(1.0, float(y2 - y1))
    img_w = max(1.0, float(image_width))
    img_h = max(1.0, float(image_height))
    margin = min(float(x1), float(y1), img_w - float(x2), img_h - float(y2))
    boundary_risk = max(0.0, min(1.0, (0.06 * min(img_w, img_h) - margin) / max(1.0, 0.06 * min(img_w, img_h))))

    left_eye = pts[36:42].mean(axis=0)
    right_eye = pts[42:48].mean(axis=0)
    eye_center = (left_eye + right_eye) * 0.5
    nose_tip = pts[33]
    yaw_proxy = min(1.0, abs(float(nose_tip[0] - eye_center[0])) / (0.42 * eye_dist))

    mouth_open = min(1.0, float(np.linalg.norm(pts[62] - pts[66])) / (0.32 * eye_dist))
    jaw_left = float(np.linalg.norm(pts[0] - pts[8]))
    jaw_right = float(np.linalg.norm(pts[16] - pts[8]))
    jaw_asym = min(1.0, abs(jaw_left - jaw_right) / max(1.0, 0.60 * eye_dist))

    face_aspect = bh / bw
    aspect_risk = min(1.0, max(0.0, abs(face_aspect - 1.25) / 0.55))

    score = (
        0.30 * yaw_proxy
        + 0.22 * boundary_risk
        + 0.20 * mouth_open
        + 0.18 * jaw_asym
        + 0.10 * aspect_risk
    )
    details = {
        "yaw": float(yaw_proxy),
        "boundary": float(boundary_risk),
        "mouth": float(mouth_open),
        "jaw_asym": float(jaw_asym),
        "aspect": float(aspect_risk),
    }
    return float(max(0.0, min(1.0, score))), details

def resolve_image_path(value):
    raw = pathlib.Path(str(value))
    candidates = []
    if raw.is_absolute():
        candidates.append(raw)
    candidates.extend([PROJECT_ROOT / raw, IMAGE_ROOT / raw])
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0] if candidates else raw


def landmark_coord_base(item, annotation_data):
    value = (
        item.get("landmark_coord_base")
        or item.get("coordinate_base")
        or annotation_data.get("landmark_coord_base")
        or annotation_data.get("coordinate_base")
        or annotation_data.get("coord_base")
        or "one_based"
    )
    return str(value).strip().lower()


def prepare_dataset(metadata_path):
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    dataset = []
    cnt = 0

    for item in metadata:
        cnt += 1
        image_path = resolve_image_path(item["image_path"])
        if not os.path.exists(image_path):
            continue

        # load annotation
        annotation_data = None
        lm_path = item.get("landmark_path", None)
        if lm_path is not None:
            lm_path = pathlib.Path(lm_path)
            lm_path = lm_path if lm_path.is_absolute() else DATASET_ROOT / lm_path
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

        landmarks = np.asarray(annotation_data["landmarks"], dtype=np.float32)
        if landmarks.shape != (68, 2):
            continue

        # 300W JSON uses 1-based coordinates; mixed target-domain metadata may be zero-based.
        if landmark_coord_base(item, annotation_data) not in {"zero", "zero_based", "0", "0_based"}:
            landmarks -= 1.0

        # load image
        try:
            img = Image.open(image_path).convert("RGB")
        except Exception:
            continue

        subset = pathlib.Path(item["image_path"]).parts[0].lower()
        hard_score, hard_details = hard_focus_score(landmarks, img.width, img.height)
        hard_extra = 0
        if HARD_FOCUS_ENABLE and hard_score >= HARD_FOCUS_SCORE_THRESHOLD:
            hard_extra = max(1, min(HARD_FOCUS_REPEAT_MAX, int(round(1 + 3 * hard_score))))
        repeat_count = 1
        if subset == "afw":
            repeat_count = max(1, OVERSAMPLE_AFW)
        elif subset == "lfpw":
            repeat_count = max(1, OVERSAMPLE_LFPW)
        elif subset == "helen":
            repeat_count = max(1, OVERSAMPLE_HELEN)
        repeat_count += hard_extra

        for repeat_idx in range(repeat_count):
            # Re-run augmentation for each replica; otherwise oversampling would only copy one image.
            landmarks_patch = landmarks.copy()
            bbox = get_bounding_box(landmarks_patch)
            is_hard_replica = HARD_FOCUS_ENABLE and hard_score >= HARD_FOCUS_SCORE_THRESHOLD and repeat_idx >= repeat_count - hard_extra
            crop_pad = weighted_choice(CROP_PAD_CHOICES, CROP_PAD_WEIGHTS) if CROP_PAD_CHOICES else CROP_PAD
            if is_hard_replica and HARD_FOCUS_PAD_CHOICES:
                crop_pad = weighted_choice(HARD_FOCUS_PAD_CHOICES, HARD_FOCUS_PAD_WEIGHTS)
            patch, nx1, ny1, scale = square_crop(img, bbox, pad=crop_pad, out_size=out_size)
            landmarks_patch = np.asarray(global2patch(landmarks_patch, nx1, ny1, scale, out_size), dtype=np.float32)
            if item.get("force_mirror"):
                patch, landmarks_patch = flip_68_landmarks(patch, landmarks_patch, out_size=out_size)
            if AUGMENT_TRAIN:
                aug_mode = HARD_FOCUS_AUG_MODE if is_hard_replica else None
                patch, landmarks_patch = augment_patch_and_landmarks(patch, landmarks_patch, out_size=out_size, aug_mode=aug_mode)

            # normalize to [0,1000]
            landmarks_patch[:, 0] = landmarks_patch[:, 0] / out_size * 1000.0
            landmarks_patch[:, 1] = landmarks_patch[:, 1] / out_size * 1000.0

            # build response (68 points, one line)
            response_text = build_gt_response_68(landmarks_patch)

            # build sample
            sample = {
                "image": image_path,
                "source_subset": subset,
                "repeat_idx": repeat_idx,
                "hard_focus_score": hard_score,
                "hard_focus_details": hard_details,
                "hard_focus_replica": bool(is_hard_replica),
                "crop_pad": crop_pad,
                "width": out_size,
                "height": out_size,
                "conversations": [
                    {"role": "system", "content": SYSTEM_PROMPT_68},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": USER_PROMPT_68_PRECISION if (is_hard_replica and HARD_FOCUS_PRECISION_PROMPT) else USER_PROMPT_68},
                            {"type": "image", "image": patch},
                        ],
                    },
                    {"role": "assistant", "content": response_text},
                ],
            }
            dataset.append(sample)

        # if cnt > 1200:  # Earlier cutoff.
        #     break

    random.shuffle(dataset)
    if len(dataset) == 0:
        raise ValueError("The dataset is empty. Check the metadata.json and annotation paths.")
    return dataset

# ------------------ Dataset ------------------
class FaceDataset(Dataset):
    def __init__(self, meta_path, processor, max_length=MAX_LENGTH):
        self.dataset = prepare_dataset(meta_path)
        assert len(self.dataset) > 0, "The dataset is empty. Check the metadata.json or .npy file paths."
        self.processor = processor
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # # Data augmentation pipeline
        # self.aug = A.Compose([
        #     A.HorizontalFlip(p=0.5),
        #     A.Rotate(limit=15, p=0.3),
        #     A.RandomResizedCrop(
        #         size=[IMAGE_SIZE, IMAGE_SIZE],
        #         scale=(0.7, 1.0),
        #         ratio=(0.8, 1.2),
        #     ),
        #     A.ColorJitter(0.2, 0.2, 0.2, 0.1, p=0.5),
        #     A.CoarseDropout(max_holes=8, max_height=32, max_width=32, p=0.3),
        #     ToTensorV2()
        # ], bbox_params=A.BboxParams(format='pascal_voc'), 
        #    keypoint_params=A.KeypointParams(format='xy', remove_invisible=False))

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        
        # Load the original image.
        h, w = item['height'], item['width']
        
        full_conversation = item["conversations"]
        input_messages = full_conversation[:-1]  # system + user
        assistant_content = full_conversation[-1]["content"]  # Assistant response.

         # Prepare the conversation.
        text = self.processor.apply_chat_template(
            input_messages,
            tokenize=False,
            add_generation_prompt=True
        )

        image_inputs, __ = process_vision_info(input_messages) #, image_patch_size=16, return_video_kwargs=False, return_video_metadata=False)

        # Process the image and text.
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            return_tensors="pt",
            padding=False,  # Set the sequence length limit.
        )

        response = self.tokenizer(
            assistant_content,
            add_special_tokens=False
        )

        mm_token_type_ids = getattr(inputs, "mm_token_type_ids", None)
        if mm_token_type_ids is None:
            mm_token_type_ids = torch.zeros_like(inputs.input_ids)

        return {
            "input_ids": inputs.input_ids.squeeze(),
            "attention_mask": inputs.attention_mask.squeeze(),
            "pixel_values": inputs.pixel_values.squeeze(),
            "image_grid_thw": inputs.image_grid_thw.squeeze(),
            "mm_token_type_ids": mm_token_type_ids.squeeze(),
            "response_input_ids": response["input_ids"],
            "response_attention_mask": response["attention_mask"]
        }

def process_func_batch(examples):
    batch = {k: [] for k in ["input_ids", "attention_mask", "labels", "pixel_values", "image_grid_thw", "mm_token_type_ids"]}
    
    for item in examples:
        # Obtain the input sequence, including the system prompt.
        input_ids = item["input_ids"].tolist()
        attn_mask = item["attention_mask"].tolist()
        mm_token_type_ids = item["mm_token_type_ids"].tolist()
        pixel_vals = item["pixel_values"]
        grid_thw = item["image_grid_thw"]
        
        # Get the assistant response.
        resp_ids = item["response_input_ids"]
        resp_mask = item["response_attention_mask"]
        
        # Reserve one position for EOS.
        remaining = MAX_LENGTH - len(input_ids) - 1
        
        # Truncate the response to fit.
        if remaining < 0:
            # Give the system prompt priority.
            keep_ratio = 0.3  # Retain at least 30% of the system prompt.
            min_system_len = int(len(input_ids) * keep_ratio)
            
            trunc_len = MAX_LENGTH - 1 - min_system_len
            input_ids = input_ids[:min_system_len] + input_ids[-trunc_len:]
            attn_mask = attn_mask[:min_system_len] + attn_mask[-trunc_len:]
            mm_token_type_ids = mm_token_type_ids[:min_system_len] + mm_token_type_ids[-trunc_len:]
            remaining = 0
        
        resp_ids = resp_ids[:remaining]
        resp_mask = resp_mask[:remaining]
        
        # Assemble the final sequence.
        final_input_ids = input_ids + resp_ids + [tokenizer.eos_token_id]
        final_attn_mask = attn_mask + resp_mask + [1]
        final_mm_token_type_ids = mm_token_type_ids + [0] * (len(resp_ids) + 1)
        
        # Mask the input and system prompt in the labels. Supervise the response.
        final_labels = [-100] * len(input_ids) + resp_ids + [tokenizer.eos_token_id]

        # target_tokens = resp_ids + [tokenizer.eos_token_id]
        # print(f"Masked input tokens: {len(input_ids)}")
        # print(f"Supervised output tokens: {len(target_tokens)}")
        # print(f"Number of -100 labels: {final_labels.count(-100)}")
        # first_non_mask_index = next((i for i, x in enumerate(final_labels) if x != -100), -1)
        # if first_non_mask_index != -1:
        #     first_target_id = final_labels[first_non_mask_index]
        #     first_target_token = tokenizer.convert_ids_to_tokens(first_target_id)
        #     print(f"First supervised token: {first_target_token} (index {first_non_mask_index})")
        
        # Pad the sequences.
        pad_len = MAX_LENGTH - len(final_input_ids)
        if pad_len > 0:
            final_input_ids += [tokenizer.pad_token_id] * pad_len
            final_attn_mask += [0] * pad_len
            final_labels += [-100] * pad_len
            final_mm_token_type_ids += [0] * pad_len
        elif pad_len < 0:
            # Truncate to the maximum length.
            # final_input_ids = final_input_ids[:MAX_LENGTH]
            # final_attn_mask = final_attn_mask[:MAX_LENGTH]
            # final_labels = final_labels[:MAX_LENGTH]
            print("Skipping sample that exceeds the maximum length")
            continue  # Skip samples that exceed the maximum length.
        
        # Add the example to the batch.
        batch["input_ids"].append(final_input_ids)
        batch["attention_mask"].append(final_attn_mask)
        batch["labels"].append(final_labels)
        batch["mm_token_type_ids"].append(final_mm_token_type_ids)
        batch["pixel_values"].append(pixel_vals)
        batch["image_grid_thw"].append(grid_thw)
    
    return {
        "input_ids": torch.tensor(batch["input_ids"], dtype=torch.long),
        "attention_mask": torch.tensor(batch["attention_mask"], dtype=torch.long),
        "labels": torch.tensor(batch["labels"], dtype=torch.long),
        "mm_token_type_ids": torch.tensor(batch["mm_token_type_ids"], dtype=torch.long),
        "pixel_values": torch.stack(batch["pixel_values"]),
        "image_grid_thw": torch.stack(batch["image_grid_thw"])
    }

# ------------------ Model and training ------------------
def train_model():
    # Initialize the model and processor.
    assert torch.cuda.is_available(), "A CUDA device is required."
    print(f"Device: {torch.cuda.get_device_name(0)}, GPU memory: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")

    # new_loc_tokens = [f"[LOC_{i}]" for i in range(N_POS + 1)] # N_POS=1000, range [0, 1000]
    # new_loc_tokens.extend([LOC_START_TOKEN, LOC_END_TOKEN])
    # num_added_toks = tokenizer.add_tokens(new_loc_tokens)
    # print(f"Added {num_added_toks} new LOC tokens to the tokenizer.")
    
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map=device,
        low_cpu_mem_usage=True,
        # attn_implementation="flash_attention_2",  # Use FlashAttention for speed and lower memory.
        # use_cache=False, # qwen3 no!
        local_files_only=True,
    )
    model.enable_input_require_grads() 

    # current_vocab_size = len(tokenizer)
    # model.resize_token_embeddings(current_vocab_size)
    # print(f"Model embedding size resized to {current_vocab_size} to include new LOC tokens.")
    # old_embeddings = model.get_input_embeddings()
    # old_vocab_size = old_embeddings.num_embeddings - num_added_toks
    # new_embeddings = model.get_input_embeddings()

    # if num_added_toks > 0:
    #     with torch.no_grad():
    #         # Initialize the new token embeddings with the mean of existing embeddings.
    #         avg_embedding = old_embeddings.weight[:old_vocab_size].mean(dim=0)
    #         new_embeddings.weight[old_vocab_size:] = avg_embedding.clone()
            
    #     print("Initialized the new token embeddings with the existing mean for stable training.")

    UNFREEZE_VISUAL = int(os.getenv("QWEN68_UNFREEZE_VISUAL_LAYERS", "0"))

    # Always freeze visual encoder (merger handles separately)
    for name, param in model.named_parameters():
        if name.startswith("visual") and not name.startswith("visual.merger"):
            param.requires_grad = False

    model.enable_input_require_grads() 
    
    # --- Step 2. Set the LoRA targets ---

    # Apply LoRA to the core LLM transformer layers.
    llm_target_modules = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj"
    ]

    # Optional: add last N visual blocks to LoRA targets
    if UNFREEZE_VISUAL > 0:
        total_blocks = 32
        for i in range(total_blocks - UNFREEZE_VISUAL, total_blocks):
            llm_target_modules += [
                f"visual.blocks.{i}.attn.qkv",
                f"visual.blocks.{i}.attn.proj",
                f"visual.blocks.{i}.mlp.linear_fc1",
                f"visual.blocks.{i}.mlp.linear_fc2",
            ]

    # Fine-tune all parameters in the vision-language connector.
    # The connector maps visual features into the language model.
    projection_modules_to_save = [
        "visual.merger.ln_q",      # Layer normalization in the Qwen-VL vision merger.
        "visual.merger.mlp.0",     # First linear layer in the projection MLP.
        "visual.merger.mlp.2",     # Second linear layer in the projection MLP.
    ]

    # Set QWEN68_LORA_R=32 to match the rank and alpha of checkpoint-39000.
    LORA_R = int(os.getenv("QWEN68_LORA_R", "16"))

    if INIT_ADAPTER:
        print(f"Initializing refinement from an existing adapter: {INIT_ADAPTER}")
        model = PeftModel.from_pretrained(model, INIT_ADAPTER, is_trainable=True)
    else:
        # Configure LoRA for parameter-efficient fine-tuning.
        lora_config = LoraConfig(
            r=LORA_R,
            lora_alpha=2 * LORA_R,
            # The target modules are the core LLM layers.
            target_modules=llm_target_modules,
            lora_dropout=0.05,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,  # Use training mode.
            # modules_to_save lists projection layers to fine-tune in full.
            modules_to_save=projection_modules_to_save 
        )

        model = get_peft_model(model, lora_config)

    train_only_names = [
        x.strip()
        for x in os.getenv("QWEN68_TRAIN_ONLY_NAME_CONTAINS", "").split(",")
        if x.strip()
    ]
    if train_only_names:
        print(f"Training only parameters whose names contain one of these strings: {train_only_names}")
        for name, param in model.named_parameters():
            param.requires_grad = any(token in name for token in train_only_names)

    # Check the final parameter configuration.
    model.config.use_cache = False
    model.print_trainable_parameters()

    model.config.use_cache = False
    model.print_trainable_parameters()

    # regex_modules = []
    # for i in range(0, 32):          # Last four layers.
    #     regex_modules += [
    #         f"visual.blocks.{i}.attn.qkv",
    #         f"visual.blocks.{i}.attn.proj",
    #         f"visual.blocks.{i}.mlp.gate_proj",
    #         f"visual.blocks.{i}.mlp.up_proj",
    #         f"visual.blocks.{i}.mlp.down_proj",
    #     ]
    # # Optionally include visual.merger.
    # regex_modules += [
    #     # "visual.merger.ln_q",
    #     "visual.merger.mlp.0",
    #     "visual.merger.mlp.2",
    # ]


    # # Configure LoRA for parameter-efficient fine-tuning.
    # lora_config = LoraConfig(
    #     r=16,
    #     lora_alpha=32,
    #     # target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    #     target_modules=regex_modules,
    #     lora_dropout=0.05,
    #     bias="none",
    #     task_type=TaskType.CAUSAL_LM,
    #     inference_mode=False  # Use training mode.
    # )

    # model = get_peft_model(model, lora_config)
    # model.config.use_cache = False
    # model.print_trainable_parameters()

    print("Checking trainable parameters:")
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"Trainable parameter: {name}")
    
    # Build the training dataset.
    train_meta = pathlib.Path(os.getenv("QWEN68_TRAIN_META", str(DATASET_ROOT / "train.json")).strip())
    train_dataset = FaceDataset(train_meta, processor, MAX_LENGTH)
    
    # Training arguments.
    training_args = TrainingArguments(
        output_dir=f"{OUTPUT_ROOT}/output",
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        learning_rate=LEARNING_RATE,
        num_train_epochs=NUM_EPOCHS,
        dataloader_num_workers=0, 
        ddp_find_unused_parameters=False,
        gradient_checkpointing=True,
        logging_dir=f"{OUTPUT_ROOT}/logs",
        logging_steps=10,
        save_steps=SAVE_STEPS,
        save_total_limit=SAVE_TOTAL_LIMIT,
        warmup_ratio=0.03,
        bf16=True,
        remove_unused_columns=False,
        optim="adamw_torch",
        max_steps=MAX_STEPS_OVERRIDE if MAX_STEPS_OVERRIDE > 0 else -1,
        report_to=[],
    )
    
    callbacks = []
    if USE_SWANLAB:
        callbacks.append(SwanLabCallback(
            project="qwen-vl-face-landmark",
            experiment_name=f"aug_{RUN_SUFFIX}",
            settings=swanlab.Settings(
                logdir=f"{OUTPUT_ROOT}/swanlog",
            )
        ))

    # Create the Trainer.
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=process_func_batch,
        callbacks=callbacks
    )
    # trainer = Trainer(
    #     model=model,
    #     args=training_args,
    #     train_dataset=train_dataset,
    #     data_collator=process_func_batch,
    #     callbacks=[]
    # )

    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    
    # Save the model.
    model.save_pretrained(f"{OUTPUT_ROOT}/face_landmark_model")
    processor.save_pretrained(f"{OUTPUT_ROOT}/face_landmark_model")
    # swanlab.finish() 

if __name__ == "__main__":
    train_model()
