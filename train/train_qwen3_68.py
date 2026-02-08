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
from peft import LoraConfig, get_peft_model, TaskType
import swanlab
from swanlab.integration.transformers import SwanLabCallback
from process_point import convert_to_qwen25vl_format, square_crop, global2patch, get_bounding_box

# ------------------ 配置参数 ------------------
DATASET_ROOT = "./dataset/ibug"
# model_name = "Qwen/Qwen2.5-VL-3B-Instruct"  # 使用Qwen2.5-VL-3B模型
model_name = "Qwen/Qwen3-VL-4B-Instruct"  # 使用Qwen3-VL-4B模型
BATCH_SIZE = 1  # 根据显存调整
NUM_EPOCHS = 20
LEARNING_RATE = 1e-5
MAX_LENGTH = 1024
WINDOW_SIZE = 14
IMAGE_SIZE = 448  # 必须与Qwen-VL输入尺寸一致
SAMPLES_PER_IMAGE = 8
out_size = 512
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
N_POS = 1000  # 坐标范围 [0, 1000]
LOC_START_TOKEN = "[LOC_START]"
LOC_END_TOKEN = "[LOC_END]"

system_prompt = ""
user_prompt = (
    "point to left mouth corner of the human face, output the coordinates in JSON format."
)

# Dlib 68 特征点中语义最明确的关键点映射

# 15 anchors: dlib index -> short label (固定拼写！)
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
# 23 anchors: dlib index -> short label (固定拼写！)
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


# def generate_grounding_prompt_with_index():
#     """
#     随机选择一个语义明确的面部特征点，并生成对应的 Prompt 及其 Dlib 索引。
    
#     Returns:
#         tuple: (prompt_string, dlib_index)
#     """
#     # 从字典的键（索引）中随机选择一个
#     dlib_index = random.choice(list(FACIAL_LANDMARKS_MAPPING.keys()))
    
#     # 获取对应的语义名称
#     selected_landmark = FACIAL_LANDMARKS_MAPPING[dlib_index]
    
#     # 通用 Prompt 模板
#     # 注意：Prompt 本身不包含 index，但函数返回它用于监督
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
    """
    随机选择一个语义明确的面部特征点，并生成对应的简单 Prompt。
    """
    dlib_index = random.randint(0, 67)
    # selected_landmark = FACIAL_LANDMARKS_MAPPING[dlib_index]

    # 简化 prompt
    prompt_template = f"Point to the index {dlib_index} of the human face. Reply only with coordinates x y."
    
    return prompt_template, dlib_index

swanlab.init(
    experiment_name="qwen-vl-face-landmark",
    description="Finetune Qwen3-VL for facial landmark detection",
    config={
        "batch_size": BATCH_SIZE,
        "num_epochs": NUM_EPOCHS,
        "image_size": IMAGE_SIZE,
        "learning_rate": LEARNING_RATE,
        "lora_rank": 16,
    }
)

def prepare_dataset(metadata_path):
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Metadata文件不存在：{metadata_path}")

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    dataset = []
    cnt = 0

    for item in metadata:
        cnt += 1
        image_path = os.path.join(DATASET_ROOT, item["image_path"])
        if not os.path.exists(image_path):
            continue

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
                continue

        if "landmarks" not in annotation_data:
            continue

        landmarks = annotation_data["landmarks"]  # (68,2) global coords

        # load image
        try:
            img = Image.open(image_path).convert("RGB")
        except Exception:
            continue

        # crop patch
        bbox = get_bounding_box(landmarks)
        patch, nx1, ny1, scale = square_crop(img, bbox, pad=0.25, out_size=out_size)
        landmarks = global2patch(landmarks, nx1, ny1, scale, out_size)

        # normalize to [0,1000]
        landmarks = np.asarray(landmarks, dtype=np.float32)
        if landmarks.shape != (68, 2):
            continue
        landmarks[:, 0] = landmarks[:, 0] / out_size * 1000.0
        landmarks[:, 1] = landmarks[:, 1] / out_size * 1000.0

        # build response (68 points, one line)
        response_text = build_gt_response_68(landmarks)

        # build sample
        sample = {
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
        }
        dataset.append(sample)

        # if cnt > 1200:  # 你原来的截断逻辑
        #     break

    random.shuffle(dataset)
    if len(dataset) == 0:
        raise ValueError("数据集为空，请检查metadata.json和标注文件路径")
    return dataset

# ------------------ 数据集类 ------------------
class FaceDataset(Dataset):
    def __init__(self, meta_path, processor, max_length=MAX_LENGTH):
        self.dataset = prepare_dataset(meta_path)
        assert len(self.dataset) > 0, "数据集不能为空，检查metadata.json或npy文件路径"
        self.processor = processor
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # # 数据增强管道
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
        
        # 加载原始图像
        h, w = item['height'], item['width']
        
        full_conversation = item["conversations"]
        input_messages = full_conversation[:-1]  # system + user
        assistant_content = full_conversation[-1]["content"]  # 助手回答

         # 处理对话
        text = self.processor.apply_chat_template(
            input_messages,
            tokenize=False,
            add_generation_prompt=True
        )

        image_inputs, __ = process_vision_info(input_messages) #, image_patch_size=16, return_video_kwargs=False, return_video_metadata=False)

        # 处理图像和文本
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            return_tensors="pt",
            padding=False,  # 设置最大长度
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
        # 获取输入序列（包含system提示）
        input_ids = item["input_ids"].tolist()
        attn_mask = item["attention_mask"].tolist()
        pixel_vals = item["pixel_values"]
        grid_thw = item["image_grid_thw"]
        
        # 获取助手回答
        resp_ids = item["response_input_ids"]
        resp_mask = item["response_attention_mask"]
        
        # 计算可用空间（保留EOS位置）
        remaining = MAX_LENGTH - len(input_ids) - 1
        
        # 截断回答以适应空间
        if remaining < 0:
            # 优先保留system提示
            keep_ratio = 0.3  # 至少保留30%的system内容
            min_system_len = int(len(input_ids) * keep_ratio)
            
            trunc_len = MAX_LENGTH - 1 - min_system_len
            input_ids = input_ids[:min_system_len] + input_ids[-trunc_len:]
            attn_mask = attn_mask[:min_system_len] + attn_mask[-trunc_len:]
            remaining = 0
        
        resp_ids = resp_ids[:remaining]
        resp_mask = resp_mask[:remaining]
        
        # 构建最终序列
        final_input_ids = input_ids + resp_ids + [tokenizer.eos_token_id]
        final_attn_mask = attn_mask + resp_mask + [1]
        
        # 标签：忽略输入部分（包括system），只计算回答部分
        final_labels = [-100] * len(input_ids) + resp_ids + [tokenizer.eos_token_id]

        # target_tokens = resp_ids + [tokenizer.eos_token_id]
        # print(f"输入Token总数 (要掩盖): {len(input_ids)}")
        # print(f"输出Token总数 (要学习): {len(target_tokens)}")
        # print(f"Label中-100的个数: {final_labels.count(-100)}")
        # first_non_mask_index = next((i for i, x in enumerate(final_labels) if x != -100), -1)
        # if first_non_mask_index != -1:
        #     first_target_id = final_labels[first_non_mask_index]
        #     first_target_token = tokenizer.convert_ids_to_tokens(first_target_id)
        #     print(f"第一个目标学习Token: {first_target_token} (位于索引: {first_non_mask_index})")
        
        # 填充
        pad_len = MAX_LENGTH - len(final_input_ids)
        if pad_len > 0:
            final_input_ids += [tokenizer.pad_token_id] * pad_len
            final_attn_mask += [0] * pad_len
            final_labels += [-100] * pad_len
        elif pad_len < 0:
            # 截断到最大长度
            # final_input_ids = final_input_ids[:MAX_LENGTH]
            # final_attn_mask = final_attn_mask[:MAX_LENGTH]
            # final_labels = final_labels[:MAX_LENGTH]
            print(f"样本 {item['idx']} 超过最大长度，跳过处理")
            continue  # 如果超过最大长度则跳过该样本
        
        # 添加到批次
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

# ------------------ 模型和训练函数 ------------------
def train_model():
    # 初始化模型和处理器
    assert torch.cuda.is_available(), "必须使用CUDA设备！"
    print(f"当前设备：{torch.cuda.get_device_name(0)}，显存：{torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")

    # new_loc_tokens = [f"[LOC_{i}]" for i in range(N_POS + 1)] # N_POS=1000, 范围[0, 1000]
    # new_loc_tokens.extend([LOC_START_TOKEN, LOC_END_TOKEN])
    # num_added_toks = tokenizer.add_tokens(new_loc_tokens)
    # print(f"Added {num_added_toks} new LOC tokens to the tokenizer.")
    
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map=device,
        low_cpu_mem_usage=True,
        # attn_implementation="flash_attention_2",  # 使用FlashAttention加速并减少显存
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
    #         # 用现有Token的平均值初始化新Token的嵌入权重
    #         avg_embedding = old_embeddings.weight[:old_vocab_size].mean(dim=0)
    #         new_embeddings.weight[old_vocab_size:] = avg_embedding.clone()
            
    #     print("新Token嵌入权重已用现有嵌入平均值初始化，以稳定训练。")

    # --- 步骤 1: 显式冻结视觉编码器（遵循 SegAgent 策略） ---
    # 遍历所有参数，将视觉编码器（除 merger 外的 visual.*）全部设置为 requires_grad=False
    for name, param in model.named_parameters():
        # 冻结所有视觉块和 Patch Embedding
        if name.startswith("visual") and not name.startswith("visual.merger"):
             param.requires_grad = False

    # 启用 LoRA 所需的输入梯度
    model.enable_input_require_grads() 
    
    # --- 步骤 2: 配置 LoRA 目标为 LLM 和投影层 ---
    
    # LLM 核心 Transformer 层需要应用 LoRA
    llm_target_modules = [
        "q_proj", 
        "k_proj", 
        "v_proj", 
        "o_proj", 
        "gate_proj", 
        "up_proj", 
        "down_proj"
    ]

    # 投影层（Vision-Language Connector）需要进行全参数微调
    # 根据您提供的参数列表，这是视觉特征与 LLM 连接的关键部分。
    projection_modules_to_save = [
        "visual.merger.ln_q",      # Qwen-VL中 Vision Merger 的 LayerNorm
        "visual.merger.mlp.0",     # 投影层 MLP 的第一个线性层
        "visual.merger.mlp.2",     # 投影层 MLP 的第二个线性层
    ]

    # 配置LoRA (参数高效微调)
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        # target_modules 仅包含 LLM 核心层的 LoRA 目标
        target_modules=llm_target_modules,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,  # 训练时设置为False
        # 使用 modules_to_save 来指定投影层进行全参数微调 (非 LoRA)
        modules_to_save=projection_modules_to_save 
    )

    model = get_peft_model(model, lora_config)

    # 最终的参数配置确认
    model.config.use_cache = False
    model.print_trainable_parameters()

    model.config.use_cache = False
    model.print_trainable_parameters()

    # regex_modules = []
    # for i in range(0, 32):          # 后 4 层
    #     regex_modules += [
    #         f"visual.blocks.{i}.attn.qkv",
    #         f"visual.blocks.{i}.attn.proj",
    #         f"visual.blocks.{i}.mlp.gate_proj",
    #         f"visual.blocks.{i}.mlp.up_proj",
    #         f"visual.blocks.{i}.mlp.down_proj",
    #     ]
    # # 可选：把 visual.merger 也拉进来
    # regex_modules += [
    #     # "visual.merger.ln_q",
    #     "visual.merger.mlp.0",
    #     "visual.merger.mlp.2",
    # ]


    # # 配置LoRA (参数高效微调)
    # lora_config = LoraConfig(
    #     r=16,
    #     lora_alpha=32,
    #     # target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    #     target_modules=regex_modules,
    #     lora_dropout=0.05,
    #     bias="none",
    #     task_type=TaskType.CAUSAL_LM,
    #     inference_mode=False  # 训练时设置为False
    # )

    # model = get_peft_model(model, lora_config)
    # model.config.use_cache = False
    # model.print_trainable_parameters()

    print("检查可训练参数:")
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"可训练参数: {name}")
    
    # 准备数据集
    train_dataset = FaceDataset(os.path.join(DATASET_ROOT, "train.json"), processor, MAX_LENGTH)
    
    # 训练参数
    training_args = TrainingArguments(
        output_dir="./model/model_output_qwen3/output",
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=4,
        learning_rate=LEARNING_RATE,
        num_train_epochs=NUM_EPOCHS,
        dataloader_num_workers=0, 
        ddp_find_unused_parameters=False,
        gradient_checkpointing=True,
        logging_dir='./model/model_output_qwen3/logs',
        logging_steps=10,
        save_steps=500,
        save_total_limit=2,
        warmup_ratio=0.03,
        bf16=True,
        remove_unused_columns=False,
        optim="adamw_torch"
    )
    
    # 创建Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=process_func_batch,
        callbacks=[SwanLabCallback(  # 新增回调
            project="qwen-vl-face-landmark",
            experiment_name="v1.0",
            settings=swanlab.Settings(
                logdir="./model/model_output_qwen3/swanlog",
            )
        )]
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
    
    # 保存模型
    model.save_pretrained("./model/model_output_qwen3/face_landmark_model")
    processor.save_pretrained("./model/model_output_qwen3/face_landmark_model")
    # swanlab.finish() 

if __name__ == "__main__":
    train_model()