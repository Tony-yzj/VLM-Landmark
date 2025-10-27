import os
import json
import torch
import numpy as np
import random
import PIL.Image as Image
import pathlib
import re, math
from transformers import AutoTokenizer, AutoProcessor, Qwen3VLForConditionalGeneration, Qwen2_5_VLForConditionalGeneration, set_seed
from torch.utils.data import Dataset, DataLoader
from trl import PPOTrainer, PPOConfig, GRPOConfig, GRPOTrainer
from peft import LoraConfig, get_peft_model, PeftModel, TaskType
from typing import Dict, Any, List, Tuple, Optional
import swanlab
from swanlab.integration.transformers import SwanLabCallback

# 导入您 SFT 脚本中的自定义工具函数
from qwen_vl_utils import process_vision_info
from process_point import convert_to_qwen25vl_format, square_crop, global2patch, get_bounding_box

# ------------------ 配置参数 ------------------
SFT_MODEL_PATH = "./model/model_output_randompts/face_landmark_model" # SFT 模型路径
GRPO_OUTPUT_DIR = "./model/model_output/output"
DATASET_ROOT = "./dataset/ibug"
# model_name = "Qwen/Qwen3-VL-4B-Instruct" 
model_name = "Qwen/Qwen2.5-VL-3B-Instruct"
BATCH_SIZE = 4  # 根据显存调整
NUM_EPOCHS = 10
LEARNING_RATE = 1e-5
MAX_LENGTH = 1024
WINDOW_SIZE = 14
IMAGE_SIZE = 448  # 必须与Qwen-VL输入尺寸一致
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
set_seed(42)

# processor = AutoProcessor.from_pretrained(model_name, padding_side="left")
processor = AutoProcessor.from_pretrained(
    model_name,
    timeout=1000,
    resume_download=True
)
tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

system_prompt = ""

# Dlib 68 特征点中语义最明确的关键点映射
# 格式: {Dlib_Index: "Semantic_Label"}
FACIAL_LANDMARKS_MAPPING = {
    8: "Chin Tip",                    
    17: "Left Eyebrow Inner End",      
    21: "Left Eyebrow Outer End",      
    22: "Right Eyebrow Inner End",     
    26: "Right Eyebrow Outer End",     
    27: "Top of Nose Bridge",          
    33: "Nose Tip",                    
    36: "Left Eye Outer Corner",       
    39: "Left Eye Inner Corner",       
    42: "Right Eye Inner Corner",      
    45: "Right Eye Outer Corner",      
    48: "Left Mouth Corner",           
    51: "Upper Lip Center",            
    54: "Right Mouth Corner",          
    57: "Lower Lip Center",            
}

def generate_grounding_prompt_with_index():
    """
    随机选择一个语义明确的面部特征点，并生成对应的 Prompt 及其 Dlib 索引。
    
    Returns:
        tuple: (prompt_string, dlib_index)
    """
    # 从字典的键（索引）中随机选择一个
    dlib_index = random.choice(list(FACIAL_LANDMARKS_MAPPING.keys()))
    
    # 获取对应的语义名称
    selected_landmark = FACIAL_LANDMARKS_MAPPING[dlib_index]
    
    # 通用 Prompt 模板
    # 注意：Prompt 本身不包含 index，但函数返回它用于监督
    # prompt_template = (
    #     f"Point to the **{selected_landmark}** of the human face. "
    #     "You must reply **only** with the exact JSON format below, no extra keys, no explanation:\n"
    #     '```json\n[{"point_2d": [x, y]}]\n```'
    # )

    prompt_template = (
        f"Point to the **{selected_landmark}** of the human face, "
        "and output the coordinates in JSON format."
    )
    
    return prompt_template, dlib_index

swanlab.init(
    experiment_name="qwen-vl-RL-landmark",
    description="Finetune Qwen2.5-VL for facial landmark detection",
    config={
        "batch_size": BATCH_SIZE,
        "num_epochs": NUM_EPOCHS,
        "image_size": IMAGE_SIZE,
        "learning_rate": LEARNING_RATE,
        "lora_rank": 16,
    }
)

def prepare_dataset(metadata_path):
    """
    根据metadata.json和npy标注准备训练数据集
    
    参数:
        metadata_path: metadata.json文件路径
        output_file: 输出的训练数据集文件路径
    """
    # 添加路径存在性检查
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Metadata文件不存在：{metadata_path}")
    
    # 加载metadata
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    dataset = []
    
    # 遍历每个样本
    for item in metadata:
        # 加载图像
        image_path = item["image_path"]
        if not os.path.exists(image_path):
            continue
            
        # 加载标注 (npy文件)
        try:
            annotation_path = item["landmark_path"]
            if not os.path.exists(annotation_path):
                continue
            annotation_data = np.load(annotation_path, allow_pickle=True).item()
        except:
            # 读取npy文件
            try:
                annotation_data = item["annotation"]
            except:
                print(f"未找到标注数据!")
                exit(1)
            
        bbox = annotation_data["bbox"]  # [x_min, y_min, x_max, y_max]
        landmarks = annotation_data["landmarks"]  # [[x1,y1], [x2,y2], ...]
        
        # 获取图像尺寸
        width = item["width"]
        height = item["height"]

        try:
            img = Image.open(image_path).convert('RGB')
            img.verify()  # 验证图像完整性
        except Exception as e:
            print(f"图像加载失败: {image_path}, 错误: {e}")
            # 使用默认图像替代
            img = Image.new('RGB', (448, 448), (255, 255, 255))

        # 根据bounding box裁剪人脸区域
        # 1. 先做正方形 crop（256×256）
        bbox = get_bounding_box(landmarks)
        patch, nx1, ny1, scale = square_crop(img, bbox, pad=0.25, out_size=256)

        # 2. 把 68 点全局坐标映射到 patch 坐标
        landmarks = global2patch(landmarks, nx1, ny1, scale)

        landmarks = convert_to_qwen25vl_format(landmarks, height, width)

        # 3. 后面全用 patch 坐标 & patch 图
        width = height = 256
        img = patch

        user_prompt, target_index = generate_grounding_prompt_with_index()
        
        conversation = [
                {
                    "role": "system", 
                    "content": system_prompt},
                {
                    "role": "user", 
                    "content": [
                    {"type": "text", "text":  user_prompt},
                    {"type": "image", "image": img}]
                },
            ]
        
        prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
        responce = f"```json\n[\n\t{{\"point_2d\": [{landmarks[target_index][0]},{landmarks[target_index][1]}], \"label\": \"left mouth corner of the human face\"}}\n]\n```"
        # responce = f"```json\n[\n\t{{\"point_2d\": [{new_landmarks[48][0]},{new_landmarks[48][1]}], \"label\": \"mouth corners of the human face\"}},\n\t{{\"point_2d\": [{new_landmarks[54][0]},{new_landmarks[54][1]}], \"label\": \"mouth corners of the human face\"}}\n]\n```"
        # 构建训练样本
        sample = {
            "image": img,
            "width": width,
            "height": height,
            "gt_landmarks": landmarks,
            "target_index": target_index,
            "solution": responce,
            "prompt": prompt,
        }
        
        dataset.append(sample)
    
        # 添加空数据集检查
    if len(dataset) == 0:
        raise ValueError("数据集为空，请检查metadata.json和标注文件路径")
    
    return dataset

def calculate_nme(pred_point: List[int],
                  gt_point: List[int],
                  norm_factor: float = None) -> float:
    """
    计算归一化平均误差 (NME)。
    优先使用外部传进来的 norm_factor（眼角距离）；
    如果没给，就退回到 bbox 对角线。
    """
    if norm_factor < 1e-6:
        return 1.0

    error = np.linalg.norm(np.array(pred_point) - np.array(gt_point))
    nme = error / norm_factor
    return nme

def nme_reward(
    completions: list[str],          # ← 改为列表
    gt_landmarks: list,              # 每个元素是 68 点 ndarray
    target_index: list[int],         # 每个元素是 int
    **kwargs
) -> list[float]:                   # ← 返回列表
    rewards = []
    for comp, lands, idx in zip(completions, gt_landmarks, target_index):
        try:
            # 1. 提取json
            if "```json" in comp:   
                m = re.search(r'```json(.*?)```', comp, flags=re.S)
                if not m:
                    rewards.append(0.0); continue
                json_str = m.group(1).strip()
            else:
                json_str = comp.strip()
            
            parsed_json = json.loads(json_str)
            pred_point = parsed_json[0]['point_2d']

            # 2. GT
            gt_target_point = lands[idx]

            # 3. 眼角距离归一化
            left_outer, right_outer = lands[36], lands[45]
            norm_factor = np.linalg.norm(np.array(left_outer) - np.array(right_outer))
            norm_factor = max(norm_factor, 1e-6)

            # 4. NME
            nme = calculate_nme(pred_point, gt_target_point, norm_factor=norm_factor)

            # 5. 奖励
            alpha = 0.5
            R_soft_exp = math.exp(-nme * alpha)

            if math.isnan(R_soft_exp) or math.isinf(R_soft_exp):
                rewards.append(0.0)
            else:
                rewards.append(R_soft_exp)
        except Exception:
            rewards.append(0.0)      # 解析失败给 0
    return rewards

def format_reward(completions: list[str], **kwargs) -> list[float]:
    rewards = []
    for text in completions:
        # m = re.search(r'```json(.*?)```', text, flags=re.S)
        # if not m:
        #     rewards.append(0.0); continue
        try:
            data = json.loads(text.strip())
            # 必须严格 [{"point_2d": [int, int]}]
            if (isinstance(data, list) and len(data) == 1 and
                isinstance(data[0], dict) and
                data[0].get("point_2d") is not None and
                len(data[0]["point_2d"]) == 2 and
                all(isinstance(v, int) for v in data[0]["point_2d"])):
                rewards.append(0.1)
            else:
                rewards.append(0.0)
        except Exception:
            rewards.append(0.0)
    return rewards

def train_model():
    assert torch.cuda.is_available(), "必须使用CUDA设备！"
    print(f"当前设备：{torch.cuda.get_device_name(0)}，显存：{torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")
    
    # 1. 加载「带 value head」的 policy（LoRA 权重与你之前训的完全共享）
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        SFT_MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map=device,
        low_cpu_mem_usage=True,
        # attn_implementation="flash_attention_2",  # 使用FlashAttention加速并减少显存
        local_files_only=True,
    )
    # ref_model = create_reference_model(model)   # TRL 工具：共享 LoRA 权重，但停用 dropout
    model.enable_input_require_grads() 

    regex_modules = []
    for i in range(0, 32):          # 后 4 层
        regex_modules += [
            f"visual.blocks.{i}.attn.qkv",
            f"visual.blocks.{i}.attn.proj",
            f"visual.blocks.{i}.mlp.gate_proj",
            f"visual.blocks.{i}.mlp.up_proj",
            f"visual.blocks.{i}.mlp.down_proj",
        ]
    # 可选：把 visual.merger 也拉进来
    regex_modules += [
        # "visual.merger.ln_q",
        "visual.merger.mlp.0",
        "visual.merger.mlp.2",
    ]


    # 配置LoRA (参数高效微调)
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        # target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        target_modules=regex_modules,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False  # 训练时设置为False
    )

    # 2. 数据集换成返回 gt_xy 的版本
    train_dataset = prepare_dataset(os.path.join(DATASET_ROOT, "train.json"))
    print(len(train_dataset))

    # Configure training arguments using GRPOConfig
    training_args = GRPOConfig(
        learning_rate=LEARNING_RATE,
        num_train_epochs=2,
        # max_steps=100,                                        # Number of dataset passes. For full trainings, use `num_train_epochs` instead

        # Parameters that control the data preprocessing
        per_device_train_batch_size=8,                      # Batch size per device during training
        gradient_accumulation_steps=8,              # Number of updates steps to accumulate before
        max_completion_length=256, # default: 256            # Max completion length produced during training
        num_generations=8, # 2, # default: 8                  # Number of generations produced during trainig for comparison
        max_prompt_length=512, # default: 512                # Max prompt lenght of the input prompt used for generation during training

        bf16=True,
        # reward_weights=[0.1, 0.9],                             # Weights for each of the reward functions used during training
        temperature=0.9,                                   # Sampling temperature used for generation during training

        # Parameters related to reporting and saving
        output_dir=GRPO_OUTPUT_DIR,                                # Where to save model checkpoints and logs
        logging_steps=1,                                      # Log training metrics every N steps
        report_to=["swanlab"],                                  # Experiment tracking tool

        # Hub integration
        # push_to_hub=True,
        # log_completions=True
    )



    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[nme_reward],
        args=training_args,
        train_dataset=train_dataset,
        peft_config=lora_config,
        callbacks=[SwanLabCallback(  # 新增回调
            project="qwen-vl-RL-landmark",
            experiment_name="v1.0",
            settings=swanlab.Settings(
                logdir="./model/model_output/swanlog",
            )
        )]
    )

    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    # 4. 只保存 LoRA 权重
    model.save_pretrained("./model/model_output/grpo_face_landmark_model")
    processor.save_pretrained("./model/model_output/grpo_face_landmark_model")

if __name__ == "__main__":
    train_model()