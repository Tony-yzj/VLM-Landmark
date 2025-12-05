import os
import json
import torch
import numpy as np
import random
import PIL.Image as Image
import pathlib
import re, math
from transformers import AutoTokenizer, AutoProcessor, Qwen3VLForConditionalGeneration, set_seed
from torch.utils.data import Dataset, DataLoader
from trl import PPOTrainer, PPOConfig, GRPOConfig, GRPOTrainer
from peft import LoraConfig, get_peft_model, PeftModel, TaskType
from typing import Dict, Any, List, Tuple, Optional
import swanlab
from swanlab.integration.transformers import SwanLabCallback

# 导入您 SFT 脚本中的自定义工具函数
from qwen_vl_utils import process_vision_info
from process_point import convert_to_qwen25vl_format, square_crop, global2patch, get_bounding_box

torch.serialization.add_safe_globals([np.core.multiarray._reconstruct])

# ------------------ 配置参数 ------------------
# SFT_MODEL_PATH = "./model/model_output_randompts_better/face_landmark_model" # SFT 模型路径
SFT_MODEL_PATH = "./model/model_output_qwen3_reallybetter/face_landmark_model"
GRPO_OUTPUT_DIR = "./model/model_output/output"
DATASET_ROOT = "./dataset/ibug"
model_name = "Qwen/Qwen3-VL-4B-Instruct" 
# model_name = "Qwen/Qwen2.5-VL-3B-Instruct"

# ------------------ 超参数 --------------------
BATCH_SIZE = 8  # 根据显存调整
NUM_EPOCHS = 1
LEARNING_RATE = 1e-6
MAX_COMP_LENGTH = 256
MAX_PROMPT_LENGTH = 512
NUM_GENERATIONS = 8
GRADIENT_ACCUMULATION_STEPS = 8
WINDOW_SIZE = 14
IMAGE_SIZE = 448  # 必须与Qwen-VL输入尺寸一致
SAMPLES_PER_IMAGE = 2
TEMPERATURE = 0.9
BETA = 0.04
Alpha_NME = 2.5
out_size = 512
# --------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
set_seed(42)

# processor = AutoProcessor.from_pretrained(model_name, padding_side="left")
processor = AutoProcessor.from_pretrained(SFT_MODEL_PATH, use_fast=True, local_files_only=True, padding_side="left")
# tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

# system_prompt = ""
system_prompt = (
    "You are an expert in computer vision and facial landmark detection. "
    "Your task is to first think and then accurately locate the specified facial feature point. "
    "You must output your reasoning process enclosed with '<think>' and '</think>' tags "
    "before outputting the final answer enclosed with '<answer>' and '</answer>' tags. "
    "The <answer> tag must contain **only** the requested JSON format."
)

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
        f"Point to the **{selected_landmark}** of the human face. "
        "Use the viewer's perspective for 'left' and 'right'. "
        "You must reply **only** with the exact JSON format below, no extra keys, no explanation:\n"
        '```json\n[{"point_2d": [x, y]}]\n```'
    )
    prompt_template = (
        f"Point to the **{selected_landmark}** of the human face. "
        "Use the viewer's perspective for 'left' and 'right'. "
        "You should first reason how to get the landmarks location enclosed with the '<think>' and '</think>' tags, then generate the coordinates enclosed with the '<answer>' and '</answer>' tag"
        "Your final answer enclosed with '<answer>' and '</answer>' tags must reply **only** with the exact JSON format below, no extra keys, no explanation:\n"
        '```json\n[{"point_2d": [x, y]}]\n```'
    )
    
    return prompt_template, dlib_index

swanlab.init(
    experiment_name="qwen-vl-RL-landmark",
    description="Finetune Qwen2.5-VL for facial landmark detection",
    config={
        "batch_size": BATCH_SIZE,
        "num_epochs": NUM_EPOCHS,
        "image_size": out_size,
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
        patch, nx1, ny1, scale = square_crop(img, bbox, pad=0.25, out_size=out_size)

        # 2. 把 68 点全局坐标映射到 patch 坐标
        landmarks = global2patch(landmarks, nx1, ny1, scale, out_size)

        # landmarks = convert_to_qwen25vl_format(landmarks, height, width, out_size)

        # 3. 后面全用 patch 坐标 & patch 图
        width = height = out_size
        img = patch

        for i in range(len(landmarks)):
            x, y = landmarks[i]
            x = x / width * 1000
            y = y / height * 1000
            landmarks[i] = [int(x), int(y)]

        for _ in range(SAMPLES_PER_IMAGE):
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
            responce = f"```json\n[\n\t{{\"point_2d\": [{landmarks[target_index][0]},{landmarks[target_index][1]}]}}\n]\n```"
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
    # random.shuffle(dataset)
    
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

# def nme_reward(
#     completions: list[str],          # ← 改为列表
#     gt_landmarks: list,              # 每个元素是 68 点 ndarray
#     target_index: list[int],         # 每个元素是 int
#     **kwargs
# ) -> list[float]:                   # ← 返回列表
#     rewards = []
#     for comp, lands, idx in zip(completions, gt_landmarks, target_index):
#         try:
#             # 1. 提取json
#             if "```json" in comp:   
#                 m = re.search(r'```json(.*?)```', comp, flags=re.S)
#                 if not m:
#                     rewards.append(0.0); continue
#                 json_str = m.group(1).strip()
#             else:
#                 json_str = comp.strip()
            
#             parsed_json = json.loads(json_str)
#             pred_point = parsed_json[0]['point_2d']

#             # 2. GT
#             gt_target_point = lands[idx]

#             # 3. 眼角距离归一化
#             left_outer, right_outer = lands[36], lands[45]
#             norm_factor = np.linalg.norm(np.array(left_outer) - np.array(right_outer))
#             norm_factor = max(norm_factor, 1e-6)

#             # 4. NME
#             nme = calculate_nme(pred_point, gt_target_point, norm_factor=norm_factor)

#             # 5. 奖励
#             alpha = Alpha_NME
#             R_soft_exp = math.exp(-nme * alpha)

#             if math.isnan(R_soft_exp) or math.isinf(R_soft_exp):
#                 rewards.append(0.0)
#             else:
#                 rewards.append(R_soft_exp)
#         except Exception:
#             rewards.append(0.0)      # 解析失败给 0
#     return rewards

import json
import re

# def format_reward(completions: list[str], **kwargs) -> list[float]:
#     rewards = []
#     for text in completions:
#         # 1. 使用正则表达式匹配并提取 ```json ... ``` 块中的内容
#         # flags=re.S (或 re.DOTALL) 允许 '.' 匹配换行符
#         m = re.search(r'```json\s*(.*?)\s*```', text, flags=re.S)
        
#         # 2. 如果匹配成功，我们只解析捕获到的 JSON 内容
#         if m:
#             json_text = m.group(1).strip()
#         # 3. 如果没有匹配到 ```json ... ``` 块，则尝试解析原始文本
#         else:
#             json_text = text.strip()

#         try:
#             # 尝试加载提取出的文本
#             data = json.loads(json_text)
            
#             # 您的原始验证逻辑（必须严格 [{"point_2d": [int, int]}]）
#             if (isinstance(data, list) and len(data) == 1 and
#                 isinstance(data[0], dict) and
#                 data[0].get("point_2d") is not None and
#                 len(data[0]["point_2d"]) == 2 and
#                 all(isinstance(v, int) for v in data[0]["point_2d"])):
#                 rewards.append(1.0)
#             else:
#                 rewards.append(0.0)
#         except Exception:
#             # 解析失败（包括 json_text 不是有效 JSON 的情况）
#             rewards.append(0.0)
            
#     return rewards

def format_reward(completions: list[str], **kwargs) -> list[float]:
    rewards = []
    
    # 正则表达式用于匹配 <think> 和 <answer> 标签
    think_pattern = re.compile(r'<think>.*?</think>', re.DOTALL | re.IGNORECASE)
    answer_pattern = re.compile(r'<answer>\s*(.*?)\s*</answer>', re.DOTALL | re.IGNORECASE)

    for text in completions:
        # 1. 检查是否包含 <think>...</think> 标签
        has_think = bool(think_pattern.search(text))
        
        # 2. 检查是否包含 <answer>...</answer> 标签并提取内容
        answer_match = answer_pattern.search(text)
        has_answer = bool(answer_match)
        
        # 如果缺少 <think> 或 <answer>，直接给 0 分
        if not has_think or not has_answer:
            rewards.append(0.0)
            continue
            
        text_inside_answer = answer_match.group(1).strip()

        # 3. 尝试提取 ```json ... ``` 块中的内容
        m = re.search(r'```json\s*(.*?)\s*```', text_inside_answer, flags=re.S)
        
        if m:
            json_text = m.group(1).strip()
        else:
            json_text = text_inside_answer.strip()

        try:
            # 尝试加载提取出的文本
            data = json.loads(json_text)
            
            # 验证 JSON 结构：必须严格 [{"point_2d": [int, int]}]
            if (isinstance(data, list) and len(data) == 1 and
                isinstance(data[0], dict) and
                data[0].get("point_2d") is not None and
                len(data[0]["point_2d"]) == 2 and
                all(isinstance(v, int) for v in data[0]["point_2d"])):
                rewards.append(1.0) # 格式正确，奖励 1.0
            else:
                rewards.append(0.0) # JSON 结构不符合要求
        except Exception:
            rewards.append(0.0) # JSON 解析失败
            
    return rewards

def nme_reward(
    completions: list[str],          # ← 模型的原始输出 (包含 <think> 和 <answer>)
    image: list,               # ← 未使用，但保留以符合接口
    gt_landmarks: list,              # 每个元素是 68 点 ndarray
    target_index: list[int],         # 每个元素是 int
    **kwargs
) -> list[float]:                   # ← 返回列表
    rewards = []
    
    # 超参数：保证奖励大于 0.01，避免 log(0) 风险
    MIN_REWARD = 0.01
    answer_pattern = re.compile(r'<answer>\s*(.*?)\s*</answer>', re.DOTALL | re.IGNORECASE)

    for comp, lands, idx in zip(completions, gt_landmarks, target_index):
        # 默认奖励为 0.0 (不再是惩罚值)
        current_reward = 0.0
        
        try:
            # 1. 提取 <answer> 标签中的内容
            answer_match = answer_pattern.search(comp)
            if not answer_match:
                rewards.append(current_reward); continue
            
            text_inside_answer = answer_match.group(1).strip()
            
            # 2. 提取 json (处理是否有 ```json``` 块)
            json_match = re.search(r'```json\s*(.*?)\s*```', text_inside_answer, flags=re.S)
            if json_match:
                json_str = json_match.group(1).strip()
            else:
                json_str = text_inside_answer.strip()

            parsed_json = json.loads(json_str)
            
            # 严格检查 JSON 结构: [{"point_2d": [int, int]}]
            if not (isinstance(parsed_json, list) and len(parsed_json) == 1 and
                    isinstance(parsed_json[0], dict) and
                    parsed_json[0].get("point_2d") is not None and
                    len(parsed_json[0]["point_2d"]) == 2 and
                    all(isinstance(v, int) for v in parsed_json[0]["point_2d"])):
                rewards.append(current_reward); continue # JSON 结构不正确，奖励 0.0
            
            pred_point = parsed_json[0]['point_2d']

            # 3. GT
            gt_target_point = lands[idx]
            
            # # draw image with predicted point and gt point for debug
            # from PIL import ImageDraw
            # draw = ImageDraw.Draw(image[0])
            
            # gt_target_point[0] = int(gt_target_point[0] / 1000 * out_size)
            # gt_target_point[1] = int(gt_target_point[1] / 1000 * out_size)
            # draw.ellipse(
            #     xy=(gt_target_point[0]-2, gt_target_point[1]-2, gt_target_point[0]+2, gt_target_point[1]+2),
            #     fill="red", outline="red"
            # )
            # draw.ellipse(
            #     xy=(int(pred_point[0] / 1000 * out_size)-2, int(pred_point[1] / 1000 * out_size)-2, int(pred_point[0] / 1000 * out_size)+2, int(pred_point[1] / 1000 * out_size)+2),
            #     fill="blue", outline="blue"
            # )
            
            # image[0].save(os.path.join("./model/model_output/", "test.png"))

            # 4. 眼角距离归一化
            # 使用 Dlib 索引 36 (左外眼角) 和 45 (右外眼角)
            left_outer, right_outer = lands[36], lands[45] 
            norm_factor = np.linalg.norm(np.array(left_outer) - np.array(right_outer))
            norm_factor = max(norm_factor, 1e-6) # 避免除以零

            # 5. NME
            nme = calculate_nme(pred_point, gt_target_point, norm_factor=norm_factor)

            # 6. 奖励函数: Reward = max(MIN_REWARD, exp(-NME * Alpha_NME))
            alpha = Alpha_NME
            R_soft_exp = math.exp(-nme * alpha)
            current_reward = max(MIN_REWARD, R_soft_exp)

            if math.isnan(current_reward) or math.isinf(current_reward):
                 current_reward = MIN_REWARD
                 
            rewards.append(current_reward)
        except Exception as e:
            # 任何解析错误或运行时错误都给予 0.0 奖励
            rewards.append(0.0) 
            
    return rewards

def train_model():
    assert torch.cuda.is_available(), "必须使用CUDA设备！"
    print(f"当前设备：{torch.cuda.get_device_name(0)}，显存：{torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")
    
    # 1. 加载「带 value head」的 policy（LoRA 权重与你之前训的完全共享）
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map=device,
        low_cpu_mem_usage=True,
        # use_cache=False,
        # attn_implementation="flash_attention_2",  # 使用FlashAttention加速并减少显存
        local_files_only=True,
    )
    
    # 遍历所有参数，将视觉编码器（除 merger 外的 visual.*）全部设置为 requires_grad=False
    for name, param in model.named_parameters():
        # 冻结所有视觉块和 Patch Embedding
        if name.startswith("visual") and not name.startswith("visual.merger"):
             param.requires_grad = False
        else:
            param.requires_grad = True

    # 启用 LoRA 所需的输入梯度
    model.enable_input_require_grads() 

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
    # model = PeftModel.from_pretrained(model, SFT_MODEL_PATH, device_map=device, low_cpu_mem_usage=True, is_trainable=True)

    model.config.use_cache = False
    model.train()
    model.print_trainable_parameters()

    # 打印可训练参数检查
    total_params = 0
    trainable_params = 0
    for name, param in model.named_parameters():
        if param.requires_grad:
            trainable_params += param.numel()
            print(f"可训练参数: {name}, 形状: {param.shape}")
        total_params += param.numel()
    
    print(f"总参数: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
    print(f"可训练参数比例: {100 * trainable_params / total_params:.4f}%")

    # 2. 数据集换成返回 gt_xy 的版本
    train_dataset = prepare_dataset(os.path.join(DATASET_ROOT, "train.json"))
    print(len(train_dataset))

    # Configure training arguments using GRPOConfig
    training_args = GRPOConfig(
        learning_rate=LEARNING_RATE,
        num_train_epochs=NUM_EPOCHS,
        # max_steps=100,                                                # Number of dataset passes. For full trainings, use `num_train_epochs` instead

        # Parameters that control the data preprocessing
        per_device_train_batch_size=BATCH_SIZE,                         # Batch size per device during training
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,        # Number of updates steps to accumulate before
        max_completion_length=MAX_COMP_LENGTH, # default: 256           # Max completion length produced during training
        num_generations=NUM_GENERATIONS, # 2, # default: 8              # Number of generations produced during trainig for comparison
        max_prompt_length=MAX_PROMPT_LENGTH, # default: 512             # Max prompt lenght of the input prompt used for generation during training

        reward_weights=[0.1, 0.9],                                      # Weights for each of the reward functions used during training
        temperature=TEMPERATURE,                                        # Sampling temperature used for generation during training
        beta = BETA,                                                    # Weight of the KL divergence term used during training

        # max_steps=int(len(train_dataset) * NUM_EPOCHS * 8 // (8 * 8)), # Optional: total number of training steps
        warmup_ratio=0.03,                                              # Warmup ratio for learning rate scheduler
        bf16=True,                                                      # Use bf16 precision
        optim="adamw_torch",                                            # Optimizer type
        gradient_checkpointing=False,                                  # in GRPO trainer, true would cause grad error?

        # Parameters related to reporting and saving
        output_dir=GRPO_OUTPUT_DIR,                                     # Where to save model checkpoints and logs
        logging_dir='./model/model_output/logs',
        save_steps=500,
        save_total_limit=2,
        logging_steps=10,                                               # Log training metrics every N steps
        report_to=["swanlab"],                                          # Experiment tracking tool
    )



    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[format_reward, nme_reward],
        args=training_args,
        train_dataset=train_dataset,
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
    model.save_pretrained("./model/model_output/face_landmark_model")
    processor.save_pretrained("./model/model_output/face_landmark_model")

if __name__ == "__main__":
    train_model()