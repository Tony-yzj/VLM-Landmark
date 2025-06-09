import os
import json
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch import nn
import torch.nn.functional as F
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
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

# ------------------ 配置参数 ------------------
DATASET_ROOT = "./dataset/face_train"
BATCH_SIZE = 1  # 根据显存调整
NUM_EPOCHS = 5
LEARNING_RATE = 1e-5
MAX_LENGTH = 1024
WINDOW_SIZE = 14
IMAGE_SIZE = 448  # 必须与Qwen-VL输入尺寸一致
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

swanlab.init(
    experiment_name="qwen-vl-face-landmark",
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
        annotation_path = item["landmark_path"]
        if not os.path.exists(annotation_path):
            continue
            
        # 读取npy文件
        annotation_data = np.load(annotation_path, allow_pickle=True).item()
        bbox = annotation_data["bbox"]  # [x_min, y_min, x_max, y_max]
        landmarks = annotation_data["landmarks"]  # [[x1,y1], [x2,y2], ...]
        
        # 获取图像尺寸
        width = item["width"]
        height = item["height"]
        
        # 构建标注JSON
        annotation_json = {
            "faces": [{
                "landmarks": landmarks
            }]
        }

        try:
            img = Image.open(image_path).convert('RGB')
            img.verify()  # 验证图像完整性
        except Exception as e:
            print(f"图像加载失败: {image_path}, 错误: {e}")
            # 使用默认图像替代
            img = Image.new('RGB', (448, 448), (255, 255, 255))
        
        responce = "(" + str(landmarks[48][0]) + "," + str(landmarks[48][1]) + ")"
        print(responce)
        
        # 构建训练样本
        sample = {
            "image": image_path,
            "width": width,
            "height": height,
            "annotation": annotation_json,
            "conversations": [
                {
                    "role": "system", 
                    "content": "you are a facial landmark detection specialist"},
                {
                    "role": "user", 
                    "content": [
                    {"type": "text", "text": "This image contains human facial info, please detect the position of left angulus oris(corner of mouth) in the image, and give me the coordinates of it as the format \"(x,y)\"."},
                    {"type": "image", "image": img}]
                },
                {
                    "role": "assistant",
                    "content": responce
                }
            ]
        }
        
        dataset.append(sample)
    
        # 添加空数据集检查
    if len(dataset) == 0:
        raise ValueError("数据集为空，请检查metadata.json和标注文件路径")
    
    return dataset

# ------------------ 数据集类 ------------------
class FaceDataset(Dataset):
    def __init__(self, meta_path, processor, max_length=1024):
        self.dataset = prepare_dataset(meta_path)
        assert len(self.dataset) > 0, "数据集不能为空，检查metadata.json或npy文件路径"
        self.processor = processor
        # self.tokenizer = tokenizer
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

    # def __getitem__(self, idx):
    #     item = self.dataset[idx]
        
    #     # 加载原始图像
    #     h, w = item['height'], item['width']
        
    #     full_conversation = item["conversations"]
    #     input_messages = full_conversation[:-1]  # system + user
    #     assistant_content = full_conversation[-1]["content"]  # 助手回答

    #      # 处理对话
    #     text = self.processor.apply_chat_template(
    #         input_messages,
    #         tokenize=False,
    #         add_generation_prompt=True
    #     )

    #     image_inputs, __ = process_vision_info(input_messages)

    #     # 处理图像和文本
    #     inputs = self.processor(
    #         text=[text],
    #         images=image_inputs,
    #         return_tensors="pt",
    #         padding=False,  # 设置最大长度
    #     )

    #     response = self.tokenizer(
    #         assistant_content,
    #         add_special_tokens=False
    #     )

    #     return {
    #         "input_ids": inputs.input_ids[0],
    #         "attention_mask": inputs.attention_mask[0],
    #         "pixel_values": inputs.pixel_values[0],
    #         "image_grid_thw": inputs.image_grid_thw[0],
    #         "response_input_ids": response["input_ids"],
    #         "response_attention_mask": response["attention_mask"]
    #     }
    
    def __getitem__(self, idx):
        item = self.dataset[idx]
        
        # 加载原始图像
        img = np.array(Image.open(item['image']).convert('RGB'))
        h, w = item['height'], item['width']
        
         # 处理对话
        text = self.processor.apply_chat_template(
            item["conversations"],
            tokenize=False,
            add_generation_prompt=False
        )

        image_inputs, __ = process_vision_info(item["conversations"])

        # 处理图像和文本
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            return_tensors="pt",
            padding="max_length",  # 关键修改
            max_length=self.max_length,  # 设置最大长度
            truncation=True
        )

        # 准备标签
        labels = self.processor(
            text=[item["conversations"][2]["content"]],
            return_tensors="pt",
            padding="max_length",
            max_length=self.max_length,
            truncation=True
        ).input_ids

        return {
            "input_ids": inputs.input_ids.squeeze(),
            "attention_mask": inputs.attention_mask.squeeze(),
            "pixel_values": inputs.pixel_values.squeeze(),
            "image_grid_thw": inputs.image_grid_thw.squeeze(),
            "labels": labels.squeeze()
        }

def face_landmark_collate_fn(batch): 
    return {
        'input_ids': torch.stack([item['input_ids'] for item in batch]),
        'attention_mask': torch.stack([item['attention_mask'] for item in batch]),
        'pixel_values': torch.stack([item['pixel_values'] for item in batch]),
        'labels': torch.stack([item['labels'] for item in batch]),
        'image_grid_thw': torch.stack([item['image_grid_thw'] for item in batch])  # 传递网格参数
    }

# def process_func_batch(examples):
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
        
        # 填充
        pad_len = MAX_LENGTH - len(final_input_ids)
        if pad_len > 0:
            final_input_ids += [tokenizer.pad_token_id] * pad_len
            final_attn_mask += [0] * pad_len
            final_labels += [-100] * pad_len
        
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
    
    model_name = "Qwen/Qwen2.5-VL-3B-Instruct"  # 使用Qwen2.5-VL-3B模型
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map=device,
        low_cpu_mem_usage=True,
        # attn_implementation="flash_attention_2",  # 使用FlashAttention加速并减少显存
        use_cache=False
    )
    model.enable_input_require_grads() 
    processor = AutoProcessor.from_pretrained(model_name, use_fast=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    # 配置LoRA (参数高效微调)
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False  # 训练时设置为False
    )

    model = get_peft_model(model, lora_config)
    model.config.use_cache = False
    model.print_trainable_parameters()

    print("检查可训练参数:")
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"可训练参数: {name}")
    
    # 准备数据集
    train_dataset = FaceDataset(os.path.join(DATASET_ROOT, "train.json"), processor, MAX_LENGTH)
    
    # 训练参数
    training_args = TrainingArguments(
        output_dir="./model_output/output",
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=4,
        learning_rate=LEARNING_RATE,
        num_train_epochs=NUM_EPOCHS,
        dataloader_num_workers=2, 
        ddp_find_unused_parameters=False,
        gradient_checkpointing=True,
        logging_dir='./model_output/logs',
        logging_steps=10,
        save_steps=500,
        save_total_limit=2,
        bf16=True,
        remove_unused_columns=False,
        optim="adamw_torch"
    )
    
    # 创建Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=face_landmark_collate_fn,
        callbacks=[SwanLabCallback(  # 新增回调
            project="qwen-vl-face-landmark",
            experiment_name="v1.0",
            settings=swanlab.Settings(
                logdir="./model_output/swanlog",
            )
        )]
    )

    # print("验证梯度计算...")
    # sample = train_dataset[0]
    # inputs = {
    #     "input_ids": sample["input_ids"].unsqueeze(0).to(device),
    #     "attention_mask": sample["attention_mask"].unsqueeze(0).to(device),
    #     "pixel_values": sample["pixel_values"].unsqueeze(0).to(device),
    #     "labels": sample["labels"].unsqueeze(0).to(device),
    #     "image_grid_thw": sample["image_grid_thw"].unsqueeze(0).to(device)
    # }
    # outputs = model(**inputs)
    # loss = outputs.loss
    # loss.backward()
    # print(f"梯度计算成功! 损失: {loss.item()}")
    # 开始训练
    trainer.train()
    
    # 保存模型
    model.save_pretrained("./model_output/face_landmark_model")
    processor.save_pretrained("./model_output/face_landmark_model")
    swanlab.finish() 

if __name__ == "__main__":
    train_model()