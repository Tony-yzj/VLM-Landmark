# # import os
# # import json
# # import torch
# # from pathlib import Path
# # import numpy as np
# # from torch.utils.data import Dataset, DataLoader
# # from torch.optim import AdamW
# # from torch.optim.lr_scheduler import CosineAnnealingLR
# # from torch import nn
# # import torch.nn.functional as F
# # from PIL import Image
# # import albumentations as A
# # from albumentations.pytorch import ToTensorV2
# # from transformers import (
# #     Qwen2_5_VLForConditionalGeneration,
# #     AutoImageProcessor,
# #     AutoTokenizer,
# #     AutoProcessor,
# #     AutoConfig
# # )
# # from qwen_vl_utils import process_vision_info
# # from transformers import TrainingArguments, Trainer
# # from peft import LoraConfig, get_peft_model, TaskType
# # from process_point import convert_to_qwen25vl_format
# # import re
# # from typing import Dict, List, Optional, Tuple

# # # ------------------ 配置参数 ------------------
# # # 获取项目根目录
# # project_root = Path(__file__).resolve().parent.parent

# # DATASET_ROOT = project_root / "dataset" / "ibug"
# # model_name = "Qwen/Qwen2.5-VL-3B-Instruct"
# # BATCH_SIZE = 1
# # NUM_EPOCHS = 10
# # LEARNING_RATE = 1e-5
# # MAX_LENGTH = 1024
# # WINDOW_SIZE = 14
# # IMAGE_SIZE = 448
# # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# # processor = AutoProcessor.from_pretrained(model_name, use_fast=True)
# # tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

# # # 坐标相关的特殊token
# # COORDINATE_TOKENS = ['(', ')', ',']
# # COORDINATE_PATTERN = r'\(\s*(\d+)\s*,\s*(\d+)\s*\)'

# # class CoordinateAwareLoss(nn.Module):
# #     """
# #     改进的损失函数，专门用于坐标回归任务
# #     包含：
# #     1. 标准语言模型损失
# #     2. 坐标格式正则化损失
# #     3. 坐标数值回归损失
# #     """
# #     def __init__(self, format_weight=0.3, coordinate_weight=2.0, ignore_index=-100):
# #         super().__init__()
# #         self.format_weight = format_weight
# #         self.coordinate_weight = coordinate_weight
# #         self.ignore_index = ignore_index
# #         self.lm_loss = nn.CrossEntropyLoss(ignore_index=ignore_index)
        
# #     def extract_coordinates_from_text(self, text: str) -> List[Tuple[int, int]]:
# #         """从文本中提取坐标对"""
# #         matches = re.findall(COORDINATE_PATTERN, text)
# #         coordinates = []
# #         for match in matches:
# #             try:
# #                 x, y = int(match[0]), int(match[1])
# #                 coordinates.append((x, y))
# #             except ValueError:
# #                 continue
# #         return coordinates
    
# #     def extract_coordinates_from_tokens(self, tokens: List[str]) -> List[Tuple[int, int]]:
# #         """从token序列中提取坐标对"""
# #         text = ''.join(tokens)
# #         return self.extract_coordinates_from_text(text)
    
# #     def format_regularization_loss(self, generated_tokens: torch.Tensor, 
# #                                  target_coordinates: List[Tuple[int, int]]) -> torch.Tensor:
# #         """格式正则化损失 - 鼓励生成正确的坐标格式"""
# #         batch_size = generated_tokens.shape[0]
# #         format_loss = torch.zeros(1, device=generated_tokens.device)
        
# #         # 将生成的token转换为文本进行分析
# #         for i in range(batch_size):
# #             generated_text = tokenizer.decode(generated_tokens[i], skip_special_tokens=True)
            
# #             # 检查是否包含正确的坐标格式
# #             coordinate_matches = re.findall(COORDINATE_PATTERN, generated_text)
            
# #             if len(coordinate_matches) == 0:
# #                 # 没有检测到坐标格式，给予惩罚
# #                 format_loss += 1.0
# #             else:
# #                 # 检测到坐标格式，给予奖励
# #                 format_loss -= 0.1 * len(coordinate_matches)
        
# #         return format_loss / batch_size
    
# #     def coordinate_regression_loss(self, generated_text: str, 
# #                                  target_coordinates: List[Tuple[int, int]]) -> torch.Tensor:
# #         """坐标回归损失 - 精确匹配目标坐标"""
# #         if not target_coordinates:
# #             return torch.zeros(1, device=device)
        
# #         pred_coordinates = self.extract_coordinates_from_text(generated_text)
        
# #         if not pred_coordinates:
# #             # 没有提取到坐标，返回最大损失
# #             return torch.ones(1, device=device) * 100.0
        
# #         # 只考虑第一个坐标（左嘴角）
# #         if len(pred_coordinates) > 0 and len(target_coordinates) > 0:
# #             pred_x, pred_y = pred_coordinates[0]
# #             target_x, target_y = target_coordinates[0], target_coordinates[1]
            
# #             # 计算欧氏距离损失
# #             coord_loss = torch.sqrt(
# #                 torch.tensor((pred_x - target_x) ** 2 + (pred_y - target_y) ** 2, 
# #                            dtype=torch.float32, device=device)
# #             )
            
# #             # 添加坐标范围惩罚（防止超出图像边界）
# #             boundary_penalty = 0.0
# #             if pred_x < 0 or pred_x > IMAGE_SIZE or pred_y < 0 or pred_y > IMAGE_SIZE:
# #                 boundary_penalty = 10.0
                
# #             return coord_loss + boundary_penalty
        
# #         return torch.zeros(1, device=device)
    
# #     def forward(self, logits: torch.Tensor, labels: torch.Tensor, 
# #                 generated_tokens: torch.Tensor, target_coordinates: List[List[Tuple[int, int]]],
# #                 attention_mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
# #         """
# #         前向传播计算复合损失
        
# #         Args:
# #             logits: 模型输出的logits [batch_size, seq_len, vocab_size]
# #             labels: 目标标签 [batch_size, seq_len]
# #             generated_tokens: 生成的token序列 [batch_size, seq_len]
# #             target_coordinates: 目标坐标列表
# #             attention_mask: 注意力掩码
            
# #         Returns:
# #             包含各种损失组件的字典
# #         """
# #         # 1. 标准语言模型损失
# #         shift_logits = logits[..., :-1, :].contiguous()
# #         shift_labels = labels[..., 1:].contiguous()
        
# #         if attention_mask is not None:
# #             # 只计算非填充部分的损失
# #             active_loss = attention_mask[..., 1:].contiguous().view(-1) == 1
# #             active_logits = shift_logits.view(-1, shift_logits.size(-1))[active_loss]
# #             active_labels = shift_labels.view(-1)[active_loss]
# #             lm_loss = self.lm_loss(active_logits, active_labels)
# #         else:
# #             lm_loss = self.lm_loss(shift_logits.view(-1, shift_logits.size(-1)), 
# #                                   shift_labels.view(-1))
        
# #         # 2. 格式正则化损失
# #         format_loss = torch.zeros(1, device=logits.device)
        
# #         # 3. 坐标回归损失
# #         coord_loss = torch.zeros(1, device=logits.device)
        
# #         batch_size = logits.shape[0]
        
# #         for i in range(batch_size):
# #             # 生成文本用于分析
# #             generated_text = tokenizer.decode(generated_tokens[i], skip_special_tokens=True)
            
# #             # 格式损失
# #             format_loss += self.format_regularization_loss(
# #                 generated_tokens[i:i+1], target_coordinates[i]
# #             )
            
# #             # 坐标回归损失
# #             if i < len(target_coordinates):
# #                 coord_loss += self.coordinate_regression_loss(
# #                     generated_text, target_coordinates[i]
# #                 )
        
# #         # 平均批次损失
# #         format_loss = format_loss / batch_size
# #         coord_loss = coord_loss / batch_size
        
# #         # 复合损失
# #         total_loss = (lm_loss + 
# #                      self.format_weight * format_loss + 
# #                      self.coordinate_weight * coord_loss)
        
# #         return {
# #             'total_loss': total_loss,
# #             'lm_loss': lm_loss,
# #             'format_loss': format_loss,
# #             'coord_loss': coord_loss
# #         }

# # class ImprovedFaceDataset(Dataset):
# #     def __init__(self, meta_path: str | Path, processor, max_length=1024):
# #         print(f"加载数据集 from {meta_path} ...")
# #         self.dataset = self.prepare_dataset_with_coordinates(Path(meta_path))
# #         assert len(self.dataset) > 0, "数据集不能为空，检查 metadata.json 或 npy 文件路径"
# #         print(f"加载完成！数据集大小: {len(self.dataset)}")
# #         self.processor = processor
# #         self.tokenizer = tokenizer
# #         self.max_length = max_length

# #     def prepare_dataset_with_coordinates(self, metadata_path: Path):
# #         if not metadata_path.exists():          # Path 方法
# #             raise FileNotFoundError(f"Metadata 文件不存在：{metadata_path}")

# #         metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
# #         dataset = []

# #         for item in metadata:
# #             image_path = Path(item["image_path"])
# #             if not image_path.exists():
# #                 continue

# #             try:
# #                 annotation_path = Path(item["landmark_path"])
# #                 annotation_data = np.load(annotation_path, allow_pickle=True).item()
# #             except Exception:
# #                 try:
# #                     annotation_data = item["annotation"]
# #                 except Exception:
# #                     continue

# #             landmarks = annotation_data["landmarks"]
# #             width, height = item["width"], item["height"]

# #             # 坐标转换、resize 逻辑 …（略）
# #             new_landmarks = convert_to_qwen25vl_format(landmarks, height, width)

# #             try:
# #                 img = Image.open(image_path).convert("RGB")
# #                 img.verify()
# #             except Exception:
# #                 img = Image.new("RGB", (448, 448), (255, 255, 255))

# #             if width >= 1600 or height >= 1600:
# #                 img = img.resize((width // 4, height // 4), Image.BILINEAR)
# #                 new_landmarks = [[x // 4, y // 4] for x, y in new_landmarks]
# #                 width //= 4
# #                 height //= 4
# #             elif width >= 800 or height >= 800:
# #                 img = img.resize((width // 2, height // 2), Image.BILINEAR)
# #                 new_landmarks = [[x // 2, y // 2] for x, y in new_landmarks]
# #                 width //= 2
# #                 height //= 2

# #             target_coordinate = (new_landmarks[48][0], new_landmarks[48][1])
# #             response = f"({target_coordinate[0]},{target_coordinate[1]})"

# #             sample = {
# #                 "image": str(image_path),   # 需要字符串的地方再转
# #                 "width": width,
# #                 "height": height,
# #                 "target_coordinate": target_coordinate,
# #                 "conversations": [
# #                     {
# #                         "role": "system",
# #                         "content": "You are a facial landmark detection specialist. You must respond ONLY with coordinates in the exact format \"(x,y)\" where x and y are integers. Do not include any additional text or explanation."
# #                     },
# #                     {
# #                         "role": "user",
# #                         "content": [
# #                             {"type": "text", "text": "This image contains human facial info. Detect the position of left angulus oris (corner of mouth) and respond ONLY with the coordinates in format \"(x,y)\"."},
# #                             {"type": "image", "image": img}
# #                         ]
# #                     },
# #                     {
# #                         "role": "assistant",
# #                         "content": response
# #                     }
# #                 ]
# #             }
# #             dataset.append(sample)
# #         return dataset

# #     def __len__(self):
# #         return len(self.dataset)
    
# #     def __getitem__(self, idx):
# #         item = self.dataset[idx]
        
# #         full_conversation = item["conversations"]
# #         input_messages = full_conversation[:-1]
# #         assistant_content = full_conversation[-1]["content"]
        
# #         # 处理对话
# #         text = self.processor.apply_chat_template(
# #             input_messages,
# #             tokenize=False,
# #             add_generation_prompt=True
# #         )
        
# #         image_inputs, __ = process_vision_info(input_messages)
        
# #         # 处理图像和文本
# #         inputs = self.processor(
# #             text=[text],
# #             images=image_inputs,
# #             return_tensors="pt",
# #             padding=False,
# #         )
        
# #         response = self.tokenizer(
# #             assistant_content,
# #             add_special_tokens=False
# #         )
        
# #         return {
# #             "input_ids": inputs.input_ids.squeeze(),
# #             "attention_mask": inputs.attention_mask.squeeze(),
# #             "pixel_values": inputs.pixel_values.squeeze(),
# #             "image_grid_thw": inputs.image_grid_thw.squeeze(),
# #             "response_input_ids": response["input_ids"],
# #             "response_attention_mask": response["attention_mask"],
# #             "target_coordinate": item["target_coordinate"]  # 添加坐标目标
# #         }

# # def improved_process_func_batch(examples):
# #     """改进的数据处理函数，支持坐标感知损失"""
# #     batch = {k: [] for k in ["input_ids", "attention_mask", "labels", "pixel_values", "image_grid_thw", "target_coordinates"]}
    
# #     for item in examples:
# #         # 获取输入序列
# #         input_ids = item["input_ids"].tolist()
# #         attn_mask = item["attention_mask"].tolist()
# #         pixel_vals = item["pixel_values"]
# #         grid_thw = item["image_grid_thw"]
# #         target_coord = item["target_coordinate"]
        
# #         # 获取助手回答
# #         resp_ids = item["response_input_ids"]
# #         resp_mask = item["response_attention_mask"]
        
# #         # 计算可用空间
# #         remaining = MAX_LENGTH - len(input_ids) - 1
        
# #         # 截断回答以适应空间
# #         if remaining < 0:
# #             keep_ratio = 0.3
# #             min_system_len = int(len(input_ids) * keep_ratio)
            
# #             trunc_len = MAX_LENGTH - 1 - min_system_len
# #             input_ids = input_ids[:min_system_len] + input_ids[-trunc_len:]
# #             attn_mask = attn_mask[:min_system_len] + attn_mask[-trunc_len:]
# #             remaining = 0
        
# #         resp_ids = resp_ids[:remaining]
# #         resp_mask = resp_mask[:remaining]
        
# #         # 构建最终序列
# #         final_input_ids = input_ids + resp_ids + [tokenizer.eos_token_id]
# #         final_attn_mask = attn_mask + resp_mask + [1]
        
# #         # 标签：忽略输入部分，只计算回答部分
# #         final_labels = [-100] * len(input_ids) + resp_ids + [tokenizer.eos_token_id]
        
# #         # 填充
# #         pad_len = MAX_LENGTH - len(final_input_ids)
# #         if pad_len > 0:
# #             final_input_ids += [tokenizer.pad_token_id] * pad_len
# #             final_attn_mask += [0] * pad_len
# #             final_labels += [-100] * pad_len
# #         elif pad_len < 0:
# #             print(f"样本超过最大长度，跳过处理")
# #             continue
        
# #         # 添加到批次
# #         batch["input_ids"].append(final_input_ids)
# #         batch["attention_mask"].append(final_attn_mask)
# #         batch["labels"].append(final_labels)
# #         batch["pixel_values"].append(pixel_vals)
# #         batch["image_grid_thw"].append(grid_thw)
# #         batch["target_coordinates"].append(target_coord)
    
# #     return {
# #         "input_ids": torch.tensor(batch["input_ids"], dtype=torch.long),
# #         "attention_mask": torch.tensor(batch["attention_mask"], dtype=torch.long),
# #         "labels": torch.tensor(batch["labels"], dtype=torch.long),
# #         "pixel_values": torch.stack(batch["pixel_values"]),
# #         "image_grid_thw": torch.stack(batch["image_grid_thw"]),
# #         "target_coordinates": batch["target_coordinates"]
# #     }

# # class ImprovedTrainer(Trainer):
# #     """改进的Trainer类，支持坐标感知损失"""
# #     def __init__(self, coordinate_loss_weight=2.0, format_loss_weight=0.3, *args, **kwargs):
# #         super().__init__(*args, **kwargs)
# #         self.coordinate_criterion = CoordinateAwareLoss(
# #             format_weight=format_loss_weight,
# #             coordinate_weight=coordinate_loss_weight
# #         )
    
# #     def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
# #         """计算改进的复合损失"""
# #         # 获取目标坐标
# #         target_coordinates = inputs.pop("target_coordinates")
        
# #         # 前向传播
# #         outputs = model(**inputs)
# #         logits = outputs.logits
        
# #         # 生成文本用于分析
# #         generated_tokens = torch.argmax(logits, dim=-1)
        
# #         # 计算复合损失
# #         loss_dict = self.coordinate_criterion(
# #             logits=logits,
# #             labels=inputs["labels"],
# #             generated_tokens=generated_tokens,
# #             target_coordinates=target_coordinates,
# #             attention_mask=inputs.get("attention_mask")
# #         )
        
# #         # 记录各个损失组件
# #         if self.state.global_step % 10 == 0:  # 每10步记录一次
# #             for loss_name, loss_value in loss_dict.items():
# #                 self.log({f"train_{loss_name}": loss_value.item()})
        
# #         return (loss_dict['total_loss'], outputs) if return_outputs else loss_dict['total_loss']

# # def train_model_improved():
# #     assert torch.cuda.is_available(), "必须使用 CUDA 设备！"
# #     print(f"当前设备：{torch.cuda.get_device_name(0)}，"
# #           f"显存：{torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

# #     model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
# #         model_name,
# #         torch_dtype=torch.bfloat16,
# #         device_map=device,
# #         low_cpu_mem_usage=True,
# #         use_cache=False,
# #         local_files_only=True,
# #     )
# #     model.enable_input_require_grads()

# #     lora_config = LoraConfig(
# #         r=16,
# #         lora_alpha=32,
# #         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
# #         lora_dropout=0.05,
# #         bias="none",
# #         task_type=TaskType.CAUSAL_LM,
# #         inference_mode=False
# #     )
# #     model = get_peft_model(model, lora_config)
# #     model.config.use_cache = False
# #     model.print_trainable_parameters()

# #     train_dataset = ImprovedFaceDataset(DATASET_ROOT / "train.json", processor, MAX_LENGTH)

# #     output_dir = project_root / "model" / "model_output" / "improved"
# #     logging_dir = project_root / "model" / "model_output" / "logs"
# #     output_dir.mkdir(parents=True, exist_ok=True)
# #     logging_dir.mkdir(parents=True, exist_ok=True)

# #     training_args = TrainingArguments(
# #         output_dir=str(output_dir),      # 这里需要字符串
# #         per_device_train_batch_size=BATCH_SIZE,
# #         gradient_accumulation_steps=4,
# #         learning_rate=LEARNING_RATE,
# #         num_train_epochs=NUM_EPOCHS,
# #         dataloader_num_workers=0,
# #         ddp_find_unused_parameters=False,
# #         gradient_checkpointing=True,
# #         logging_dir=str(logging_dir),
# #         logging_steps=10,
# #         save_steps=500,
# #         save_total_limit=2,
# #         bf16=True,
# #         remove_unused_columns=False,
# #         optim="adamw_torch",
# #         report_to=[]
# #     )

# #     trainer = ImprovedTrainer(
# #         model=model,
# #         args=training_args,
# #         train_dataset=train_dataset,
# #         data_collator=improved_process_func_batch,
# #         coordinate_loss_weight=2.0,
# #         format_loss_weight=0.3,
# #         callbacks=[]
# #     )

# #     # 恢复训练检测也改成 Path
# #     if any(p.is_dir() and p.name.startswith("checkpoint-")
# #            for p in output_dir.iterdir()):
# #         trainer.train(resume_from_checkpoint=True)
# #     else:
# #         trainer.train()

# #     # 保存模型
# #     model_save_path = project_root / "model" / "model_output" / "face_landmark_model_improved"
# #     processor_save_path = model_save_path          # 可共用同一目录
# #     model_save_path.mkdir(parents=True, exist_ok=True)

# #     model.save_pretrained(str(model_save_path))
# #     processor.save_pretrained(str(processor_save_path))

# #     print(f"模型已保存到: {model_save_path}")
# #     print(f"处理器已保存到: {processor_save_path}")

# # if __name__ == "__main__":
# #     train_model_improved()

# import os
# import json
# import torch
# import pathlib
# import numpy as np
# from torch.utils.data import Dataset, DataLoader
# from torch.optim import AdamW
# from torch.optim.lr_scheduler import CosineAnnealingLR
# from torch import nn
# import torch.nn.functional as F
# from PIL import Image
# import albumentations as A
# from albumentations.pytorch import ToTensorV2
# from transformers import (
#     Qwen2_5_VLForConditionalGeneration,
#     AutoImageProcessor,
#     AutoTokenizer,
#     AutoProcessor,
#     AutoConfig
# )
# from qwen_vl_utils import process_vision_info
# from transformers import TrainingArguments, Trainer
# from peft import LoraConfig, get_peft_model, TaskType
# import swanlab
# from swanlab.integration.transformers import SwanLabCallback
# from process_point import convert_to_qwen25vl_format, square_crop, global2patch, get_bounding_box

# class DigitWeightedQwen2_5_VL(Qwen2_5_VLForConditionalGeneration):
#     digit_token_ids = None

#     @torch.no_grad()
#     def _build_digit_mask(self, input_ids, labels, weight=10.0):
#         if self.digit_token_ids is None:
#             self.digit_token_ids = torch.tensor(
#                 [self.tokenizer.convert_tokens_to_ids(str(i)) for i in range(10)],
#                 device=input_ids.device, dtype=torch.long
#             )

#         mask = torch.ones_like(input_ids, dtype=torch.float)
#         for b in range(input_ids.shape[0]):
#             met_first_digit = False
#             for pos in range(input_ids.shape[1]):
#                 if labels[b, pos] == -100:
#                     continue
#                 if input_ids[b, pos] in self.digit_token_ids:
#                     if not met_first_digit:
#                         met_first_digit = True
#                     else:
#                         mask[b, pos] = weight
#         return mask

#     def forward(self, **kwargs):
#         kwargs.pop("num_items_in_batch", None)
#         labels = kwargs.get("labels")
#         outputs = super().forward(**kwargs)
#         logits = outputs.logits

#         if labels is None:
#             return outputs

#         # 1. 构造权重（与 labels 同长）
#         weight_mask = self._build_digit_mask(
#             input_ids=kwargs["input_ids"],   # ← 用真正的 input_ids
#             labels=labels,
#             weight=10.0
#         )

#         # 2. 移位对齐
#         shift_logits = logits[..., :-1, :].contiguous()
#         shift_labels = labels[..., 1:].contiguous()
#         shift_weight = weight_mask[..., 1:].contiguous()

#         # 3. 加权交叉熵
#         loss = F.cross_entropy(
#             shift_logits.view(-1, shift_logits.size(-1)),
#             shift_labels.view(-1),
#             reduction="none"
#         )
#         loss = (loss * shift_weight.view(-1)).sum() / shift_weight.sum().clamp(min=1)

#         outputs.loss = loss
#         return outputs

# # ------------------ 配置参数 ------------------
# DATASET_ROOT = "./dataset/ibug"
# model_name = "Qwen/Qwen2.5-VL-3B-Instruct"  # 使用Qwen2.5-VL-3B模型
# BATCH_SIZE = 1  # 根据显存调整
# NUM_EPOCHS = 10
# LEARNING_RATE = 1e-5
# MAX_LENGTH = 1024
# WINDOW_SIZE = 14
# IMAGE_SIZE = 448  # 必须与Qwen-VL输入尺寸一致
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# processor = AutoProcessor.from_pretrained(model_name, use_fast=True)
# tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

# # system_prompt = """
# # You are a facial landmark detection specialist. You must respond ONLY with coordinates in the exact format "x y" where x and y are integers.
# # Example of a valid response: 0123 0456
# # Example of an invalid response: The coordinate is 123, 456.
# # Do not include any additional text or explanation.
# # """
# system_prompt = ""
# user_prompt = (
#     "point to right mouth corner of the human face, output the coordinates in JSON format."
# )

# swanlab.init(
#     experiment_name="qwen-vl-face-landmark",
#     description="Finetune Qwen2.5-VL for facial landmark detection",
#     config={
#         "batch_size": BATCH_SIZE,
#         "num_epochs": NUM_EPOCHS,
#         "image_size": IMAGE_SIZE,
#         "learning_rate": LEARNING_RATE,
#         "lora_rank": 16,
#     }
# )

# def prepare_dataset(metadata_path):
#     """
#     根据metadata.json和npy标注准备训练数据集
    
#     参数:
#         metadata_path: metadata.json文件路径
#         output_file: 输出的训练数据集文件路径
#     """
#     # 添加路径存在性检查
#     if not os.path.exists(metadata_path):
#         raise FileNotFoundError(f"Metadata文件不存在：{metadata_path}")
    
#     # 加载metadata
#     with open(metadata_path, 'r') as f:
#         metadata = json.load(f)
    
#     dataset = []
    
#     # 遍历每个样本
#     for item in metadata:
#         # 加载图像
#         image_path = item["image_path"]
#         if not os.path.exists(image_path):
#             continue
            
#         # 加载标注 (npy文件)
#         try:
#             annotation_path = item["landmark_path"]
#             if not os.path.exists(annotation_path):
#                 continue
#             annotation_data = np.load(annotation_path, allow_pickle=True).item()
#         except:
#             # 读取npy文件
#             try:
#                 annotation_data = item["annotation"]
#             except:
#                 print(f"未找到标注数据!")
#                 exit(1)
            
#         bbox = annotation_data["bbox"]  # [x_min, y_min, x_max, y_max]
#         landmarks = annotation_data["landmarks"]  # [[x1,y1], [x2,y2], ...]
        
#         # 获取图像尺寸
#         width = item["width"]
#         height = item["height"]

#         try:
#             img = Image.open(image_path).convert('RGB')
#             img.verify()  # 验证图像完整性
#         except Exception as e:
#             print(f"图像加载失败: {image_path}, 错误: {e}")
#             # 使用默认图像替代
#             img = Image.new('RGB', (448, 448), (255, 255, 255))

#         # 根据bounding box裁剪人脸区域
#         # 1. 先做正方形 crop（256×256）
#         bbox = get_bounding_box(landmarks)
#         patch, nx1, ny1, scale = square_crop(img, bbox, pad=0.25, out_size=448)

#         # 2. 把 68 点全局坐标映射到 patch 坐标
#         landmarks = global2patch(landmarks, nx1, ny1, scale)

#         # 3. 后面全用 patch 坐标 & patch 图
#         width = height = 448
#         img = patch
        
#         # FIX IT: resize image if too large(>max prompt length)
#         # if width >= 1600 or height >= 1600:
#         #     img = img.resize((int(width/4), int(height/4)), Image.BILINEAR)
#         #     new_landmarks = [
#         #         [int(x/4), int(y/4)] for x, y in new_landmarks
#         #     ]
#         #     width = int(width / 4)
#         #     height = int(height / 4)
#         #     bbox = [int(x/4) for x in bbox]
#         # elif width >= 800 or height >= 800:
#         #     img = img.resize((int(width/2), int(height/2)), Image.BILINEAR)
#         #     new_landmarks = [
#         #         [int(x/2), int(y/2)] for x, y in new_landmarks
#         #     ]
#         #     width = int(width / 2)
#         #     height = int(height / 2)
#         #     bbox = [int(x/2) for x in bbox]

#         new_landmarks = convert_to_qwen25vl_format(landmarks, height, width)
#         # 构建标注JSON
#         annotation_json = {
#             "faces": [{
#                 "landmarks": new_landmarks
#             }]
#         }

#         # responce = "(" + str(new_landmarks[48][0]) + "," + str(new_landmarks[48][1]) + ")" 
#         # responce = f"({new_landmarks[48][0]:04d},{new_landmarks[48][1]:04d})"
#         responce = f"```json\n[\n\t{{\"point_2d\": [{new_landmarks[48][0]},{new_landmarks[48][1]}], \"label\": \"left mouth corner of the human face\"}}\n]\n```"
#         # responce = f"```json\n[\n\t{{\"point_2d\": [{new_landmarks[48][0]},{new_landmarks[48][1]}], \"label\": \"mouth corners of the human face\"}},\n\t{{\"point_2d\": [{new_landmarks[54][0]},{new_landmarks[54][1]}], \"label\": \"mouth corners of the human face\"}}\n]\n```"
#         # 构建训练样本
#         sample = {
#             "image": image_path,
#             "width": width,
#             "height": height,
#             "annotation": annotation_json,
#             "conversations": [
#                 {
#                     "role": "system", 
#                     "content": system_prompt},
#                 {
#                     "role": "user", 
#                     "content": [
#                     {"type": "text", "text":  user_prompt},
#                     {"type": "image", "image": img}]
#                 },
#                 {
#                     "role": "assistant",
#                     "content": responce
#                 }
#             ]
#         }
        
#         dataset.append(sample)
    
#         # 添加空数据集检查
#     if len(dataset) == 0:
#         raise ValueError("数据集为空，请检查metadata.json和标注文件路径")
    
#     return dataset

# # ------------------ 数据集类 ------------------
# class FaceDataset(Dataset):
#     def __init__(self, meta_path, processor, max_length=1024):
#         self.dataset = prepare_dataset(meta_path)
#         assert len(self.dataset) > 0, "数据集不能为空，检查metadata.json或npy文件路径"
#         self.processor = processor
#         self.tokenizer = tokenizer
#         self.max_length = max_length
        
#         # # 数据增强管道
#         # self.aug = A.Compose([
#         #     A.HorizontalFlip(p=0.5),
#         #     A.Rotate(limit=15, p=0.3),
#         #     A.RandomResizedCrop(
#         #         size=[IMAGE_SIZE, IMAGE_SIZE],
#         #         scale=(0.7, 1.0),
#         #         ratio=(0.8, 1.2),
#         #     ),
#         #     A.ColorJitter(0.2, 0.2, 0.2, 0.1, p=0.5),
#         #     A.CoarseDropout(max_holes=8, max_height=32, max_width=32, p=0.3),
#         #     ToTensorV2()
#         # ], bbox_params=A.BboxParams(format='pascal_voc'), 
#         #    keypoint_params=A.KeypointParams(format='xy', remove_invisible=False))

#     def __len__(self):
#         return len(self.dataset)

#     def __getitem__(self, idx):
#         item = self.dataset[idx]
        
#         # 加载原始图像
#         h, w = item['height'], item['width']
        
#         full_conversation = item["conversations"]
#         input_messages = full_conversation[:-1]  # system + user
#         assistant_content = full_conversation[-1]["content"]  # 助手回答

#          # 处理对话
#         text = self.processor.apply_chat_template(
#             input_messages,
#             tokenize=False,
#             add_generation_prompt=True
#         )

#         image_inputs, __ = process_vision_info(input_messages)

#         # 处理图像和文本
#         inputs = self.processor(
#             text=[text],
#             images=image_inputs,
#             return_tensors="pt",
#             padding=False,  # 设置最大长度
#         )

#         response = self.tokenizer(
#             assistant_content,
#             add_special_tokens=False
#         )

#         return {
#             "input_ids": inputs.input_ids.squeeze(),
#             "attention_mask": inputs.attention_mask.squeeze(),
#             "pixel_values": inputs.pixel_values.squeeze(),
#             "image_grid_thw": inputs.image_grid_thw.squeeze(),
#             "response_input_ids": response["input_ids"],
#             "response_attention_mask": response["attention_mask"]
#         }

# def process_func_batch(examples):
#     batch = {k: [] for k in ["input_ids", "attention_mask", "labels", "pixel_values", "image_grid_thw"]}
    
#     for item in examples:
#         # 获取输入序列（包含system提示）
#         input_ids = item["input_ids"].tolist()
#         attn_mask = item["attention_mask"].tolist()
#         pixel_vals = item["pixel_values"]
#         grid_thw = item["image_grid_thw"]
        
#         # 获取助手回答
#         resp_ids = item["response_input_ids"]
#         resp_mask = item["response_attention_mask"]
        
#         # 计算可用空间（保留EOS位置）
#         remaining = MAX_LENGTH - len(input_ids) - 1
        
#         # 截断回答以适应空间
#         if remaining < 0:
#             # 优先保留system提示
#             keep_ratio = 0.3  # 至少保留30%的system内容
#             min_system_len = int(len(input_ids) * keep_ratio)
            
#             trunc_len = MAX_LENGTH - 1 - min_system_len
#             input_ids = input_ids[:min_system_len] + input_ids[-trunc_len:]
#             attn_mask = attn_mask[:min_system_len] + attn_mask[-trunc_len:]
#             remaining = 0
        
#         resp_ids = resp_ids[:remaining]
#         resp_mask = resp_mask[:remaining]
        
#         # 构建最终序列
#         final_input_ids = input_ids + resp_ids + [tokenizer.eos_token_id]
#         final_attn_mask = attn_mask + resp_mask + [1]
        
#         # 标签：忽略输入部分（包括system），只计算回答部分
#         final_labels = [-100] * len(input_ids) + resp_ids + [tokenizer.eos_token_id]
        
#         # 填充
#         pad_len = MAX_LENGTH - len(final_input_ids)
#         if pad_len > 0:
#             final_input_ids += [tokenizer.pad_token_id] * pad_len
#             final_attn_mask += [0] * pad_len
#             final_labels += [-100] * pad_len
#         elif pad_len < 0:
#             # 截断到最大长度
#             # final_input_ids = final_input_ids[:MAX_LENGTH]
#             # final_attn_mask = final_attn_mask[:MAX_LENGTH]
#             # final_labels = final_labels[:MAX_LENGTH]
#             print(f"样本 {item['idx']} 超过最大长度，跳过处理")
#             continue  # 如果超过最大长度则跳过该样本
        
#         # 添加到批次
#         batch["input_ids"].append(final_input_ids)
#         batch["attention_mask"].append(final_attn_mask)
#         batch["labels"].append(final_labels)
#         batch["pixel_values"].append(pixel_vals)
#         batch["image_grid_thw"].append(grid_thw)
    
#     return {
#         "input_ids": torch.tensor(batch["input_ids"], dtype=torch.long),
#         "attention_mask": torch.tensor(batch["attention_mask"], dtype=torch.long),
#         "labels": torch.tensor(batch["labels"], dtype=torch.long),
#         "pixel_values": torch.stack(batch["pixel_values"]),
#         "image_grid_thw": torch.stack(batch["image_grid_thw"])
#     }

# # ------------------ 模型和训练函数 ------------------
# def train_model():
#     # 初始化模型和处理器
#     assert torch.cuda.is_available(), "必须使用CUDA设备！"
#     print(f"当前设备：{torch.cuda.get_device_name(0)}，显存：{torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")
    
#     # model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
#     #     model_name,
#     #     torch_dtype=torch.bfloat16,
#     #     device_map=device,
#     #     low_cpu_mem_usage=True,
#     #     # attn_implementation="flash_attention_2",  # 使用FlashAttention加速并减少显存
#     #     use_cache=False,
#     #     local_files_only=True,
#     # )

#     # 换成
#     model = DigitWeightedQwen2_5_VL.from_pretrained(
#         model_name,
#         torch_dtype=torch.bfloat16,
#         device_map=device,
#         low_cpu_mem_usage=True,
#         use_cache=False,
#         local_files_only=True,
#     )
#     # 记得把 tokenizer 传进去，方便找数字 token
#     model.tokenizer = tokenizer
#     model.enable_input_require_grads() 

#     regex_modules = []
#     for i in range(24, 32):          # 后 4 层
#         regex_modules += [
#             f"visual.blocks.{i}.attn.qkv",
#             f"visual.blocks.{i}.attn.proj",
#             f"visual.blocks.{i}.mlp.gate_proj",
#             f"visual.blocks.{i}.mlp.up_proj",
#             f"visual.blocks.{i}.mlp.down_proj",
#         ]
#     # 可选：把 visual.merger 也拉进来
#     regex_modules += [
#         # "visual.merger.ln_q",
#         "visual.merger.mlp.0",
#         "visual.merger.mlp.2",
#     ]


#     # 配置LoRA (参数高效微调)
#     lora_config = LoraConfig(
#         r=16,
#         lora_alpha=32,
#         # target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
#         target_modules=regex_modules,
#         lora_dropout=0.05,
#         bias="none",
#         task_type=TaskType.CAUSAL_LM,
#         inference_mode=False  # 训练时设置为False
#     )

#     model = get_peft_model(model, lora_config)
#     model.config.use_cache = False
#     model.print_trainable_parameters()

#     print("检查可训练参数:")
#     for name, param in model.named_parameters():
#         if param.requires_grad:
#             print(f"可训练参数: {name}")
    
#     # 准备数据集
#     train_dataset = FaceDataset(os.path.join(DATASET_ROOT, "train.json"), processor, MAX_LENGTH)
    
#     # 训练参数
#     training_args = TrainingArguments(
#         output_dir="./model/model_output_weightedloss/output",
#         per_device_train_batch_size=BATCH_SIZE,
#         gradient_accumulation_steps=4,
#         learning_rate=LEARNING_RATE,
#         num_train_epochs=NUM_EPOCHS,
#         dataloader_num_workers=0, 
#         ddp_find_unused_parameters=False,
#         gradient_checkpointing=True,
#         logging_dir='./model/model_output_weightedloss/logs',
#         logging_steps=10,
#         save_steps=500,
#         save_total_limit=2,
#         warmup_ratio=0.03,
#         bf16=True,
#         remove_unused_columns=False,
#         optim="adamw_torch"
#     )
    
#     # 创建Trainer
#     trainer = Trainer(
#         model=model,
#         args=training_args,
#         train_dataset=train_dataset,
#         data_collator=process_func_batch,
#         callbacks=[SwanLabCallback(  # 新增回调
#             project="qwen-vl-face-landmark",
#             experiment_name="v1.0",
#             settings=swanlab.Settings(
#                 logdir="./model/model_output_weightedloss/swanlog",
#             )
#         )]
#     )
#     # trainer = Trainer(
#     #     model=model,
#     #     args=training_args,
#     #     train_dataset=train_dataset,
#     #     data_collator=process_func_batch,
#     #     callbacks=[]
#     # )

#     if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
#         trainer.train(resume_from_checkpoint=True)
#     else:
#         trainer.train()
    
#     # 保存模型
#     model.save_pretrained("./model/model_output_weightedloss/face_landmark_model")
#     processor.save_pretrained("./model/model_output_weightedloss/face_landmark_model")
#     # swanlab.finish() 

# if __name__ == "__main__":
#     train_model()