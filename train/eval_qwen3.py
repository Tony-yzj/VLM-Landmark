import os
import json
import re
import numpy as np
from PIL import Image, ImageDraw
import random
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from qwen_vl_utils import process_vision_info
from scipy.spatial.distance import euclidean
import sys
from datetime import datetime
from process_point import smart_resize, convert_to_qwen25vl_format, get_bounding_box, square_crop, global2patch, patch2global, qwen25vl_to_original_points

# model_path = "./model/model_output"
model_path = "./model/model_output_qwen3"
# model_path = "./model/model_real"
# model_name = "/merged_for_vllm"
# model_name = "/merged_for_vllm"
model_name = "/face_landmark_model"
# model_path = ""
# model_name = "Qwen/Qwen2.5-VL-3B-Instruct"
dataset_path = "./dataset/ibug"

system_prompt = ""
out_size = 512
MAX_NEW_TOKENS = 256
PCA_DIM = 40

random.seed(13)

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
    
#     return prompt_template, dlib_index

# def generate_grounding_prompt_with_index():
#     """
#     随机选择一个语义明确的面部特征点，并生成对应的简单 Prompt。
#     """
#     dlib_index = random.choice(list(FACIAL_LANDMARKS_MAPPING.keys()))
#     selected_landmark = FACIAL_LANDMARKS_MAPPING[dlib_index]

#     # 简化 prompt
#     prompt_template = f"Point to the {selected_landmark} of the human face. Reply only with coordinates x y."
    
#     return prompt_template, dlib_index
def generate_grounding_prompt_with_index():
    """
    随机选择一个语义明确的面部特征点，并生成对应的简单 Prompt。
    """
    dlib_index = random.randint(0, 67)
    # selected_landmark = FACIAL_LANDMARKS_MAPPING[dlib_index]

    # 简化 prompt
    prompt_template = f"Point to the index {dlib_index} of the human face. Reply only with coordinates x y."
    
    return prompt_template, dlib_index

class FaceLandmarkEvaluator:
    def __init__(self, model_path, eval_meta_path, target, device="cuda"):
        self.device = torch.device(device)
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.error_log = []  # 用于记录解析错误
        self.output_buffer = []  # 用于存储所有输出
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map=self.device
        )
        self.target = target
        self.eval_dataset = self._prepare_eval_dataset(eval_meta_path)  
        
    def log(self, message, print_to_console=True):
        """记录消息到缓冲区，并可选择打印到控制台"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        full_message = f"[{timestamp}] {message}"
        self.output_buffer.append(full_message)
        if print_to_console:
            print(full_message)
    
    def save_output(self, file_path):
        """将缓冲区的输出保存到文件"""
        with open(file_path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.output_buffer))
        self.log(f"输出已保存到 {file_path}")
        
    def _prepare_eval_dataset(self, meta_path):
        """准备评估数据集"""
        self.log(f"准备评估数据集: {meta_path}")
        try:
            with open(meta_path, 'r') as f:
                metadata = json.load(f)
            
            dataset = []
            for item in tqdm(metadata, desc="加载数据集", leave=False):
                try:
                    image_path = os.path.join(dataset_path, item["image_path"])
                    image = Image.open(image_path).convert('RGB')
                    try:
                        annotation = np.load(item["landmark_path"], allow_pickle=True).item()
                    except Exception as e:
                        annotation = item["annotation"]
                    
                    landmarks = annotation["landmarks"]
                    # bbox = annotation["box"]

                    # 根据bounding box裁剪人脸区域
                    # 1. 先做正方形 crop（256×256）
                    bbox = get_bounding_box(landmarks)
                    patch, nx1, ny1, scale = square_crop(image, bbox, pad=0.25, out_size=out_size)

                    # 2. 把 68 点全局坐标映射到 patch 坐标
                    landmarks = global2patch(landmarks, nx1, ny1, scale, out_size=out_size)

                    # 3. 后面全用 patch 坐标 & patch 图
                    new_width = new_height = out_size
                    image = patch
                    # FIX IT: resize image if too large(>max prompt length)
                    # if item["width"] >= 1600 or item["height"] >= 1600:
                    #     image = image.resize((int(item["width"]/4), int(item["height"]/4)), Image.BILINEAR)
                    #     landmarks = [
                    #         [int(x/4), int(y/4)] for x, y in landmarks
                    #     ]
                    #     item["width"] = int(item["width"] / 4)
                    #     item["height"] = int(item["height"] / 4)
                    # elif item["width"] >= 800 or item["height"] >= 800:
                    #     image = image.resize((int(item["width"]/2), int(item["height"]/2)), Image.BILINEAR)
                    #     landmarks = [
                    #         [int(x/2), int(y/2)] for x, y in landmarks
                    #     ]
                    #     item["width"] = int(item["width"] / 2)
                    #     item["height"] = int(item["height"] / 2)
                    
                    # annotation["landmarks"] = convert_to_qwen25vl_format(landmarks, new_width, new_height)
                    # new_height, new_width = smart_resize(new_width, new_height)
                    # for i in range(len(landmarks)):
                    #     x, y = landmarks[i]
                    #     x = x / new_width * 1000
                    #     y = y / new_height * 1000
                    #     landmarks[i] = [x, y]
                    
                    annotation["landmarks"] = landmarks

                    user_prompt, target_index = generate_grounding_prompt_with_index()
                    self.target = [target_index]  # 只监督一个点

                    # 在 _prepare_eval_dataset 中使用
                    conversations = [
                        {
                            "role": "system", 
                            "content": system_prompt  # 使用完整的系统提示
                        },
                        {
                            "role": "user", 
                            "content": [
                                {"type": "text", "text": user_prompt},
                                {"type": "image", "image": image}
                            ]
                        }
                    ]
                    
                    try:
                        bbox = annotation["bbox"]
                    except KeyError:
                        bbox = get_bounding_box(annotation["landmarks"])
                    dataset.append({
                        "image": image,
                        "norm_factor": euclidean(annotation["landmarks"][36], annotation["landmarks"][45]),
                        "true_landmarks": [annotation["landmarks"][i] for i in self.target],
                        "bbox": bbox,
                        "width":new_width,
                        "height":new_height,
                        "conversations": conversations,
                        "image_path": image_path  # 保存路径用于错误分析
                    })
                except Exception as e:
                    self.log(f"加载数据错误 {item.get('image_path', '未知')}: {str(e)}")
            
            self.log(f"成功加载 {len(dataset)}/{len(metadata)} 个样本")
            return dataset
        except Exception as e:
            self.log(f"加载评估数据集失败: {str(e)}")
            return []

    # def _parse_model_output(self, output_text, image_path):
    #     """
    #     鲁棒地解析模型输出，提取关键点坐标
        
    #     参数:
    #         output_text: 模型生成的文本输出
    #         image_path: 图像路径（用于错误日志）
            
    #     返回:
    #         list: 解析后的关键点列表 [[x1, y1], [x2, y2], ...] 或 None
    #     """
    #     # 尝试多种策略解析输出
    #     parsing_strategies = [
    #         self._parse_json_output,
    #         self._parse_list_output,
    #         self._parse_coordinate_output,
    #         self._parse_any_number
    #     ]
        
    #     for strategy in parsing_strategies:
    #         try:
    #             landmarks = strategy(output_text)
    #             if landmarks:
    #                 return landmarks
    #         except Exception as e:
    #             # 记录错误但继续尝试其他策略
    #             continue
        
    #     # 所有策略都失败
    #     self.error_log.append({
    #         "image": image_path,
    #         "output": output_text,
    #         "error": "所有解析策略均失败"
    #     })
    #     return None
    def decode_json_points(self, text: str):
        """Parse coordinate points from text format"""
        try:
            # 清理markdown标记
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0]
            
            # 解析JSON
            data = json.loads(text)
            points = []
            labels = []

            for item in data:
                if "point_2d" in item:
                    x, y = item["point_2d"]
                    points.append([x, y])
                    
                    # 获取label，如果没有则使用默认值
                    label = item.get("label", f"point_{len(points)}")
                    labels.append(label)
            
            if points == []:
                landmarks = data.get("landmarks", [])
                if landmarks:
                    for landmark in landmarks:
                        x = landmark.get("x")
                        y = landmark.get("y")
                        index = landmark.get("index")
                        if x is not None and y is not None and index is not None:
                            points.append([x, y])
                            labels.append(f"point_{index}")
            
            return points, labels
            
        except Exception as e:
            print(f"Error: {e}")
            return [], []
    
    def _parse_model_output(self, output_text, image_path):
        """
        解析模型输出，提取单个关键点坐标
        """
        # 首先尝试匹配标准坐标格式 "(x,y)"
        # match = re.search(r'\([\s]*(\d+)[\s]*,[\s]*(\d+)[\s]*\)', output_text)
        # points, labels = self.decode_json_points(output_text)
        # if points and len(points) >= 1:
        #     return points
        points = []
        matches = re.findall(r"\"point_2d\":\s*\[(\d+),\s*(\d+)]", output_text.strip())
        if matches:
            for match in matches:
                try:
                    x = int(match[0])
                    y = int(match[1])
                    points.append([x, y])
                except:
                    pass
            return points
        # 如果没有找到标准格式，尝试匹配数字对
        matches = re.findall(r'\b(\d+)\b', output_text)
        if len(matches) >= 2:
            try:
                x = int(matches[0])
                y = int(matches[1])
                return [[x, y]]
            except:
                pass
        
        # 记录错误
        self.error_log.append({
            "image": image_path,
            "output": output_text,
            "error": "无法解析坐标"
        })
        return None

    def _parse_json_output(self, text):
        """策略1: 解析JSON格式输出"""
        # 使用更鲁棒的正则表达式匹配JSON
        json_match = re.search(r'\{[\s\S]*?\}', text, re.DOTALL)
        if not json_match:
            return None
            
        try:
            json_str = json_match.group(0)
            result = json.loads(json_str)
            
            # 多种可能的键名
            possible_keys = ["landmarks", "points", "keypoints", "coordinates"]
            
            # 尝试从不同结构中提取关键点
            landmarks = []
            if "faces" in result:
                for face in result["faces"]:
                    for key in possible_keys:
                        if key in face:
                            landmarks.extend(face[key])
                            break
            else:
                for key in possible_keys:
                    if key in result:
                        landmarks.extend(result[key])
                        break
            
            # 验证关键点格式
            if landmarks and all(isinstance(pt, list) and len(pt) == 2 for pt in landmarks):
                return landmarks
        except:
            pass
            
        return None

    def _parse_list_output(self, text):
        """策略2: 解析列表格式输出 (如 [[x1,y1], [x2,y2], ...])"""
        # 匹配坐标列表
        matches = re.findall(r'\[[\s]*(\d+\.?\d*)[\s]*,[\s]*(\d+\.?\d*)[\s]*\]', text)
        if matches:
            try:
                landmarks = [[float(x), float(y)] for x, y in matches]
                return landmarks
            except:
                pass
        return None

    def _parse_coordinate_output(self, text):
        """策略3: 解析坐标对输出 (如 (x1,y1), (x2,y2), ...)"""
        # 匹配坐标对
        matches = re.findall(r'\([\s]*(\d+\.?\d*)[\s]*,[\s]*(\d+\.?\d*)[\s]*\)', text)
        if matches:
            try:
                landmarks = [[float(x), float(y)] for x, y in matches]
                return landmarks
            except:
                pass
        return None
    
    def _parse_any_number(self, text):
         # 增强版正则表达式（支持整数、小数、负数、科学计数法）
        number_pattern = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
        
        # 执行正则匹配并验证数量
        matches = re.findall(number_pattern, text)
        
        # 检查数字数量有效性
        if len(matches) == 0 or len(matches) % 2 != 0:
            return None
        
        # 类型转换和配对逻辑
        try:
            # 统一转换为float类型处理科学计数法和整数
            numbers = [float(num) for num in matches]
            
            # 两两分组生成坐标对
            return [[numbers[i], numbers[i+1]] for i in range(0, len(numbers), 2)]
        except:
            return None

    def _calculate_nme(self, pred_landmarks, true_landmarks, base):
        """
        计算归一化平均误差(Normalized Mean Error)
        
        参数:
            pred_landmarks: 预测的关键点 (列表)
            true_landmarks: 真实的关键点 (列表)
            bbox: 人脸边界框 [x_min, y_min, x_max, y_max]
            
        返回:
            float: NME值 或 None (如果无法计算)
        """
        # 检查预测点是否有效
        if not pred_landmarks or len(pred_landmarks) != len(true_landmarks):
            return None
        
        # 计算归一化因子（边界框对角线长度）
        # bbox_width = bbox[2] - bbox[0]
        # bbox_height = bbox[3] - bbox[1]
        # norm_factor = max(1e-6, np.sqrt(bbox_width**2 + bbox_height**2))
        norm_factor = base
        
        # 计算所有关键点的平均欧氏距离
        total_error = 0.0
        valid_points = 0
        
        for pred_pt, true_pt in zip(pred_landmarks, true_landmarks):
            # 检查点是否有效
            if isinstance(pred_pt, (list, tuple)) and len(pred_pt) == 2:
                try:
                    total_error += euclidean(pred_pt, true_pt)
                    valid_points += 1
                except:
                    continue
        
        # 检查是否有有效点
        if valid_points == 0:
            return None
            
        return total_error / (valid_points * norm_factor)

    def _detect_landmark_count(self, output_text):
        """
        从输出文本中检测关键点数量
        
        参数:
            output_text: 模型生成的文本
            
        返回:
            int: 检测到的关键点数量 (如果无法检测则返回-1)
        """
        # 尝试匹配数字
        count_matches = re.findall(r'\b(\d+)\s*(?:keypoints|landmarks|points)\b', output_text, re.IGNORECASE)
        if count_matches:
            try:
                return int(count_matches[-1])  # 取最后提到的数量
            except:
                pass
                
        # 尝试匹配列表结构
        list_matches = re.findall(r'(\[.*?\])', output_text)
        if list_matches:
            try:
                # 尝试解析最后一个列表
                last_list = json.loads(list_matches[-1])
                if isinstance(last_list, list):
                    return len(last_list)
            except:
                pass
                
        return -1

    def evaluate(self, temperature=0.1, max_new_tokens=MAX_NEW_TOKENS, save_errors=False, output_dir="./eval_results"):
        """
        评估模型性能
        
        参数:
            temperature: 生成温度
            max_new_tokens: 最大生成token数
            save_errors: 是否保存解析错误的样本
            output_dir: 输出目录
            
        返回:
            dict: 包含各种评估指标的字典
        """
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = os.path.join(output_dir, f"eval_log_{timestamp}.txt")
        
        # 开始评估
        self.log(f"\n{'='*50}")
        self.log("开始评估面部关键点检测模型")
        self.log(f"模型路径: {self.model.name_or_path}")
        self.log(f"评估数据集: {len(self.eval_dataset)} 个样本")
        self.log(f"参数: temperature={temperature}, max_new_tokens={max_new_tokens}")
        self.log(f"输出目录: {output_dir}")
        self.log(f"{'='*50}\n")
        
        self.model.eval()
        all_nme = []
        detection_success = 0
        complete_detection = 0
        partial_detection = 0
        no_detection = 0
        count_stats = {"correct": 0, "over": 0, "under": 0, "zero": 0}  # 关键点数量统计
        
        # 详细结果记录
        detailed_results = []
        
        for idx, item in enumerate(tqdm(self.eval_dataset, desc="评估进度")):
            
            sample_result = {
                "image_path": item["image_path"],
                "status": "pending",
                "predicted_landmarks": None,
                "true_landmarks": item["true_landmarks"],
                # "bbox": item["bbox"],
                "nme": None,
                "detected_count": 0,
                "expected_count": len(item["true_landmarks"]),
                "output_text": None,
                "error": None
            }

            text = self.processor.apply_chat_template(
                item["conversations"],
                tokenize=False,
                add_generation_prompt=True
            )
            image_inputs, __ = process_vision_info(item["conversations"])

            try:
                # 准备模型输入
                inputs = self.processor(
                    text=[text],
                    images=image_inputs,
                    return_tensors="pt",
                ).to(self.device)
                
                # 模型生成
                with torch.no_grad():
                    outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens
                    )
                
                generated_ids_trimmed = [
                    out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, outputs)
                ]
                output_text = self.processor.batch_decode(
                    generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
                # 解码输出文本
                # output_text = self.processor.decode(
                #     outputs[0], 
                #     skip_special_tokens=True
                # )
                sample_result["output_text"] = output_text[0]
                image = item["image"]
                # image = image.resize((item["width"], item["height"]), Image.BILINEAR)
                draw = ImageDraw.Draw(image)
                # _, nx1, ny1, scale = square_crop(image, item["bbox"], pad=0.25, out_size=256)
                
                # 解析关键点
                pred_landmarks = self._parse_model_output(output_text[0], item["image_path"])
                # pred_landmarks = qwen25vl_to_original_points(pred_landmarks, item["width"], item["height"])
                for i in range(len(pred_landmarks)):
                    pred_landmarks[i][0] = int(pred_landmarks[i][0] / 1000 * item["width"])
                    pred_landmarks[i][1] = int(pred_landmarks[i][1] / 1000 *  item["height"])

                # pred_landmarks = patch2global(pred_landmarks, nx1, ny1, scale)
                sample_result["predicted_landmarks"] = pred_landmarks
                
                
                if pred_landmarks is None:
                    # 无法解析任何关键点
                    sample_result["status"] = "parse_failed"
                    sample_result["error"] = "无法解析关键点"
                    count_stats["zero"] += 1
                    nme = None
                else:
                    # 检测输出中的关键点数量
                    detected_count = len(pred_landmarks)
                    sample_result["detected_count"] = detected_count
                    
                    # 统计关键点数量准确性
                    expected_count = len(item["true_landmarks"])
                    if detected_count == expected_count:
                        count_stats["correct"] += 1
                    elif detected_count > expected_count:
                        count_stats["over"] += 1
                    else:
                        count_stats["under"] += 1
                    
                    if len(pred_landmarks) < len(item["true_landmarks"]):
                        # 部分关键点检测
                        sample_result["status"] = "partial"
                        nme = self._calculate_nme(
                            pred_landmarks,
                            item["true_landmarks"][:len(pred_landmarks)],
                            item["norm_factor"]
                        )
                    else:
                        # 完整关键点检测
                        sample_result["status"] = "complete"
                        nme = self._calculate_nme(
                            pred_landmarks,
                            item["true_landmarks"],
                            item["norm_factor"]
                        )

                    for point in pred_landmarks:
                        draw.ellipse(
                            xy=(point[0]-2, point[1]-2, point[0]+2, point[1]+2),
                            fill="red", outline="red"
                        )
                    for point in item["true_landmarks"]:
                        draw.ellipse(
                            xy=(point[0]-2, point[1]-2, point[0]+2, point[1]+2),
                            fill="blue", outline="blue"
                        )
                    # 保存绘制后的图像
                    output_image_path = os.path.join(output_dir, "image/")
                    os.makedirs(os.path.dirname(output_image_path), exist_ok=True)
                    image.save(os.path.join(output_image_path, f"eval_{idx}.png"))
                    # self.log(f"评估样本 {idx+1}/{len(self.eval_dataset)}: 成功检测 {detected_count} 个关键点")
                    
                    sample_result["nme"] = nme
                    
                    if nme is not None:
                        all_nme.append(nme)
                        if nme < 0.08:
                            detection_success += 1
            except Exception as e:
                # 处理生成过程中的异常
                error_msg = f"评估错误: {str(e)}"
                sample_result["status"] = "error"
                sample_result["error"] = error_msg
                self.error_log.append({
                    "image": item.get("image_path", "unknown"),
                    "error": error_msg
                })
                nme = None
            
            detailed_results.append(sample_result)
        
        # 计算统计数据
        total_samples = len(self.eval_dataset)
        valid_nme_samples = len(all_nme)
        
        # 保存详细结果
        detailed_file = os.path.join(output_dir, f"detailed_results_{timestamp}.json")
        with open(detailed_file, "w") as f:
            json.dump(detailed_results, f, indent=2)
        self.log(f"详细评估结果已保存到 {detailed_file}")
        
        # 保存错误日志
        if save_errors and self.error_log:
            error_file = os.path.join(output_dir, f"evaluation_errors_{timestamp}.json")
            with open(error_file, "w") as f:
                json.dump(self.error_log, f, indent=2)
            self.log(f"保存 {len(self.error_log)} 个错误到 {error_file}")
        
        # 准备结果摘要
        results = {
            "evaluation_time": timestamp,
            "model_path": self.model.name_or_path,
            "num_samples": total_samples,
            "valid_nme_samples": valid_nme_samples,
            "complete_detection_rate": count_stats["correct"] / total_samples if total_samples > 0 else 0,
            "over_detection_rate": count_stats["over"] / total_samples if total_samples > 0 else 0,
            "partial_detection_rate": count_stats["under"] / total_samples if total_samples > 0 else 0,
            "no_detection_rate": count_stats["zero"] / total_samples if total_samples > 0 else 0,
            "mean_nme": np.mean(all_nme) if all_nme else float('nan'),
            "median_nme": np.median(all_nme) if all_nme else float('nan'),
            "success_rate": detection_success / total_samples if total_samples > 0 else 0,
            "nme_distribution": self._calculate_nme_distribution(all_nme),
            "detected_count_stats": {
                "correct_count": count_stats["correct"] / total_samples if total_samples > 0 else 0,
                "over_count": count_stats["over"] / total_samples if total_samples > 0 else 0,
                "under_count": count_stats["under"] / total_samples if total_samples > 0 else 0,
                "zero_count": count_stats["zero"] / total_samples if total_samples > 0 else 0
            },
            "output_files": {
                "log_file": log_file,
                "detailed_results": detailed_file,
                "error_log": error_file if save_errors and self.error_log else None
            }
        }
        
        # 保存结果摘要
        summary_file = os.path.join(output_dir, f"summary_{timestamp}.json")
        with open(summary_file, "w") as f:
            json.dump(results, f, indent=2)
        self.log(f"评估摘要已保存到 {summary_file}")
        
        # 打印结果摘要
        self.print_summary(results)
        
        # 保存所有输出到日志文件
        self.save_output(log_file)
        
        return results
    
    def _calculate_nme_distribution(self, nme_values):
        """计算NME分布"""
        if not nme_values:
            return {
                "<5%": 0,
                "5-8%": 0,
                "8-10%": 0,
                ">10%": 0
            }
        
        nme_arr = np.array(nme_values)
        return {
            "<5%": np.mean(nme_arr < 0.05),
            "5-8%": np.mean((nme_arr >= 0.05) & (nme_arr < 0.08)),
            "8-10%": np.mean((nme_arr >= 0.08) & (nme_arr < 0.10)),
            ">10%": np.mean(nme_arr >= 0.10)
        }
    
    def _analyze_detected_counts(self, total_samples):
        """分析检测到的关键点数量统计"""
        # 在实际实现中，需要在评估循环中记录检测数量
        # 这里返回占位符
        return {
            "correct_count": 0.75,  # 正确数量的比例
            "over_count": 0.15,     # 过多关键点的比例
            "under_count": 0.10     # 过少关键点的比例
        }
    
    def print_summary(self, results):
        """打印评估摘要"""
        self.log("\n" + "="*50)
        self.log("面部关键点检测评估摘要")
        self.log("="*50)
        self.log(f"评估时间: {results['evaluation_time']}")
        self.log(f"模型: {results['model_path']}")
        self.log(f"评估样本数: {results['num_samples']}")
        self.log(f"有效NME计算样本数: {results['valid_nme_samples']}")
        
        self.log("\n检测完整性:")
        self.log(f"  完整检测: {results['complete_detection_rate']*100:.1f}%")
        self.log(f"  过多检测: {results['over_detection_rate']*100:.1f}%")
        self.log(f"  部分检测: {results['partial_detection_rate']*100:.1f}%")
        self.log(f"  未检测:   {results['no_detection_rate']*100:.1f}%")
        
        self.log(f"\n检测成功率 (NME<8%): {results['success_rate']*100:.1f}%")
        self.log(f"平均NME: {results['mean_nme']*100:.2f}%")
        self.log(f"中位数NME: {results['median_nme']*100:.2f}%")
        
        self.log("\nNME分布:")
        dist = results['nme_distribution']
        self.log(f"  <5%:    {dist['<5%']*100:.1f}%")
        self.log(f"  5-8%:   {dist['5-8%']*100:.1f}%")
        self.log(f"  8-10%:  {dist['8-10%']*100:.1f}%")
        self.log(f"  >10%:   {dist['>10%']*100:.1f}%")
        
        # self.log("\n关键点数量准确性:")
        # counts = results['detected_count_stats']
        # self.log(f"  正确数量: {counts['correct_count']*100:.1f}%")
        # self.log(f"  过多:    {counts['over_count']*100:.1f}%")
        # self.log(f"  过少:    {counts['under_count']*100:.1f}%")
        
        if results['output_files']['error_log']:
            self.log(f"\n遇到 {len(self.error_log)} 个错误，详细信息在 {results['output_files']['error_log']}")
        
        self.log("\n输出文件:")
        self.log(f"  完整日志: {results['output_files']['log_file']}")
        self.log(f"  详细结果: {results['output_files']['detailed_results']}")

def eval():
    # 创建唯一输出目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = model_path + f"/eval/eval_{timestamp}"
    
    evaluator = FaceLandmarkEvaluator(
        model_path=model_path + model_name,
        eval_meta_path="./face_eval/eval.json",
        target=[48, 54]
    )
    
    # 运行评估
    results = evaluator.evaluate(
        temperature=0.1,
        max_new_tokens=256,
        save_errors=True,
        output_dir=output_dir
    )
    
    # 打印最终结果路径
    print(f"\n评估完成！所有结果保存在: {output_dir}")

def real_eval():
    # 创建唯一输出目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if model_path != "":
        output_dir = model_path + f"/real_eval/eval_{timestamp}"
    else:
        #创建官方模型的评估文件夹
        os.mkdir("./model/qwen2_5_official")
        output_dir = "./model/qwen2_5_official"
    
    evaluator = FaceLandmarkEvaluator(
        model_path=model_path + model_name,
        eval_meta_path=os.path.join(dataset_path, "eval.json"),
        target=[48]
    )
    
    # 运行评估
    results = evaluator.evaluate(
        temperature=0.1,
        max_new_tokens=256,
        save_errors=True,
        output_dir=output_dir
    )
    
    # 打印最终结果路径
    print(f"\n评估完成！所有结果保存在: {output_dir}")

if __name__ == "__main__":
    real_eval()
    # eval()