# import os
# import json
# import re
# import numpy as np
# from PIL import Image, ImageDraw
# import torch
# from torch.utils.data import Dataset
# from tqdm import tqdm
# from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
# from qwen_vl_utils import process_vision_info
# from scipy.spatial.distance import euclidean
# import sys
# from datetime import datetime
# from process_point import smart_resize, convert_to_qwen25vl_format, get_bounding_box

# # 获取项目根目录
# project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# model_path = os.path.join(project_root, "model", "model_output", "face_landmark_model_improved")

# class ImprovedFaceLandmarkEvaluator:
#     """改进的评估器，针对坐标感知训练进行优化"""
#     def __init__(self, model_path, eval_meta_path, target, device="cuda"):
#         self.device = torch.device(device)
#         self.processor = AutoProcessor.from_pretrained(model_path)
#         self.error_log = []
#         self.output_buffer = []
#         self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
#             model_path,
#             torch_dtype=torch.bfloat16,
#             device_map=self.device
#         )
#         self.target = target
#         self.eval_dataset = self._prepare_eval_dataset(eval_meta_path)
        
#         # 坐标提取的正则表达式
#         self.coordinate_pattern = r'\(\s*(\d+)\s*,\s*(\d+)\s*\)'
        
#     def log(self, message, print_to_console=True):
#         """记录消息到缓冲区，并可选择打印到控制台"""
#         timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
#         full_message = f"[{timestamp}] {message}"
#         self.output_buffer.append(full_message)
#         if print_to_console:
#             print(full_message)
    
#     def save_output(self, file_path):
#         """将缓冲区的输出保存到文件"""
#         with open(file_path, "w", encoding="utf-8") as f:
#             f.write("\n".join(self.output_buffer))
#         self.log(f"输出已保存到 {file_path}")
        
#     def _prepare_eval_dataset(self, meta_path):
#         """准备评估数据集"""
#         self.log(f"准备评估数据集: {meta_path}")
#         try:
#             with open(meta_path, 'r') as f:
#                 metadata = json.load(f)
            
#             dataset = []
#             for item in tqdm(metadata, desc="加载数据集", leave=False):
#                 try:
#                     image = Image.open(item["image_path"]).convert('RGB')
#                     try:
#                         annotation = np.load(item["landmark_path"], allow_pickle=True).item()
#                     except Exception as e:
#                         annotation = item["annotation"]
                    
#                     landmarks = annotation["landmarks"]
                    
#                     # 调整图像大小
#                     if item["width"] >= 1600 or item["height"] >= 1600:
#                         image = image.resize((int(item["width"]/4), int(item["height"]/4)), Image.BILINEAR)
#                         landmarks = [[int(x/4), int(y/4)] for x, y in landmarks]
#                         item["width"] = int(item["width"] / 4)
#                         item["height"] = int(item["height"] / 4)
#                     elif item["width"] >= 800 or item["height"] >= 800:
#                         image = image.resize((int(item["width"]/2), int(item["height"]/2)), Image.BILINEAR)
#                         landmarks = [[int(x/2), int(y/2)] for x, y in landmarks]
#                         item["width"] = int(item["width"] / 2)
#                         item["height"] = int(item["height"] / 2)
                    
#                     annotation["landmarks"] = convert_to_qwen25vl_format(landmarks, item["height"], item["width"])
#                     new_height, new_width = smart_resize(item["height"], item["width"])

#                     # 改进的对话提示 - 更严格地要求坐标格式
#                     conversations = [
#                         {
#                             "role": "system",
#                             "content": "You are a facial landmark detection specialist. You must respond ONLY with coordinates in the exact format \"(x,y)\" where x and y are integers. Do not include any additional text or explanation."
#                         },
#                         {
#                             "role": "user",
#                             "content": [
#                                 {"type": "text", "text": "Detect the left mouth corner position and respond ONLY with coordinates in format \"(x,y)\"."},
#                                 {"type": "image", "image": image}
#                             ]
#                         }
#                     ]
                    
#                     try:
#                         bbox = annotation["bbox"]
#                     except KeyError:
#                         bbox = get_bounding_box(annotation["landmarks"])
                    
#                     # 提取目标坐标
#                     target_coordinate = (annotation["landmarks"][48][0], annotation["landmarks"][48][1])
                    
#                     dataset.append({
#                         "image": image,
#                         "norm_factor": euclidean(annotation["landmarks"][36], annotation["landmarks"][45]),
#                         "true_landmarks": [annotation["landmarks"][i] for i in self.target],
#                         "target_coordinate": target_coordinate,  # 添加坐标目标
#                         "bbox": bbox,
#                         "width": new_width,
#                         "height": new_height,
#                         "conversations": conversations,
#                         "image_path": item["image_path"]
#                     })
#                 except Exception as e:
#                     self.log(f"加载数据错误 {item.get('image_path', '未知')}: {str(e)}")
            
#             self.log(f"成功加载 {len(dataset)}/{len(metadata)} 个样本")
#             return dataset
#         except Exception as e:
#             self.log(f"加载评估数据集失败: {str(e)}")
#             return []

#     def _extract_coordinates_strict(self, output_text: str) -> list:
#         """严格提取坐标 - 只接受标准格式"""
#         matches = re.findall(self.coordinate_pattern, output_text)
#         coordinates = []
#         for match in matches:
#             try:
#                 x, y = int(match[0]), int(match[1])
#                 # 验证坐标合理性
#                 if 0 <= x <= 1000 and 0 <= y <= 1000:  # 合理的图像坐标范围
#                     coordinates.append([x, y])
#             except ValueError:
#                 continue
#         return coordinates

#     def _parse_model_output_improved(self, output_text: str, image_path: str) -> list:
#         """改进的模型输出解析"""
#         # 首先尝试严格提取坐标
#         coordinates = self._extract_coordinates_strict(output_text)
        
#         if coordinates:
#             return coordinates
        
#         # 如果严格提取失败，记录错误
#         self.error_log.append({
#             "image": image_path,
#             "output": output_text,
#             "error": "无法提取标准坐标格式"
#         })
        
#         # 尝试备用解析方法
#         return self._fallback_parse_output(output_text, image_path)
    
#     def _fallback_parse_output(self, output_text: str, image_path: str) -> list:
#         """备用解析方法"""
#         # 尝试提取任何数字对
#         number_pattern = r'(\d+)\D+(\d+)'
#         matches = re.findall(number_pattern, output_text)
        
#         coordinates = []
#         for match in matches:
#             try:
#                 x, y = int(match[0]), int(match[1])
#                 if 0 <= x <= 1000 and 0 <= y <= 1000:
#                     coordinates.append([x, y])
#             except ValueError:
#                 continue
        
#         return coordinates if coordinates else None

#     def _calculate_nme_improved(self, pred_landmarks: list, true_landmarks: list, base: float) -> float:
#         """改进的NME计算"""
#         if not pred_landmarks or len(pred_landmarks) != len(true_landmarks):
#             return None
        
#         if not pred_landmarks or not true_landmarks:
#             return None
        
#         # 计算坐标误差
#         total_error = 0.0
#         valid_points = 0
        
#         for pred_pt, true_pt in zip(pred_landmarks, true_landmarks):
#             if isinstance(pred_pt, (list, tuple)) and len(pred_pt) == 2:
#                 try:
#                     # 计算欧氏距离
#                     error = euclidean(pred_pt, true_pt)
#                     total_error += error
#                     valid_points += 1
#                 except:
#                     continue
        
#         if valid_points == 0:
#             return None
            
#         # 归一化平均误差
#         nme = total_error / (valid_points * base)
#         return nme

#     def evaluate_improved(self, temperature=0.1, max_new_tokens=50, save_errors=False, output_dir="./eval_results"):
#         """改进的评估函数"""
#         os.makedirs(output_dir, exist_ok=True)
#         timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#         log_file = os.path.join(output_dir, f"eval_log_{timestamp}.txt")
        
#         self.log(f"\n{'='*60}")
#         self.log("开始评估改进的面部关键点检测模型")
#         self.log(f"模型路径: {self.model.name_or_path}")
#         self.log(f"评估数据集: {len(self.eval_dataset)} 个样本")
#         self.log(f"参数: temperature={temperature}, max_new_tokens={max_new_tokens}")
#         self.log(f"输出目录: {output_dir}")
#         self.log(f"{'='*60}\n")
        
#         self.model.eval()
#         all_nme = []
#         detection_success = 0
#         format_correct = 0  # 格式正确率
#         coordinate_valid = 0  # 坐标有效性
        
#         detailed_results = []
        
#         for idx, item in enumerate(tqdm(self.eval_dataset, desc="评估进度")):
#             sample_result = {
#                 "image_path": item["image_path"],
#                 "status": "pending",
#                 "predicted_landmarks": None,
#                 "true_landmarks": item["true_landmarks"],
#                 "true_coordinate": item["target_coordinate"],
#                 "nme": None,
#                 "format_correct": False,
#                 "coordinate_valid": False,
#                 "output_text": None,
#                 "error": None
#             }

#             text = self.processor.apply_chat_template(
#                 item["conversations"],
#                 tokenize=False,
#                 add_generation_prompt=False
#             )
            
#             image_inputs, __ = process_vision_info(item["conversations"])

#             try:
#                 # 准备模型输入
#                 inputs = self.processor(
#                     text=[text],
#                     images=image_inputs,
#                     return_tensors="pt",
#                     padding="max_length",
#                     max_length=1024,
#                     truncation=True
#                 ).to(self.device)
                
#                 # 模型生成 - 使用更严格的参数
#                 with torch.no_grad():
#                     outputs = self.model.generate(
#                         **inputs,
#                         max_new_tokens=max_new_tokens,
#                         temperature=temperature,
#                         do_sample=True,
#                         pad_token_id=self.processor.tokenizer.pad_token_id,
#                         eos_token_id=self.processor.tokenizer.eos_token_id,
#                         repetition_penalty=1.1,  # 减少重复
#                         length_penalty=0.8  # 鼓励更短的输出
#                     )
                
#                 generated_ids_trimmed = [
#                     out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, outputs)
#                 ]
#                 output_text = self.processor.batch_decode(
#                     generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
#                 )[0]
                
#                 sample_result["output_text"] = output_text
                
#                 # 改进的坐标提取
#                 pred_landmarks = self._parse_model_output_improved(output_text, item["image_path"])
#                 sample_result["predicted_landmarks"] = pred_landmarks
                
#                 # 检查格式正确性
#                 format_matches = re.findall(self.coordinate_pattern, output_text)
#                 sample_result["format_correct"] = len(format_matches) > 0
#                 if sample_result["format_correct"]:
#                     format_correct += 1
                
#                 # 检查坐标有效性
#                 if pred_landmarks and len(pred_landmarks) > 0:
#                     pred_coord = pred_landmarks[0]
#                     true_coord = item["target_coordinate"]
                    
#                     # 检查坐标是否在合理范围内
#                     if (0 <= pred_coord[0] <= item["width"] and 
#                         0 <= pred_coord[1] <= item["height"]):
#                         sample_result["coordinate_valid"] = True
#                         coordinate_valid += 1
                    
#                     image = Image.open(item["image_path"])
#                     image = image.resize((item["width"], item["height"]), Image.BILINEAR)
#                     draw = ImageDraw.Draw(image)
                    
#                     for point in pred_landmarks:
#                         draw.ellipse(
#                             xy=(point[0]-2, point[1]-2, point[0]+2, point[1]+2),
#                             fill="red", outline="red"
#                         )
#                     for point in item["true_landmarks"]:
#                         draw.ellipse(
#                             xy=(point[0]-2, point[1]-2, point[0]+2, point[1]+2),
#                             fill="blue", outline="blue"
#                         )
#                     # 保存绘制后的图像
#                     output_image_path = os.path.join(output_dir, "image/")
#                     os.makedirs(os.path.dirname(output_image_path), exist_ok=True)
#                     image.save(os.path.join(output_image_path, f"eval_{idx}.png"))

#                     # 计算NME
#                     nme = self._calculate_nme_improved([pred_coord], [true_coord], item["norm_factor"])
#                     sample_result["nme"] = nme
                    
#                     if nme is not None:
#                         all_nme.append(nme)
#                         if nme < 0.08:  # 8% threshold
#                             detection_success += 1
#                             sample_result["status"] = "success"
#                         else:
#                             sample_result["status"] = "high_error"
#                     else:
#                         sample_result["status"] = "calc_failed"
#                 else:
#                     sample_result["status"] = "no_coordinates"
#                     sample_result["error"] = "未能提取有效坐标"
                    
#             except Exception as e:
#                 error_msg = f"评估错误: {str(e)}"
#                 sample_result["status"] = "error"
#                 sample_result["error"] = error_msg
#                 self.error_log.append({
#                     "image": item.get("image_path", "unknown"),
#                     "error": error_msg
#                 })
            
#             detailed_results.append(sample_result)
        
#         # 计算统计数据
#         total_samples = len(self.eval_dataset)
#         valid_nme_samples = len(all_nme)
        
#         # 保存详细结果
#         detailed_file = os.path.join(output_dir, f"detailed_results_{timestamp}.json")
#         with open(detailed_file, "w") as f:
#             json.dump(detailed_results, f, indent=2)
#         self.log(f"详细评估结果已保存到 {detailed_file}")
        
#         # 准备结果摘要
#         results = {
#             "evaluation_time": timestamp,
#             "model_path": self.model.name_or_path,
#             "num_samples": total_samples,
#             "valid_nme_samples": valid_nme_samples,
#             "format_correct_rate": format_correct / total_samples if total_samples > 0 else 0,
#             "coordinate_valid_rate": coordinate_valid / total_samples if total_samples > 0 else 0,
#             "mean_nme": np.mean(all_nme) if all_nme else float('nan'),
#             "median_nme": np.median(all_nme) if all_nme else float('nan'),
#             "success_rate": detection_success / total_samples if total_samples > 0 else 0,
#             "nme_distribution": self._calculate_nme_distribution(all_nme),
#             "output_files": {
#                 "log_file": log_file,
#                 "detailed_results": detailed_file,
#                 "error_log": os.path.join(output_dir, f"evaluation_errors_{timestamp}.json") if save_errors and self.error_log else None
#             }
#         }
        
#         # 保存错误日志
#         if save_errors and self.error_log:
#             error_file = os.path.join(output_dir, f"evaluation_errors_{timestamp}.json")
#             with open(error_file, "w") as f:
#                 json.dump(self.error_log, f, indent=2)
#             self.log(f"保存 {len(self.error_log)} 个错误到 {error_file}")
        
#         # 保存结果摘要
#         summary_file = os.path.join(output_dir, f"summary_{timestamp}.json")
#         with open(summary_file, "w") as f:
#             json.dump(results, f, indent=2)
#         self.log(f"评估摘要已保存到 {summary_file}")
        
#         # 打印结果摘要
#         self.print_improved_summary(results)
        
#         # 保存所有输出到日志文件
#         self.save_output(log_file)
        
#         return results
    
#     def _calculate_nme_distribution(self, nme_values):
#         """计算NME分布"""
#         if not nme_values:
#             return {
#                 "<3%": 0,
#                 "3-5%": 0,
#                 "5-8%": 0,
#                 "8-10%": 0,
#                 ">10%": 0
#             }
        
#         nme_arr = np.array(nme_values)
#         return {
#             "<3%": np.mean(nme_arr < 0.03),
#             "3-5%": np.mean((nme_arr >= 0.03) & (nme_arr < 0.05)),
#             "5-8%": np.mean((nme_arr >= 0.05) & (nme_arr < 0.08)),
#             "8-10%": np.mean((nme_arr >= 0.08) & (nme_arr < 0.10)),
#             ">10%": np.mean(nme_arr >= 0.10)
#         }
    
#     def print_improved_summary(self, results):
#         """打印改进的评估摘要"""
#         self.log("\n" + "="*60)
#         self.log("改进的面部关键点检测评估摘要")
#         self.log("="*60)
#         self.log(f"评估时间: {results['evaluation_time']}")
#         self.log(f"模型: {results['model_path']}")
#         self.log(f"评估样本数: {results['num_samples']}")
#         self.log(f"有效NME计算样本数: {results['valid_nme_samples']}")
        
#         self.log("\n格式与坐标质量:")
#         self.log(f"  格式正确率: {results['format_correct_rate']*100:.1f}%")
#         self.log(f"  坐标有效性: {results['coordinate_valid_rate']*100:.1f}%")
        
#         self.log(f"\n检测成功率 (NME<8%): {results['success_rate']*100:.1f}%")
#         self.log(f"平均NME: {results['mean_nme']*100:.2f}%")
#         self.log(f"中位数NME: {results['median_nme']*100:.2f}%")
        
#         self.log("\nNME分布:")
#         dist = results['nme_distribution']
#         self.log(f"  <3%:    {dist['<3%']*100:.1f}%")
#         self.log(f"  3-5%:   {dist['3-5%']*100:.1f}%")
#         self.log(f"  5-8%:   {dist['5-8%']*100:.1f}%")
#         self.log(f"  8-10%:  {dist['8-10%']*100:.1f}%")
#         self.log(f"  >10%:   {dist['>10%']*100:.1f}%")
        
#         if results['output_files']['error_log']:
#             self.log(f"\n遇到 {len(self.error_log)} 个错误，详细信息在 {results['output_files']['error_log']}")
        
#         self.log("\n输出文件:")
#         self.log(f"  完整日志: {results['output_files']['log_file']}")
#         self.log(f"  详细结果: {results['output_files']['detailed_results']}")

# def eval_improved():
#     """运行改进的评估"""
#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#     output_dir = os.path.join(project_root, "model", "model_output", "eval_improved", f"eval_{timestamp}")
    
#     evaluator = ImprovedFaceLandmarkEvaluator(
#         model_path=model_path,
#         eval_meta_path=os.path.join(project_root, "dataset", "ibug", "eval.json"),
#         target=[48]  # 左嘴角
#     )
    
#     # 运行评估
#     results = evaluator.evaluate_improved(
#         temperature=0.1,
#         max_new_tokens=20,  # 更短的输出限制
#         save_errors=True,
#         output_dir=output_dir
#     )
    
#     print(f"\n改进评估完成！所有结果保存在: {output_dir}")
#     return results

# if __name__ == "__main__":
#     eval_improved()

import os
import io
import base64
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
from openai import OpenAI
from datetime import datetime
from process_point import smart_resize, convert_to_qwen25vl_format, get_bounding_box, square_crop, global2patch, patch2global, qwen25vl_to_original_points

model_path = "./model/model_output"
# model_path = "./model/model_real"
# model_name = "/merged_for_vllm"
model_name = "/face_landmark_model"
model_path = ""
model_name = "Qwen/Qwen3-VL-4B-Instruct"

system_prompt = ""

# user_prompt = "You must ONLY detect the point coordinate of left mouth corner of the human face, and give me the exact coordinate with ONLY 2 INTEGERS"
user_prompt = "point to left mouth corner of the human face, output the coordinates in JSON format."

random.seed(13)

# Dlib 68 特征点中语义最明确的关键点映射
# 格式: {Dlib_Index: "Semantic_Label"}
FACIAL_LANDMARKS_MAPPING = {
    8: "Chin Tip",                    
    17: "Right Eyebrow Inner End",      
    21: "Right Eyebrow Outer End",      
    22: "Left Eyebrow Inner End",     
    26: "Left Eyebrow Outer End",     
    27: "Top of Nose Bridge",          
    33: "Nose Tip",                    
    36: "Right Eye Outer Corner",       
    39: "Right Eye Inner Corner",       
    42: "Left Eye Inner Corner",      
    45: "Left Eye Outer Corner",      
    48: "Right Mouth Corner",           
    51: "Upper Lip Center",            
    54: "Left Mouth Corner",          
    57: "Lower Lip Center",            
}

## Use an API-based approach to inference. Apply API key here: https://bailian.console.alibabacloud.com/?apiKey=1
os.environ["DASHSCOPE_API_KEY"] = "sk-65a5ccf6f09049ad977505ff85fd0f83"

DASHSCOPE_API_KEY = os.environ.get('DASHSCOPE_API_KEY', 'empty')

CALL_URL = 'https://dashscope-intl.aliyuncs.com/compatible-mode/v1'
HEADERS = {
    'Content-Type': 'application/json',
    "Authorization": f"Bearer {DASHSCOPE_API_KEY}"
}

def pil_to_base64(pil_img):
    # Create a byte buffer
    buffered = io.BytesIO()
    # Save the Pillow image to the buffer in JPEG format
    # Use format='PNG' if the original image was PNG, but JPEG is generally fine.
    pil_img.save(buffered, format="JPEG") 
    # Get the bytes and encode them to Base64
    img_byte = base64.b64encode(buffered.getvalue())
    # Decode to string and return
    return img_byte.decode('utf-8')

def inference_with_openai_api(image, user_prompt, min_pixels=64 * 32 * 32, max_pixels=9800* 32 * 32):
    import base64
    import os
    # if os.path.exists(img_url):
    #     with open(img_url, "rb") as image_file:
    #         base64_image = base64.b64encode(image_file.read()).decode("utf-8")
    # elif img_url.startswith("http://") or img_url.startswith("https://"):
    #     response = requests.get(img_url)
    #     response.raise_for_status()
    #     base64_image = base64.b64encode(response.content).decode("utf-8")
    # else:
    #     raise ValueError("Invalid image URL")
    
    # if os.path.exists(sample["image"]):
    #     with open(sample["image"], "rb") as image_file:
    #         base64_image2 = base64.b64encode(image_file.read()).decode("utf-8")
    # elif sample["image"].startswith("http://") or sample["image"].startswith("https://"):
    #     response = requests.get(sample["image"])
    #     response.raise_for_status()
    #     base64_image2 = base64.b64encode(response.content).decode("utf-8")
    # else:
    #     raise ValueError("Invalid image URL")

    # 1. Convert the PIL object to a Base64 string
    base64_image = pil_to_base64(image)

    client = OpenAI(
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
    )

    messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": [
                # {
                #     "type": "image_url",
                #     "image_url": {
                #         "url": f"data:image/jpeg;base64,{base64_image2}"
                #     },
                #     "min_pixels": min_pixels,
                #     "max_pixels": max_pixels
                # },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{base64_image}"
                    },
                    "min_pixels": min_pixels,
                    "max_pixels": max_pixels
                },
                {"type": "text", "text": user_prompt},
            ],
        }
    ]
    completion = client.chat.completions.create(
        model="qwen3-vl-235b-a22b-instruct",  # 可按需更换模型名称。模型列表：https://help.aliyun.com/zh/model-studio/models
        messages=messages,
    )
    return completion.choices[0].message.content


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
    #     f"Point to the **{selected_landmark}** of the human face, "
    #     "and output the coordinates in JSON format."
    # )
    prompt_template = (
        f"Point to the **{selected_landmark}** of the human face. "
        "Use the viewer's perspective for 'left' and 'right', not the human face itself. "
        "You must reply **only** with the exact JSON format below, no extra keys, no explanation:\n"
        '```json\n[{"point_2d": [x, y]}]\n```'
    )
    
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
                    image = Image.open(item["image_path"]).convert('RGB')
                    try:
                        annotation = np.load(item["landmark_path"], allow_pickle=True).item()
                    except Exception as e:
                        annotation = item["annotation"]
                    
                    landmarks = annotation["landmarks"]
                    # bbox = annotation["box"]

                    # 根据bounding box裁剪人脸区域
                    # 1. 先做正方形 crop（256×256）
                    bbox = get_bounding_box(landmarks)
                    patch, nx1, ny1, scale = square_crop(image, bbox, pad=0.25, out_size=256)

                    # 2. 把 68 点全局坐标映射到 patch 坐标
                    landmarks = global2patch(landmarks, nx1, ny1, scale)

                    # 3. 后面全用 patch 坐标 & patch 图
                    new_width = new_height = 256
                    image = patch
                    
                    # annotation["landmarks"] = convert_to_qwen25vl_format(landmarks, new_width, new_height)
                    for i in range(len(landmarks)):
                        x, y = landmarks[i]
                        x = int(x / new_width * 1000)
                        y = int(y / new_height * 1000)
                        landmarks[i] = [x, y]
                    annotation["landmarks"] = landmarks
                    new_height, new_width = smart_resize(new_width, new_height)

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
                        "user_prompt": user_prompt,
                        "image_path": item["image_path"]  # 保存路径用于错误分析
                    })
                except Exception as e:
                    self.log(f"加载数据错误 {item.get('image_path', '未知')}: {str(e)}")
            
            self.log(f"成功加载 {len(dataset)}/{len(metadata)} 个样本")
            return dataset
        except Exception as e:
            self.log(f"加载评估数据集失败: {str(e)}")
            return []
    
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

    def evaluate(self, temperature=0.1, max_new_tokens=256, save_errors=False, output_dir="./eval_results"):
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

            # text = self.processor.apply_chat_template(
            #     item["conversations"],
            #     tokenize=False,
            #     add_generation_prompt=True
            # )
            # image_inputs, __ = process_vision_info(item["conversations"])

            try:
                # # 准备模型输入
                # inputs = self.processor(
                #     text=[text],
                #     images=image_inputs,
                #     return_tensors="pt",
                # ).to(self.device)
                
                # # 模型生成
                # with torch.no_grad():
                #     outputs = self.model.generate(
                #     **inputs,
                #     max_new_tokens=60
                #     )
                
                # generated_ids_trimmed = [
                #     out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, outputs)
                # ]
                # output_text = self.processor.batch_decode(
                #     generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
                # )
                output_text = [inference_with_openai_api(item["image"], item["user_prompt"])]
                print("输出文本:", output_text[0])
                # 解码输出文本
                # output_text = self.processor.decode(
                #     outputs[0], 
                #     skip_special_tokens=True
                # )
                sample_result["output_text"] = output_text[0]

                image = item["image"]
                image = image.resize((item["width"], item["height"]), Image.BILINEAR)
                draw = ImageDraw.Draw(image)
                # _, nx1, ny1, scale = square_crop(image, item["bbox"], pad=0.25, out_size=256)
                
                # 解析关键点
                pred_landmarks = self._parse_model_output(output_text[0], item["image_path"])
                # pred_landmarks = qwen25vl_to_original_points(pred_landmarks, item["width"], item["height"])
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

                    # 在图像上绘制关键点
                    for point in pred_landmarks:
                        point_converted = [
                            int(point[0] / 1000 * item["width"]),
                            int(point[1] / 1000 * item["height"])
                        ]

                        draw.ellipse(
                            xy=(point_converted[0]-2, point_converted[1]-2, point_converted[0]+2, point_converted[1]+2),
                            fill="red", outline="red"
                        )
                    for point in item["true_landmarks"]:
                        point_converted = [
                            int(point[0] / 1000 * item["width"]),
                            int(point[1] / 1000 * item["height"])
                        ]

                        draw.ellipse(
                            xy=(point_converted[0]-2, point_converted[1]-2, point_converted[0]+2, point_converted[1]+2),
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
        os.makedirs("./model/qwen3_official_235b", exist_ok=True)
        output_dir = "./model/qwen3_official_235b"
    
    evaluator = FaceLandmarkEvaluator(
        model_path=model_path + model_name,
        eval_meta_path="./dataset/ibug/eval.json",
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