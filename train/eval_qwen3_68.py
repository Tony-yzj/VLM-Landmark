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
import torch.nn as nn
from datetime import datetime
from process_point import smart_resize, convert_to_qwen25vl_format, get_bounding_box, square_crop, global2patch, patch2global, qwen25vl_to_original_points

# ---- geometry mapping (15 -> 68) ----
GEOM_HEAD_PATH = "./geometry_head.pth"
PCA_MEAN_PATH = "./pca_mean.npy"
PCA_COMP_PATH = "./pca_components.npy"

# model_path = "./model/model_output"
model_path = "./model/model_output_qwen3_highfreq"
# model_path = "./model/model_real"
# model_name = "/merged_for_vllm"
# model_name = "/merged_for_vllm"
model_name = "/face_landmark_model"
# model_path = ""
# model_name = "Qwen/Qwen2.5-VL-3B-Instruct"
dataset_path = "./dataset/ibug"
# dataset_path = "./dataset/AF_dataset"

system_prompt = ""
out_size = 512
MAX_NEW_TOKENS = 616

is_landmarks_all = False

random.seed(13)

# ====== 15 anchors fixed (dlib idx, short label) ======
ANCHOR_LABELS = [
    (8,  "ChinTip"),
    (17, "LEBrowIn"),
    (21, "LEBrowOut"),
    (22, "REBrowIn"),
    (26, "REBrowOut"),
    (27, "NoseBridgeTop"),
    (33, "NoseTip"),
    (36, "LEyeOut"),
    (39, "LEyeIn"),
    (42, "REyeIn"),
    (45, "REyeOut"),
    (48, "LMouth"),
    (51, "UpperLip"),
    (54, "RMouth"),
    (57, "LowerLip"),
]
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
IDX_BY_LABEL = {lab: idx for idx, lab in ANCHOR_LABELS}

SYSTEM_PROMPT_MULTI = (
    "You are a facial landmark detection system.\n"
    "Reply ONLY in this format:\n"
    "<Label> <x> <y> | <Label> <x> <y> | ... (exactly 15 items)\n"
    "Rules:\n"
    "1) Exactly 25 items separated by ' | '.\n"
    "2) Each item: Label x y (x,y are integers in [0,1000]).\n"
    "3) Use ONLY allowed labels exactly.\n"
    "4) No other text.\n"
    "Allowed labels:\n"
    + " ".join(LABEL_ORDER)
)

USER_PROMPT_MULTI = (
    "Locate these 25 facial landmarks on the given face image. "
    "Use the viewer's perspective for left and right.\n"
    "Output in EXACT order:\n" + " | ".join(LABEL_ORDER)
)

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

# 每隔 N 个样本输出一次阶段性评估摘要
PROGRESS_LOG_EVERY = 50

# Dlib-68 分区索引
REGION_INDICES = {
    "jawline": list(range(0, 17)),
    "brows": list(range(17, 27)),
    "nose": list(range(27, 36)),
    "eyes": list(range(36, 48)),
    "mouth": list(range(48, 68)),
}

class GeometryHead(nn.Module):
    def __init__(self, num_anchor=15, pca_dim=20):
        super().__init__()
        in_dim = num_anchor * 2
        self.coeff_net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, pca_dim),
        )
        self.res_net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 68 * 2),
        )
        nn.init.zeros_(self.res_net[-1].weight)
        nn.init.zeros_(self.res_net[-1].bias)

    def forward(self, anchor_0_1):
        x = anchor_0_1.view(anchor_0_1.size(0), -1)
        coeff = self.coeff_net(x)                  # (B,K)
        residual = self.res_net(x).view(-1, 68, 2)  # (B,68,2)
        return coeff, residual


def anchors15_to_68_patch_px(
    anchors_0_1000: np.ndarray,
    geo: GeometryHead,
    pca_mean_t: torch.Tensor,
    pca_comp_t: torch.Tensor,
    out_size: int,
    device: torch.device,
):
    """
    anchors_0_1000: (15,2) in [0,1000]
    return: pred68_patch_px (68,2) float32 in [0,out_size]
    """
    anchor_t = torch.tensor(anchors_0_1000, device=device, dtype=torch.float32).unsqueeze(0) / 1000.0  # (1,15,2)
    coeff, residual = geo(anchor_t)
    pca_shape = (coeff @ pca_comp_t + pca_mean_t).view(-1, 68, 2)  # (1,68,2) 0..1
    pred_0_1 = torch.clamp(pca_shape + residual, 0.0, 1.0)
    pred_px = (pred_0_1[0].detach().cpu().numpy() * out_size).astype(np.float32)
    return pred_px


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
        if is_landmarks_all:
            ckpt = torch.load(GEOM_HEAD_PATH, map_location="cpu")
            auto_pca_dim = ckpt["coeff_net.4.weight"].shape[0]  # last layer out = pca_dim
            self.pca_dim = auto_pca_dim

            self.geo = GeometryHead(num_anchor=15, pca_dim=self.pca_dim).to(self.device)
            self.geo.load_state_dict(ckpt)
            self.geo.eval()

            pca_mean = np.load(PCA_MEAN_PATH)          # (136,)
            pca_comp = np.load(PCA_COMP_PATH)          # (K,136)
            assert pca_comp.shape[0] == self.pca_dim, f"PCA_COMP dim mismatch: {pca_comp.shape[0]} vs {self.pca_dim}"

            self.pca_mean_t = torch.tensor(pca_mean, device=self.device, dtype=torch.float32)
            self.pca_comp_t = torch.tensor(pca_comp, device=self.device, dtype=torch.float32)
        else:
            self.geo = None
            self.pca_mean_t = None
            self.pca_comp_t = None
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

                    annotation["landmarks"] = landmarks

                    target_indices = [idx for idx, _ in ANCHOR_LABELS]  # fixed 15
                    self.target = target_indices

                    conversations = [
                        {"role": "system", "content": SYSTEM_PROMPT_68},
                        {"role": "user", "content": [
                            {"type": "text", "text": USER_PROMPT_68},
                            {"type": "image", "image": image},
                        ]}
                    ]

                    
                    try:
                        bbox = annotation["bbox"]
                    except KeyError:
                        bbox = get_bounding_box(annotation["landmarks"])
                    dataset.append({
                        "image": image,
                        "norm_factor": euclidean(annotation["landmarks"][36], annotation["landmarks"][45]),
                        "true_landmarks": annotation["landmarks"],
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
    
    # def _parse_model_output(self, output_text, image_path):
    #     """
    #     Return:
    #     pred_pts: list of [x,y] in 0~1000, ordered by LABEL_ORDER (only those found)
    #     found_labels: list of labels aligned with pred_pts
    #     """
    #     text = output_text.strip()

    #     # ---------- (A) try label format: "Label x y | Label x y | ..." ----------
    #     pred = {}
    #     chunks = [c.strip() for c in text.split("|")]
    #     for c in chunks:
    #         m = re.match(r"^([A-Za-z0-9_]+)\s+(-?\d+)\s+(-?\d+)$", c)
    #         if not m:
    #             continue
    #         lab, xs, ys = m.group(1), m.group(2), m.group(3)
    #         if lab not in IDX_BY_LABEL:
    #             continue
    #         x, y = int(xs), int(ys)
    #         x = max(0, min(1000, x))
    #         y = max(0, min(1000, y))
    #         pred[lab] = [x, y]

    #     if len(pred) > 0:
    #         pred_pts = []
    #         found_labels = []
    #         for lab in LABEL_ORDER:
    #             if lab in pred:
    #                 pred_pts.append(pred[lab])
    #                 found_labels.append(lab)
    #         return pred_pts, found_labels

    #     # ---------- (B) try JSON points: {"point_2d":[x,y],"label":"..."} ----------
    #     try:
    #         points, labels = self.decode_json_points(text)
    #         pred2 = {}
    #         for p, lab in zip(points, labels):
    #             if lab in IDX_BY_LABEL and isinstance(p, (list, tuple)) and len(p) == 2:
    #                 x, y = int(p[0]), int(p[1])
    #                 x = max(0, min(1000, x))
    #                 y = max(0, min(1000, y))
    #                 pred2[lab] = [x, y]
    #         if len(pred2) > 0:
    #             pred_pts = []
    #             found_labels = []
    #             for lab in LABEL_ORDER:
    #                 if lab in pred2:
    #                     pred_pts.append(pred2[lab])
    #                     found_labels.append(lab)
    #             return pred_pts, found_labels
    #     except:
    #         pass

    #     # fail
    #     self.error_log.append({"image": image_path, "output": output_text, "error": "parse_failed"})
    #     return None, None

    def _parse_model_output(self, output_text, image_path):
        """
        Return:
        pred_pts: list of [x,y] in 0~1000, ordered by LABEL_ORDER (only those found)
        found_labels: list of labels aligned with pred_pts
        """
        text = output_text.strip()

        # ---------- (A) try label format: "Label x y | Label x y | ..." ----------
        pred_pts = []
        chunks = [c.strip() for c in text.split("|")]
        for c in chunks:
            m = re.match(r"^(-?\d+)\s+(-?\d+)$", c)
            if not m:
                continue
            xs, ys = m.group(1), m.group(2)
            x, y = int(xs), int(ys)
            x = max(0, min(1000, x))
            y = max(0, min(1000, y))
            pred_pts.append([x, y])

        if len(pred_pts) > 0:
            return pred_pts

        # ---------- (B) try JSON points: {"point_2d":[x,y],"label":"..."} ----------
        try:
            points, labels = self.decode_json_points(text)
            pred2 = {}
            for p, lab in zip(points, labels):
                if lab in IDX_BY_LABEL and isinstance(p, (list, tuple)) and len(p) == 2:
                    x, y = int(p[0]), int(p[1])
                    x = max(0, min(1000, x))
                    y = max(0, min(1000, y))
                    pred2[lab] = [x, y]
            if len(pred2) > 0:
                pred_pts = []
                found_labels = []
                for lab in LABEL_ORDER:
                    if lab in pred2:
                        pred_pts.append(pred2[lab])
                        found_labels.append(lab)
                return pred_pts
        except:
            pass

        # fail
        self.error_log.append({"image": image_path, "output": output_text, "error": "parse_failed"})
        return None, None
    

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

    def _calculate_region_nme(self, pred_landmarks, true_landmarks, base, indices):
        """
        计算指定区域的 NME，使用与整体相同的归一化因子。
        """
        if not pred_landmarks or len(pred_landmarks) != len(true_landmarks):
            return None

        norm_factor = base
        total_error = 0.0
        valid_points = 0

        for idx in indices:
            if idx >= len(pred_landmarks) or idx >= len(true_landmarks):
                continue
            pred_pt = pred_landmarks[idx]
            true_pt = true_landmarks[idx]
            if isinstance(pred_pt, (list, tuple)) and len(pred_pt) == 2:
                try:
                    total_error += euclidean(pred_pt, true_pt)
                    valid_points += 1
                except Exception:
                    continue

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
        region_nme_values = {name: [] for name in REGION_INDICES}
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
                "region_nme": None,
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
                pred_pts_0_1000 = self._parse_model_output(output_text[0], item["image_path"])

                if pred_pts_0_1000 is None:
                    sample_result["status"] = "parse_failed"
                    sample_result["error"] = "无法解析关键点"
                    count_stats["zero"] += 1
                    nme = None
                else:
                    # convert pred from 0-1000 to patch pixel
                    if is_landmarks_all is False:
                        pred_landmarks = []
                        for (x, y) in pred_pts_0_1000:
                            px = int(x / 1000.0 * item["width"])
                            py = int(y / 1000.0 * item["height"])
                            pred_landmarks.append([px, py])

                        # build GT subset aligned with found_labels
                        gt_landmarks = item["true_landmarks"]
                        # for lab in found_labels:
                        #     dlib_idx = IDX_BY_LABEL[lab]
                        #     # true_landmarks in item is 15 pts in LABEL_ORDER order, so map:
                        #     # easiest: rebuild from annotation indices by re-indexing item["true_landmarks"]
                        #     # item["true_landmarks"] order == LABEL_ORDER
                        #     # gt_pos = LABEL_ORDER.index(lab)
                        #     gt_landmarks.append(item["true_landmarks"][dlib_idx])
                    else:
                        anchors_0_1000 = np.array(pred_pts_0_1000, dtype=np.float32)  # (15,2) in 0..1000

                        # ---- mapping: 15 anchors -> 68 landmarks (patch pixels) ----
                        pred68 = anchors15_to_68_patch_px(
                            anchors_0_1000=anchors_0_1000,
                            geo=self.geo,
                            pca_mean_t=self.pca_mean_t,
                            pca_comp_t=self.pca_comp_t,
                            out_size=out_size,
                            device=self.device,
                        )

                        # pred68 / gt68 都是 patch 像素坐标
                        pred_landmarks = pred68.tolist()                      # (68,2)
                        gt_landmarks = np.array(item["true_landmarks"], dtype=np.float32).tolist()  # (68,2)

                    # 统计关键点数量
                    sample_result["predicted_landmarks"] = pred_landmarks
                    sample_result["detected_count"] = len(pred_landmarks)
                    expected_count = len(gt_landmarks)
                    sample_result["expected_count"] = expected_count

                    if len(pred_landmarks) == expected_count:
                        count_stats["correct"] += 1
                        sample_result["status"] = "complete"
                    elif len(pred_landmarks) > expected_count:
                        count_stats["over"] += 1
                        sample_result["status"] = "over"
                    else:
                        count_stats["under"] += 1
                        sample_result["status"] = "partial"

                    # NME on matched subset (more fair, avoids padding issues)
                    nme = self._calculate_nme(pred_landmarks, gt_landmarks, item["norm_factor"])
                    sample_result["nme"] = nme

                    region_nme = {}
                    for name, indices in REGION_INDICES.items():
                        rnme = self._calculate_region_nme(
                            pred_landmarks, gt_landmarks, item["norm_factor"], indices
                        )
                        region_nme[name] = rnme
                        if rnme is not None:
                            region_nme_values[name].append(rnme)
                    sample_result["region_nme"] = region_nme

                    # draw
                    draw = ImageDraw.Draw(item["image"])
                    for p in pred_landmarks:
                        draw.ellipse((p[0]-2, p[1]-2, p[0]+2, p[1]+2), fill="red", outline="red")
                    for p in gt_landmarks:
                        draw.ellipse((p[0]-2, p[1]-2, p[0]+2, p[1]+2), fill="blue", outline="blue")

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

            if PROGRESS_LOG_EVERY > 0 and (idx + 1) % PROGRESS_LOG_EVERY == 0:
                if all_nme:
                    mean_nme = np.mean(all_nme) * 100
                    median_nme = np.median(all_nme) * 100
                else:
                    mean_nme = float("nan")
                    median_nme = float("nan")
                self.log(
                    f"[阶段性] 已评估 {idx + 1}/{len(self.eval_dataset)} | "
                    f"mean NME: {mean_nme:.2f}% | median NME: {median_nme:.2f}%"
                )
                for name, values in region_nme_values.items():
                    if not values:
                        continue
                    r_mean = np.mean(values) * 100
                    self.log(f"[阶段性] {name} mean NME: {r_mean:.2f}% (n={len(values)})")
        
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
        region_summary = {}
        for name, values in region_nme_values.items():
            region_summary[name] = {
                "mean": np.mean(values) if values else float('nan'),
                "median": np.median(values) if values else float('nan'),
                "count": len(values),
            }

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
            "region_nme": region_summary,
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

        self.log("\n分区NME:")
        for name, stats in results.get("region_nme", {}).items():
            mean_val = stats["mean"] * 100 if stats["mean"] == stats["mean"] else float("nan")
            median_val = stats["median"] * 100 if stats["median"] == stats["median"] else float("nan")
            self.log(f"  {name}: mean {mean_val:.2f}%, median {median_val:.2f}%, n={stats['count']}")
        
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
        max_new_tokens=MAX_NEW_TOKENS,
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
        max_new_tokens=MAX_NEW_TOKENS,
        save_errors=True,
        output_dir=output_dir
    )
    
    # 打印最终结果路径
    print(f"\n评估完成！所有结果保存在: {output_dir}")

if __name__ == "__main__":
    real_eval()
    # eval()
