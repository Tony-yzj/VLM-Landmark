

import os
import json
import numpy as np
from PIL import Image, ImageDraw
import sys
from process_point import convert_to_qwen25vl_format, smart_resize

metadata_path = "./dataset/ibug/train.json"

if not os.path.exists(metadata_path):
    raise FileNotFoundError(f"Metadata文件不存在：{metadata_path}")

# 加载metadata
with open(metadata_path, 'r') as f:
    metadata = json.load(f)

dataset = []

# 遍历每个样本
item = metadata[0]
# 加载图像
image_path = item["image_path"]
    
# 加载标注 (npy文件)
# annotation_path = item["landmark_path"]
    
# # 读取npy文件
# annotation_data = np.load(annotation_path, allow_pickle=True).item()
annotation_data = item["annotation"]
bbox = annotation_data["bbox"]  # [x_min, y_min, x_max, y_max]
landmarks = annotation_data["landmarks"]  # [[x1,y1], [x2,y2], ...]

# 获取图像尺寸
width = item["width"]
height = item["height"]

new_landmarks = convert_to_qwen25vl_format(landmarks, height, width)
new_height, new_width = smart_resize(height, width)

image = Image.open(image_path)
image = image.resize((new_width, new_height), Image.BILINEAR)
draw = ImageDraw.Draw(image)

# for point in new_landmarks:
x, y = new_landmarks[48]
draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill='red', outline='red')
# 保存处理后的图像
output_image_path = os.path.join(os.path.basename(image_path))
image.save(output_image_path)
