import json
import random
import io
import os
import ast
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont
from PIL import ImageColor
import xml.etree.ElementTree as ET
import numpy as np
from typing import List
from qwen_vl_utils import process_vision_info
from process_point import convert_to_qwen25vl_format, square_crop, global2patch, get_bounding_box

import requests
import oss2
import copy
import traceback
import time
import base64
from openai import OpenAI
from oss2.credentials import EnvironmentVariableCredentialsProvider

additional_colors = [colorname for (colorname, colorcode) in ImageColor.colormap.items()]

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
    scale_values = []
    # 遍历每个样本
    for item in metadata:
        # 加载图像
        image_path = item["image_path"]
        if not os.path.exists(image_path):
            exit(1)
            
        # 加载标注 (npy文件)
        try:
            annotation_path = item["landmark_path"]
            if not os.path.exists(annotation_path):
                exit(1)
            annotation_data = np.load(annotation_path, allow_pickle=True).item()
        except:
            # 读取npy文件
            try:
                annotation_data = item["annotation"]
            except:
                print(f"未找到标注数据!")
                exit(1)
            
        # bbox = annotation_data["bbox"]  # [x_min, y_min, x_max, y_max]
        landmarks = annotation_data["landmarks"]  # [[x1,y1], [x2,y2], ...]
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        
        # 根据bounding box裁剪人脸区域
        # 1. 先做正方形 crop（256×256）
        # out_size = 512
        # bbox = get_bounding_box(landmarks)
        # patch, nx1, ny1, scale = square_crop(image, bbox, pad=0.25, out_size=out_size)
        # scale_values.append(scale)
        # # 2. 把 68 点全局坐标映射到 patch 坐标
        # landmarks = global2patch(landmarks, nx1, ny1, scale, out_size=out_size)

        # # 3. 后面全用 patch 坐标 & patch 图
        # width = height = out_size
        # image = patch

        for lm in landmarks:
            lm[0] = lm[0] / width * 1000
            lm[1] = lm[1] / height * 1000
            landmarks[landmarks.index(lm)] = [round(lm[0]), round(lm[1])]
        sample = {
            "image": image,
            "gt_landmarks": landmarks,
        }
        dataset.append(sample)
    
    return dataset

def decode_json_points(text: str):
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
    
def decode_xml_points(text: str):
    """Parse coordinate points from text format"""
    # 清理markdown标记
    if "```xml" in text:
        text = text.split("```xml")[1].split("```")[0]
    
    # 解析XML
    root = ET.fromstring(text)
    points = []
    labels = []
    x = float(root.get('x1'))
    y = float(root.get('y1'))
    points.append([x, y])
    labels.append(root.text)
    for point in root.findall('points'):
        x = float(point.get('x1'))
        y = float(point.get('y1'))
    
    return points, labels       

def plot_bounding_boxes(im, bounding_boxes):
    """
    Plots bounding boxes on an image with markers for each a name, using PIL, normalized coordinates, and different colors.

    Args:
        img_path: The path to the image file.
        bounding_boxes: A list of bounding boxes containing the name of the object
         and their positions in normalized [y1 x1 y2 x2] format.
    """

    # Load the image
    img = im
    width, height = img.size
    print(img.size)
    # Create a drawing object
    draw = ImageDraw.Draw(img)

    # Define a list of colors
    colors = [
    'red',
    'green',
    'blue',
    'yellow',
    'orange',
    'pink',
    'purple',
    'brown',
    'gray',
    'beige',
    'turquoise',
    'cyan',
    'magenta',
    'lime',
    'navy',
    'maroon',
    'teal',
    'olive',
    'coral',
    'lavender',
    'violet',
    'gold',
    'silver',
    ] + additional_colors

    # Parsing out the markdown fencing
    bounding_boxes = parse_json(bounding_boxes)

    # font = ImageFont.truetype("NotoSansCJK-Regular.ttc", size=14)
    font = ImageFont.load_default()

    try:
      json_output = ast.literal_eval(bounding_boxes)
    except Exception as e:
      end_idx = bounding_boxes.rfind('"}') + len('"}')
      truncated_text = bounding_boxes[:end_idx] + "]"
      json_output = ast.literal_eval(truncated_text)

    if not isinstance(json_output, list):
      json_output = [json_output]

    # Iterate over the bounding boxes
    for i, bounding_box in enumerate(json_output):
      # Select a color from the list
      color = colors[i % len(colors)]

      # Convert normalized coordinates to absolute coordinates
      abs_y1 = int(bounding_box["bbox_2d"][1] / 1000 * height)
      abs_x1 = int(bounding_box["bbox_2d"][0] / 1000 * width)
      abs_y2 = int(bounding_box["bbox_2d"][3] / 1000 * height)
      abs_x2 = int(bounding_box["bbox_2d"][2] / 1000 * width)

      if abs_x1 > abs_x2:
        abs_x1, abs_x2 = abs_x2, abs_x1

      if abs_y1 > abs_y2:
        abs_y1, abs_y2 = abs_y2, abs_y1

      # Draw the bounding box
      draw.rectangle(
          ((abs_x1, abs_y1), (abs_x2, abs_y2)), outline=color, width=3
      )

      # Draw the text
      if "label" in bounding_box:
        draw.text((abs_x1 + 8, abs_y1 + 6), bounding_box["label"], fill=color, font=font)

    # Display the image
    img.show()
    img.save("output.png")

def plot_points(im, text):
  img = im
  width, height = img.size
  draw = ImageDraw.Draw(img)
  colors = [
    'red', 'green', 'blue', 'yellow', 'orange', 'pink', 'purple', 'brown', 'gray',
    'beige', 'turquoise', 'cyan', 'magenta', 'lime', 'navy', 'maroon', 'teal',
    'olive', 'coral', 'lavender', 'violet', 'gold', 'silver',
  ] + additional_colors
  
  points, descriptions = decode_json_points(text)
  if points == []:
    points, descriptions = decode_xml_points(text)
  print("Parsed points: ", points)
  print("Parsed descriptions: ", descriptions)
  if points is None or len(points) == 0:
    img.show()
    return

  # font = ImageFont.truetype("NotoSansCJK-Regular.ttc", size=14)
  font = ImageFont.load_default()

  for i, point in enumerate(points):
    color = colors[i % len(colors)]
    abs_x1 = int(point[0])/1000 * width
    abs_y1 = int(point[1])/1000 * height
    radius = 2
    draw.ellipse([(abs_x1 - radius, abs_y1 - radius), (abs_x1 + radius, abs_y1 + radius)], fill=color)
    draw.text((abs_x1 - 20, abs_y1 + 6), descriptions[i], fill=color, font=font)
  
  img.show()
  img.save("./face-recognition/result/output_points.png")

def plot_gt_points(sample):
  img = sample["image"]
  width, height = img.size
  draw = ImageDraw.Draw(img)
  colors = [
    'red', 'green', 'blue', 'yellow', 'orange', 'pink', 'purple', 'brown', 'gray',
    'beige', 'turquoise', 'cyan', 'magenta', 'lime', 'navy', 'maroon', 'teal',
    'olive', 'coral', 'lavender', 'violet', 'gold', 'silver',
  ] + additional_colors
  
  points = [sample["gt_landmarks"][48]]
  descriptions = [f"point_{i}" for i in range(len(points))]
#   if points == []:
#     points, descriptions = decode_xml_points(text)
  print("Parsed points: ", points)
  print("Parsed descriptions: ", descriptions)
  if points is None or len(points) == 0:
    img.show()
    return

  # font = ImageFont.truetype("NotoSansCJK-Regular.ttc", size=14)
  font = ImageFont.load_default()

  for i, point in enumerate(points):
    color = colors[i % len(colors)]
    abs_x1 = int(point[0])/1000 * width
    abs_y1 = int(point[1])/1000 * height
    radius = 2
    draw.ellipse([(abs_x1 - radius, abs_y1 - radius), (abs_x1 + radius, abs_y1 + radius)], fill=color)
    draw.text((abs_x1 - 20, abs_y1 + 6), descriptions[i], fill=color, font=font)
  
  img.show()
  img.save("./face-recognition/result/groundtruth.png")

def plot_points_json(im, text):
  img = im
  width, height = img.size
  draw = ImageDraw.Draw(img)
  colors = [
    'red', 'green', 'blue', 'yellow', 'orange', 'pink', 'purple', 'brown', 'gray',
    'beige', 'turquoise', 'cyan', 'magenta', 'lime', 'navy', 'maroon', 'teal',
    'olive', 'coral', 'lavender', 'violet', 'gold', 'silver',
  ] + additional_colors
  # font = ImageFont.truetype("NotoSansCJK-Regular.ttc", size=14)
  font = ImageFont.load_default()

  text = text.replace('```json', '')
  text = text.replace('```', '')
  data = json.loads(text)
  for item in data:
    point_2d = item['point_2d']
    label = item['label']
    x, y = int(point_2d[0] / 1000 * width), int(point_2d[1] / 1000 * height)
    radius = 2
    draw.ellipse([(x - radius, y - radius), (x + radius, y + radius)], fill=colors[0])
    draw.text((x + 2*radius, y + 2*radius), label, fill=colors[0], font=font)
  
  img.show()
  img.save("./face-recognition/result/output_points.png")

# @title Parsing JSON output
def parse_json(json_output):
    # Parsing out the markdown fencing
    lines = json_output.splitlines()
    for i, line in enumerate(lines):
        if line == "```json":
            json_output = "\n".join(lines[i+1:])  # Remove everything before "```json"
            json_output = json_output.split("```")[0]  # Remove everything after the closing "```"
            break  # Exit the loop once "```json" is found
    return json_output

## Use an API-based approach to inference. Apply API key here: https://bailian.console.alibabacloud.com/?apiKey=1
os.environ["DASHSCOPE_API_KEY"] = "sk-65a5ccf6f09049ad977505ff85fd0f83"

DASHSCOPE_API_KEY = os.environ.get('DASHSCOPE_API_KEY', 'empty')

CALL_URL = 'https://dashscope-intl.aliyuncs.com/compatible-mode/v1'
HEADERS = {
    'Content-Type': 'application/json',
    "Authorization": f"Bearer {DASHSCOPE_API_KEY}"
}

def dash_call(**kwargs):
    payload = copy.deepcopy(kwargs)
    assert 'model' in payload
    max_try = 10
    for i in range(max_try):
        try:
            ret = requests.post(CALL_URL, json=payload,
                                headers=HEADERS, timeout=180)
            if ret.status_code != 200:
                raise Exception(f"http status_code: {ret.status_code}\n{ret.content}")
            ret_json = ret.json()
            gen_content = ret_json.get("output", {}).get("choices", [{}])[0].get("message", {}).get("content", "")
            result = ''.join(output.get('text', '') for output in gen_content if 'text' in output)
            return result
        except Exception as e:
            print(traceback.format_exc())
            time.sleep(10)
    raise Exception('Max Retry!!!')


def inference_with_dashscope_api(img_url, prompt, min_pixels=64 * 32 * 32, max_pixels=9800* 32 * 32):
    messages = [
        {
            "role": "user",
            "content": [
                {
                    # You can set the min_pixels and max_pixels to control the size of the image according to your use case.
                    "image": img_url, "min_pixels": min_pixels, "max_pixels": max_pixels
                },
                {
                    "type": "text",
                    "text": prompt
                }
            ]
        }
    ]
    kwargs = dict(
        model='qwen3-vl-235b-a22b-instruct',
        input={"messages": messages}
    )
    try:
        model_response = dash_call(**kwargs)
    except Exception as e:
        print(e)
        return None
    return model_response

# system_prompt = system_prompt = (
#     "You are an expert computer vision model specializing in precise facial landmark detection. "
#     "Your sole task is to analyze the provided image and output the coordinates of the dlib 68 facial landmarks. "
#     "You must adhere strictly to the dlib 68-point index (0 to 67). "
#     "Crucially, your response must be **only** the requested JSON object, with no preamble, explanation, or extra text. "
#     "Use the following exact JSON schema for your output:"
#     '\n{\n  "landmarks":[\n    {"index": 0, "x": x0, "y": y0}, \n  // ... up to 67\n    {"index": 67, "x": x67, "y": y67}\n  ]\n}'
# )
system_prompt = (
    "## 1. Role and Expertise\n"
    "You are a **HIGH-PRECISION Computer Vision Model** specializing in the **Accurate Localization of Facial Landmarks**.\n"
    "\n"
    "## 2. Core Task and Semantic Context\n"
    ## 2. Core Task and Semantic Context
    "Your **SOLE MISSION** is to analyze the provided face image and output the coordinates for the **requested subset** of Dlib facial landmarks. **IF NO SUBSET IS SPECIFIED, output ALL 68 points.**"
    "\n"
    "**Dlib 68 Semantic Grouping Guide:**\n"
    "* **Jawline:** (0-16) - Ensure a smooth curvature from ear to ear.\n"
    "* **Eyebrows:** (17-26) - Differentiate between the inner (17, 21, 22, 26) and outer points.\n"
    "* **Nose:** (27-35) - Precisely locate the Nose Tip (33) and Nose Bridge (27-30).\n"
    "* **Eyes:** (36-47) - Pay critical attention to the four main eye corners (36, 39, 42, 45).\n"
    "* **Outer Mouth:** (48-59) - Accurately define the mouth corners (48, 54) and lip contour.\n"
    "* **Inner Mouth:** (60-67) - Define the inner lip line.\n"
    "\n"
    "## 3. Strict Constraints and Output Rules\n"
    "* **Precision Requirement:** Coordinates must reflect **PIXEL-LEVEL ACCURACY** at the exact center of the anatomical feature.\n"
    "* **Index Standard:** You **MUST** strictly adhere to the Dlib 68-point index (0 to 67).\n"
    "* **Coordinate Range:** All coordinates (x, y) must be **Integers** normalized to a **0-1000** range.\n"
    "* **Output Purity:** Your response **MUST BE ONLY** the requested JSON object.\n"
    "* **Forbidden Content:** **NEVER** include any preamble, explanation, code comments, or extra text.\n"
    # "\n"
    # "## 4. Mandatory Output Schema\n"
    # "You must use the following exact JSON format. The final output must be a single JSON object containing a 'landmarks' array:\n"
    # '\n'
    # '{\n'
    # '  "landmarks":[\n'
    # '    {"index": 0, "x": x0, "y": y0}, \n'
    # '    // ... repeated for all 68 points up to index 67\n'
    # '    {"index": 67, "x": x67, "y": y67}\n'
    # '  ]\n'
    # '}'
)

system_prompt = ""

sample = prepare_dataset(metadata_path="./dataset/ibug/eval.json")
landmarks = sample[0]["gt_landmarks"]

indices = list(range(36, 48))

landmarks_json = """{\n  "landmarks":[\n"""
for i in indices:
    landmarks_json += f'    {{"index": {i}, "x": {landmarks[i][0]}, "y": {landmarks[i][1]}}}'
    if i != len(landmarks) - 1:
        landmarks_json += ", \n"
    else:
        landmarks_json += "\n"
landmarks_json += "  ]\n}"
# print(landmarks_json)
# user_prompt = user_prompt = user_prompt_multi_image = (
# "Image 1 is the dlib 68 landmark index reference map with the facial landmarks annotation as follows:\n  "
# f'```json\n{landmarks_json}\n```\n'
# "Image 2 is the human face for which you need to detect landmarks. "
# "Now, using the guide from **Image 1** and the required output format, "
# "detect and output the dlib 68 facial landmarks for the face in **Image 2**. "
# "Reply ONLY with the JSON array for Image 2."
# ) 
# user_prompt = (
# "Image 1 is the dlib 68 landmark index reference map, with an example JSON output for the eye landmarks (Indices 36-47) as follows:\n  "
# f'```json\n{landmarks_json}\n```\n'
# "Image 2 is the human face for which you need to detect landmarks. "
# "Now, using the guide from **Image 1** and the required output format, "
# "**detect and output ONLY the Dlib Eye Landmarks (Indices 36 to 47)** for the face in **Image 2**. "
# "Reply ONLY with the JSON array for Image 2."
# )

user_prompt = (
    "Task: Locate and output ONLY the Dlib Right Mouth Corner Landmarks (Indices 55) for the image provided. "
    "Use the viewer's perspective for 'left' and 'right'. "
    "Use the exact format shown in the JSON example below, replacing the coordinates with the correct values for the current image."
    # "\n\n"
    # "--- REQUIRED JSON OUTPUT EXAMPLE ---\n"
    # f'```json\n{landmarks_json}\n```\n' # 确保 landmarks_json 仅包含 36-47
    # "--------------------------------------\n\n"
    "Output the 1-point JSON array for the current image NOW."
)
user_prompt = (
    "**Task:** Identify 17 distinct 2D points that trace the full contour of the subject's jawline, starting from the outermost edge of the left cheek/temple, following the curve of the chin, and ending at the outermost edge of the right cheek/temple. These points must sequentially define the face's bottom and side boundary."
    '**Output Format:** JSON array of 2D points, structured as: `[{"point_2d": [x0, y0]}, {"point_2d": [x1, y1]}, ..., {"point_2d": [x16, y16}]`. Ensure exactly 17 points are returned.'
    "**Constraint:** Only output the JSON data. Do not include any introductory text, explanation, or markdown backticks outside of the JSON structure itself."
)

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

def inference_with_openai_api(image, min_pixels=64 * 32 * 32, max_pixels=9800* 32 * 32):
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
        model="qwen3-vl-235b-a22b-thinking",  # 可按需更换模型名称。模型列表：https://help.aliyun.com/zh/model-studio/models
        messages=messages,
    )
    return completion.choices[0].message.content

image_path = "./face-recognition/image/3079176108_1.jpg"

# prompt = "point to left mouth corners of the human face, output its coordinates in JSON format."

## Use openai-style api to inference.
image = Image.open(image_path)
image = sample[3]["image"]
   
model_response = inference_with_openai_api(image)
print(model_response)
# image.thumbnail([640,640], Image.Resampling.LANCZOS)
plot_points(image, model_response)
# plot_gt_points(sample=sample[5])
