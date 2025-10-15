import json
import random
import io
import ast
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont
from PIL import ImageColor
import xml.etree.ElementTree as ET

additional_colors = [colorname for (colorname, colorcode) in ImageColor.colormap.items()]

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
  img.save("./face-recognition/output_points.png")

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
  img.save("./face-recognition/output_points.png")
  
  
  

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

import requests
import oss2
import os
import copy
import traceback
import time
from openai import OpenAI
from oss2.credentials import EnvironmentVariableCredentialsProvider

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


def inference_with_openai_api(img_url, prompt, min_pixels=64 * 32 * 32, max_pixels=9800* 32 * 32):
    import base64
    import os
    if os.path.exists(img_url):
        with open(img_url, "rb") as image_file:
            base64_image = base64.b64encode(image_file.read()).decode("utf-8")
    elif img_url.startswith("http://") or img_url.startswith("https://"):
        response = requests.get(img_url)
        response.raise_for_status()
        base64_image = base64.b64encode(response.content).decode("utf-8")
    else:
        raise ValueError("Invalid image URL")
    client = OpenAI(
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{base64_image}"
                    },
                    "min_pixels": min_pixels,
                    "max_pixels": max_pixels
                },
                {"type": "text", "text": prompt},
            ],
        }
    ]
    completion = client.chat.completions.create(
        model="qwen3-vl-235b-a22b-instruct",  # 可按需更换模型名称。模型列表：https://help.aliyun.com/zh/model-studio/models
        messages=messages,
    )
    return completion.choices[0].message.content

image_path = "./face-recognition/3079176108_1.jpg"

# prompt in chinese
prompt = "以点的形式定位图中人脸的左嘴角，以XML格式输出其坐标"
# prompt in english
prompt = """Identify and precisely locate all 68 standard facial landmark points on the human face, strictly adhering to the widely accepted Dlib 68-point model indexing (0 to 67).

Semantic Focus: Pay specific attention to the key semantic groups and their corresponding indices:

Jawline (0-16)

Eyebrows (17-26)

Nose (27-35), including the bridge and tip.

Eyes (36-47), specifically the four inner (39, 42) and outer (36, 45) eye corners.

Outer Mouth (48-59), including the two mouth corners (48, 54).

Inner Mouth (60-67).

Output Requirement: Output the results as a single, valid JSON object."""

prompt = "point to left mouth corners of the human face, output its coordinates in JSON format."

## Use openai-style api to inference.
model_response = inference_with_openai_api(image_path, prompt)
print(model_response)

image = Image.open(image_path)
image.thumbnail([640,640], Image.Resampling.LANCZOS)
plot_points(image, model_response)
