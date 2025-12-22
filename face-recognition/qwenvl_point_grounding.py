from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from PIL import Image, ImageDraw
import torch, re, os, json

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

# 1. 加载模型与处理器 -------------------------------------------------------------
model = Qwen3VLForConditionalGeneration.from_pretrained(
    # "Qwen/Qwen2.5-VL-3B-Instruct",   # 换成你真实路径
    "Qwen/Qwen3-VL-4B-Thinking",
    # "D:/yzj/DeepSeek-R1/finetune/model/model_output_qwen3_reallybetter/face_landmark_model",
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
# processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")
processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-4B-Thinking")
# 2. 构造提示词 -------------------------------------------------------------------
system_prompt = ""
# user_prompt = (
#     f"""point to mouth corners of the human face, output the coordinates in JSON format."""
# )

user_prompt = (
        f"Point to the ** Nose Tip ** of the human face. "
        "Use the viewer's perspective for 'left' and 'right'. "
        "You must reply **only** with the exact format below, no extra keys, no explanation:\n"
        '```json\n[{"point_2d": [x, y]}]\n```'
    )

user_prompt = (
    "**Task:** Identify 17 distinct 2D points that trace the full contour of the human's jawline in the image given, starting from the outermost edge of the left cheek/temple, following the curve of the chin, and ending at the outermost edge of the right cheek/temple. These points must sequentially define the face's bottom and side boundary."
    '**Output Format:** JSON array of 2D points, structured as: `[{"point_2d": [x0, y0]}, {"point_2d": [x1, y1]}, ...]`. Ensure exactly the number of points required are returned.'
    "**Constraint:** Only output the JSON data. Do not include any introductory text, explanation, or markdown backticks outside of the JSON structure itself."
    "**Note:** You should give the precise point coordinates, not the approximate ones. You should not always think, not always repeat the same point, output the accurate point coordinates as fast as possible."
)

# 定义你需要的特征点描述
prompt = f"""
# Role
你是一个高精度的视觉感知专家，擅长面部几何结构分析。

# Standard
请统一使用 [0, 1000] 归一化坐标系。
- (0, 0) 代表图像左上角。
- (1000, 1000) 代表图像右下角。
- 所有坐标点应基于图像长宽比例的相对位置，无需推测原始像素尺寸。

# Task
定位人脸的 5 个核心特征点：左眼中心、右眼中心、鼻尖、左嘴角、右嘴角。

# Reasoning Process (<thinking>)
1. 识别面部在 1000x1000 画布中的整体边界。
2. 确定五官在画布中的相对比例位置。
3. 校验点位是否符合人脸解剖学逻辑（例如：两眼连线与中轴线的垂直关系）。
4. **注意：** 直接确定在 0-1000 坐标系中的数值，严禁进行像素单位（px）的换算推理，防止产生累积误差。

# Output Requirement
请严格按照以下 JSON 数组格式输出，不要包含解释：
```json
[
  {{"point_2d": [x, y]}},
  {{"point_2d": [x, y]}},
  {{"point_2d": [x, y]}},
  {{"point_2d": [x, y]}},
  {{"point_2d": [x, y]}}
]```
"""

max_new_tokens = 2048

# image_path = "./face-recognition/image/test.jpg"
image_path = "./face-recognition/image/3079176108_1.jpg"
# image_path = "./dataset/ibug/ibug/image_014_01.jpg"
# image_path = "./face-recognition/image/image_eyes.png"
# image_path = "./face-recognition/image/image_face.png"
image = Image.open(image_path).convert("RGB")

# if image.width >= 1600 or image.height >= 1600:
#     image = image.resize((int(image.width/4), int(image.height/4)), Image.BILINEAR)
# elif image.width >= 800 or image.height >= 800:
#     image = image.resize((int(image.width/2), int(image.height/2)), Image.BILINEAR)

print(f"image width: {image.width}")
print(f"image height: {image.height}")

messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": [
        {"type": "text", "text": user_prompt},
        {"type": "image", "image": image}
    ]}
]

# 3. 多模态预处理 ------------------------------------------------------------------
image_inputs, _= process_vision_info(messages, image_patch_size=16, return_video_kwargs=False, return_video_metadata=False)
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=image_inputs, return_tensors="pt", do_resize=False).to(model.device)
# inputs = processor.apply_chat_template(
#     messages,
#     tokenize=True,
#     add_generation_prompt=True,
#     return_dict=True,
#     return_tensors="pt"
# )
# inputs = inputs.to(model.device)


# 4. 生成 -------------------------------------------------------------------------
with torch.no_grad():
    generated_ids = model.generate(**inputs, max_new_tokens = max_new_tokens)
generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
raw_output = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

print("模型原始输出:")
print(raw_output)
# 5. 提取 (xxxx,yyyy) --------------------------------------------------------------
# match = re.search(r"\"point_2d\":\s*\[(\d+),\s*(\d+)]", raw_output.strip())
# if not match:
#     raise RuntimeError(f"未能提取到 (xxxx,yyyy) 格式，模型原始输出：{raw_output}")

# x, y = int(match.group(1)), int(match.group(2))
# print(f"提取坐标: ({x:04d},{y:04d})")

points, labels = decode_json_points(raw_output.strip())
if not points:
    raise RuntimeError(f"未能提取到坐标点，模型原始输出：{raw_output}")

for (x, y), label in zip(points, labels):
    x = int(x * 1.0 / 1000 * image.width)
    y = int(y * 1.0 / 1000 * image.height)
    print(f"提取坐标 {label}: ({x:04d},{y:04d})")
    # 6. 可视化 -----------------------------------------------------------------------
    draw = ImageDraw.Draw(image)
    r = 3
    draw.ellipse([x-r, y-r, x+r, y+r], fill="red", outline="red")
    draw.text((x+2*r, y+2*r), label, fill="red")

out_path = "./face-recognition/result/output_4b.png"
os.makedirs(os.path.dirname(out_path), exist_ok=True)
image.save(out_path)
print(f"结果已保存至：{out_path}")