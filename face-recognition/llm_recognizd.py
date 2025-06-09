from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from PIL import Image, ImageDraw
from qwen_vl_utils import process_vision_info
import torch

# 初始化模型和处理器
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    # "Qwen/Qwen2.5-VL-3B-Instruct",
    "model_output/face_landmark_model",
    # "omlab/VLM-R1-Qwen2.5VL-3B-OVD-0321",
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")
# processor = AutoProcessor.from_pretrained(
#     "omlab/VLM-R1-Qwen2.5VL-3B-OVD-0321")

prompt = """Please perform the following operations:
1. Detect the facial landmark points of left angulus oris(corner of mouth) in the image
2. Return the landmark coordinate data in JSON format, strictly following this structure, where the bbox should be as small as a point:
{
    "faces": [
        {
            "landmarks": [x,y,x,y]
        }
    ]
}"""

# prompt = "This image contains human facial info, please detect the position of left angulus oris(corner of mouth) in the image, and give me the coordinates of it as the format \"(x,y)\"."

input_image = "./face-recognition/test.jpg"

# 处理图像和文本提示
image = Image.open(input_image)
messages = [
    {"role": "system", "content": "you are a facial landmark detection specialist"},
    {"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image", "image": image}
    ]}
]

image_inputs, __ = process_vision_info(messages)

# 处理多模态输入
text = processor.apply_chat_template(
    messages, 
    tokenize=False, 
    add_generation_prompt=True
)

# 生成回复
inputs = processor(text=[text], images=image_inputs, return_tensors="pt").to("cuda")
generated_ids = model.generate(**inputs, max_new_tokens=4096)
# response = processor.decode(output_ids[0], skip_special_tokens=True)
generated_ids_trimmed = [
    out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
]
output_text = processor.batch_decode(
    generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
)
print(output_text[0])

response = output_text[0]

# 使用正则提取可能的最外层JSON对象
import re
match = re.search(r'\{.*\}', response, re.DOTALL)
if not match:
    print("未找到有效的JSON数据")
    exit(1)
json_str = match.group(0)

# 解析JSON数据（此处需根据实际响应格式调整）
try:
    import json
    landmarks_data = json.loads(json_str)
    # print("检测到", len(landmarks_data["faces"]), "张人脸")
except Exception as e:
    print("解析失败:", e)
    exit(1)

# 可视化标注
draw = ImageDraw.Draw(image)
colors = ["red", "green", "blue"]  # 不同人脸使用不同颜色

bbox = landmarks_data["bbox_2d"]
color = colors[0]
draw.rectangle(bbox, outline=color, width=3)

# for i, face in enumerate(landmarks_data["faces"]):
#     color = colors[i % len(colors)]
    
#     # 绘制人脸框
#     # bbox = face["bbox"]
#     # draw.rectangle(bbox, outline=color, width=3)
#     point = face["landmarks"]
#     # draw.rectangle(face["landmarks"], outline=color, width=3)
#     radius = 1  # 假设半径
#     xy = (point[0]-radius, point[1]-radius, point[0]+radius, point[1]+radius)
#     draw.ellipse(xy=xy, fill=color, outline=color)
    
    # # 绘制特征点
    # for (x1,y1, x2, y2) in enumerate(face["landmarks"]):
    #     draw.rectangle(bbox, outline=color, width=3)
        

# 保存结果
output_path = "./face-recognition/output.png"
image.save(output_path)
print(f"结果已保存至：{output_path}")