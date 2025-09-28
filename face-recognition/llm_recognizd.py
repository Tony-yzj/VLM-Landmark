from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from PIL import Image, ImageDraw
import torch, re, os

# 1. 加载模型与处理器 -------------------------------------------------------------
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen2.5-VL-3B-Instruct",   # 换成你真实路径
    # "D:/yzj/DeepSeek-R1/finetune/model/model_output/face_landmark_model",
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")

# 2. 构造提示词 -------------------------------------------------------------------
system_prompt = ""
user_prompt = (
    f"You must ONLY detect the point coordinate of left mouth corner of the human face, and give me the exact coordinate with ONLY 2 INTEGERS"
)

# image_path = "./face-recognition/test.jpg"
# image_path = "./face-recognition/3079176108_1.jpg"
image_path = "./dataset/ibug/ibug/image_014_01.jpg"
image = Image.open(image_path).convert("RGB")

if image.width >= 1600 or image.height >= 1600:
    image = image.resize((int(image.width/4), int(image.height/4)), Image.BILINEAR)
elif image.width >= 800 or image.height >= 800:
    image = image.resize((int(image.width/2), int(image.height/2)), Image.BILINEAR)

messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": [
        {"type": "text", "text": user_prompt},
        {"type": "image", "image": image}
    ]}
]

# 3. 多模态预处理 ------------------------------------------------------------------
image_inputs, _ = process_vision_info(messages)
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=image_inputs, return_tensors="pt").to(model.device)

# 4. 生成 -------------------------------------------------------------------------
with torch.no_grad():
    generated_ids = model.generate(**inputs, max_new_tokens=60)
generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
raw_output = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

print("模型原始输出:")
print(raw_output)
# 5. 提取 (xxxx,yyyy) --------------------------------------------------------------
match = re.search(r"\"point_2d\":\s*\[(\d+),\s*(\d+)]", raw_output.strip())
if not match:
    raise RuntimeError(f"未能提取到 (xxxx,yyyy) 格式，模型原始输出：{raw_output}")

x, y = int(match.group(1)), int(match.group(2))
print(f"提取坐标: ({x:04d},{y:04d})")

# 6. 可视化 -----------------------------------------------------------------------
draw = ImageDraw.Draw(image)
r = 3
draw.ellipse([x-r, y-r, x+r, y+r], fill="red", outline="red")

out_path = "./face-recognition/output.png"
os.makedirs(os.path.dirname(out_path), exist_ok=True)
image.save(out_path)
print(f"结果已保存至：{out_path}")