from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info # 假设这个工具函数在你的环境中可用
from PIL import Image, ImageDraw
import torch, re, os, json

def decode_json_bbox(text: str):
    """Parse bounding box coordinates from text format"""
    try:
        # 清理markdown标记
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0]
        
        # 解析JSON
        data = json.loads(text)
        bboxes = []
        labels = []

        for item in data:
            if "bbox_2d" in item:
                x1, y1, x2, y2 = item["bbox_2d"]
                bboxes.append([x1, y1, x2, y2])
                
                # 获取label，如果没有则使用默认值
                label = item.get("label", f"bbox_{len(bboxes)}")
                labels.append(label)
            
            # 兼容可能的landmarks/objects格式，如果模型输出不是严格按照要求
            elif "box_2d" in item:
                x1, y1, x2, y2 = item["box_2d"]
                bboxes.append([x1, y1, x2, y2])
                label = item.get("label", f"bbox_{len(bboxes)}")
                labels.append(label)
        
        return bboxes, labels
        
    except Exception as e:
        print(f"Error decoding JSON bbox: {e}")
        return [], []

# 1. 加载模型与处理器 -------------------------------------------------------------
model = Qwen3VLForConditionalGeneration.from_pretrained(
    # "Qwen/Qwen2.5-VL-3B-Instruct",   # 换成你真实路径
    # "Qwen/Qwen3-VL-4B-Instruct",
    "D:/yzj/DeepSeek-R1/finetune/model/model_output_qwen3_reallybetter/face_landmark_model",
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
# processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")
processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-4B-Instruct")
# 2. 构造提示词 (修改为要求输出 bbox) -----------------------------------------------
system_prompt = ""
# 修改后的 user_prompt，要求输出边界框
user_prompt = (
        f"Detect the ** Eyebrows ** of the human face and output the loose bounding box which fully include the target but not too tight. "
        "The bounding box format is [x1, y1, x2, y2]. "
        "You must reply **only** with the exact format below, no extra keys, no explanation:\n"
        '```json\n[{"bbox_2d": [x1, y1, x2, y2]}]\n```'
    )

# image_path = "./face-recognition/image/test.jpg"
image_path = "./face-recognition/image/3079176108_1.jpg"
# image_path = "./dataset/ibug/ibug/image_014_01.jpg"
# image_path = "./face-recognition/image/image_copy.png"
image = Image.open(image_path).convert("RGB")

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
# 保持不变，假设 process_vision_info 在你的环境中可用
image_inputs, _= process_vision_info(messages, image_patch_size=16, return_video_kwargs=False, return_video_metadata=False)
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=image_inputs, return_tensors="pt", do_resize=False).to(model.device)


# 4. 生成 -------------------------------------------------------------------------
with torch.no_grad():
    generated_ids = model.generate(**inputs, max_new_tokens=600)
generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
raw_output = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

print("模型原始输出:")
print(raw_output)

# 5. 提取 bbox (x1, y1, x2, y2) ---------------------------------------------------
bboxes, labels = decode_json_bbox(raw_output.strip())
if not bboxes:
    raise RuntimeError(f"未能提取到边界框，模型原始输出：{raw_output}")

draw = ImageDraw.Draw(image)

for (x1_norm, y1_norm, x2_norm, y2_norm), label in zip(bboxes, labels):
    # 将归一化坐标 [0, 1000] 转换回实际像素坐标
    x1 = int(x1_norm * 1.0 / 1000 * image.width)
    y1 = int(y1_norm * 1.0 / 1000 * image.height)
    x2 = int(x2_norm * 1.0 / 1000 * image.width)
    y2 = int(y2_norm * 1.0 / 1000 * image.height)
    
    # 确保坐标顺序正确 (x1 < x2, y1 < y2)
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    
    print(f"提取边界框 {label}: ({x1},{y1}) -> ({x2},{y2})")
    
    # 6. 可视化 (绘制矩形框) ----------------------------------------------------------
    # 使用 ImageDraw.rectangle 绘制边界框
    draw.rectangle([x1, y1, x2, y2], outline="lime", width=2)
    
    # 可以在左上角添加标签
    try:
        draw.text((x1, y1 - 10), label, fill="lime")
    except Exception:
        pass # 字体可能不支持，简单跳过

out_path = "./face-recognition/result/output_bbox_4b.png"
os.makedirs(os.path.dirname(out_path), exist_ok=True)
image.save(out_path)
print(f"结果已保存至：{out_path}")