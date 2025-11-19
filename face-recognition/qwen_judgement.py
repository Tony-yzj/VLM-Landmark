from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from PIL import Image, ImageDraw
import torch, re, os, json, random
import numpy as np
from qwen_vl_utils import process_vision_info
from process_point import convert_to_qwen25vl_format, square_crop, global2patch, get_bounding_box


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
    cnt = 0
    
    # 遍历每个样本
    for item in metadata:
        cnt += 1
        # 加载图像
        image_path = item["image_path"]
        if not os.path.exists(image_path):
            continue
            
        # 加载标注 (npy文件)
        try:
            annotation_path = item["landmark_path"]
            if not os.path.exists(annotation_path):
                continue
            annotation_data = np.load(annotation_path, allow_pickle=True).item()
        except:
            # 读取npy文件
            try:
                annotation_data = item["annotation"]
            except:
                print(f"未找到标注数据!")
                exit(1)
            
        bbox = annotation_data["bbox"]  # [x_min, y_min, x_max, y_max]
        landmarks = annotation_data["landmarks"]  # [[x1,y1], [x2,y2], ...]
        
        # 获取图像尺寸
        width = item["width"]
        height = item["height"]

        try:
            img = Image.open(image_path).convert('RGB')
            img.verify()  # 验证图像完整性
        except Exception as e:
            print(f"图像加载失败: {image_path}, 错误: {e}")
            # 使用默认图像替代
            img = Image.new('RGB', (448, 448), (255, 255, 255))

        # 根据bounding box裁剪人脸区域
        # 1. 先做正方形 crop（256×256）
        bbox = get_bounding_box(landmarks)
        patch, nx1, ny1, scale = square_crop(img, bbox, pad=0.25, out_size=256)

        # 2. 把 68 点全局坐标映射到 patch 坐标
        landmarks = global2patch(landmarks, nx1, ny1, scale)

        # 3. 后面全用 patch 坐标 & patch 图
        width = height = 256
        img = patch

        # landmarks = convert_to_qwen25vl_format(landmarks, height, width)
        for lm in landmarks:
            lm[0] = lm[0] / width * 1000
            lm[1] = lm[1] / height * 1000
            landmarks[landmarks.index(lm)] = [round(lm[0]), round(lm[1])]

        sample = {
            "image": img,
            "width": width,
            "height": height,
            "annotation": landmarks,
        }
        
        dataset.append(sample)

    random.shuffle(dataset)
    # 添加空数据集检查
    if len(dataset) == 0:
        raise ValueError("数据集为空，请检查metadata.json和标注文件路径")
    
    return dataset

# 1. 加载模型与处理器 -------------------------------------------------------------
model = Qwen3VLForConditionalGeneration.from_pretrained(
    # "Qwen/Qwen2.5-VL-3B-Instruct",   # 换成你真实路径
    "Qwen/Qwen3-VL-4B-Instruct",
    # "D:/yzj/DeepSeek-R1/finetune/model/model_output/face_landmark_model",
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
# processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")
processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-4B-Instruct")
# 2. 构造提示词 -------------------------------------------------------------------
system_prompt = ""
# user_prompt = (
#     f"""point to mouth corners of the human face, output the coordinates in JSON format."""
# )

sample = prepare_dataset(metadata_path="./dataset/ibug/train.json")

id = 3
pt_id = 48
landmarks = sample[id]["annotation"]
image = sample[id]["image"]
user_prompt = (
        f"Does Point({landmarks[pt_id][0]}, {landmarks[pt_id][1]}) point to the {FACIAL_LANDMARKS_MAPPING[pt_id]} of the human face? "
        "Use the viewer's perspective for 'left' and 'right'. "
        "You must reply **only** with yes or no, reason and predict the NME with float number."
    )

print(user_prompt)

# image_path = "./face-recognition/image/test.jpg"
# image_path = "./face-recognition/image/3079176108_1.jpg"
# # image_path = "./dataset/ibug/ibug/image_014_01.jpg"
# image = Image.open(image_path).convert("RGB")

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


# 4. 生成 -------------------------------------------------------------------------
with torch.no_grad():
    generated_ids = model.generate(**inputs, max_new_tokens=600)
generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
raw_output = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

print("模型原始输出:")
print(raw_output)

points = [landmarks[pt_id]]
labels = [FACIAL_LANDMARKS_MAPPING[pt_id]]
for (x, y), label in zip(points, labels):
    x = int(x * 1.0 / 1000 * image.width)
    y = int(y * 1.0 / 1000 * image.height)
    print(f"提取坐标 {label}: ({x:04d},{y:04d})")
    # 6. 可视化 -----------------------------------------------------------------------
    draw = ImageDraw.Draw(image)
    r = 3
    draw.ellipse([x-r, y-r, x+r, y+r], fill="red", outline="red")

out_path = "./face-recognition/result/output_judge.png"
os.makedirs(os.path.dirname(out_path), exist_ok=True)
image.save(out_path)
print(f"结果已保存至：{out_path}")