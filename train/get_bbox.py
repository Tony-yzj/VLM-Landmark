from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info # 假设这个工具函数在你的环境中可用
from PIL import Image, ImageDraw
import torch, re, os, json

BBOX_MAPPING = {
    8: "Chin",                    
    17: "Eyebrows",      
    21: "Eyebrows",      
    22: "Eyebrows",     
    26: "Eyebrows",     
    27: "Nose",          
    33: "Nose",                    
    36: "Eyebrows",       
    39: "Eyebrows",       
    42: "Eyebrows",      
    45: "Eyebrows",      
    48: "Mouth",           
    51: "Mouth",            
    54: "Mouth",          
    57: "Mouth",            
}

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
        # 尝试直接提取四个数字
        bboxes = re.findall(r'\[(\d+), (\d+), (\d+), (\d+)\]', text)
        if bboxes: return bboxes
        print(f"Error decoding JSON bbox: {e}")
        return [], []

def get_bbox(model, processor, image_path: str, target_id: int):
    # 2. 构造提示词 (修改为要求输出 bbox) -----------------------------------------------
    system_prompt = ""
    # 修改后的 user_prompt，要求输出边界框
    user_prompt = (
            f"Detect the ** {BBOX_MAPPING[target_id]} ** of the human face and output the bounding boxs. "
            "The bounding box format is [x1, y1, x2, y2]. "
            "** Make sure you only output one bounding box for the target **. "
            "You must reply **only** with the exact format below, no extra keys, no explanation:\n"
            '```json\n[{"bbox_2d": [x1, y1, x2, y2]}]\n```'
        )

    image = Image.open(image_path).convert("RGB")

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
        generated_ids = model.generate(**inputs, max_new_tokens=64)
    generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
    raw_output = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    # print("模型原始输出:")
    # print(raw_output)

    # 5. 提取 bbox (x1, y1, x2, y2) ---------------------------------------------------
    bboxes, labels = decode_json_bbox(raw_output.strip())
    if not bboxes:
        raise RuntimeError(f"未能提取到边界框，模型原始输出：{raw_output}")
    
    box_results = []
    for (x1_norm, y1_norm, x2_norm, y2_norm), label in zip(bboxes, labels):
        # 将归一化坐标 [0, 1000] 转换回实际像素坐标
        x1 = int(x1_norm * 1.0 / 1000 * image.width)
        y1 = int(y1_norm * 1.0 / 1000 * image.height)
        x2 = int(x2_norm * 1.0 / 1000 * image.width)
        y2 = int(y2_norm * 1.0 / 1000 * image.height)
        
        # 确保坐标顺序正确 (x1 < x2, y1 < y2)
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)

        box_results.append((x1, y1, x2, y2))

    bbox_final = None
    if len(box_results) > 1:
        # 合并所有边界框
        merged_bbox = (image.width, image.height, 0, 0)
        for (x1, y1, x2, y2) in box_results:
            merged_bbox = (min(merged_bbox[0], x1), min(merged_bbox[1], y1), max(merged_bbox[2], x2), max(merged_bbox[3], y2))
        bbox_final = merged_bbox
    else:
        bbox_final = box_results[0]
    
    # 适当放大边界框
    x1, y1, x2, y2 = bbox_final
    box_width = x2 - x1
    box_height = y2 - y1
    expand_ratio = 0.1  # 放大比例
    x1 = max(0, int(x1 - box_width * expand_ratio))
    y1 = max(0, int(y1 - box_height * expand_ratio))
    x2 = min(image.width, int(x2 + box_width * expand_ratio))
    y2 = min(image.height, int(y2 + box_height * expand_ratio))
    bbox_final = (x1, y1, x2, y2)

    return bbox_final