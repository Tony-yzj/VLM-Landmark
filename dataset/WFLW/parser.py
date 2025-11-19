import json, cv2, os, tqdm, argparse

def wflw_line2dict(line: str, img_root: str):
    items = line.strip().split()
    # 最后一列一定是图片路径
    img_path_rel = items[-1]
    img_path = os.path.join(img_root, img_path_rel)
    if not os.path.exists(img_path):
        return None

    # 往前取 6 个属性位
    attrs = list(map(int, items[-7:-1]))        # 7 个整数
    # 再往前取 4 个 bbox
    rect = list(map(int, items[-11:-7]))        # 4 个整数
    # 其余 196 个都是关键点
    pts = list(map(float, items[:-11]))         # 196 个浮点
    pts = [[pts[i], pts[i+1]] for i in range(0, 196, 2)]

    h, w = cv2.imread(img_path).shape[:2]
    return {
        "image_path": img_path,
        "width": w,
        "height": h,
        "annotation": {
            "bbox": rect,
            "landmarks": [[int(round(x)), int(round(y))] for x, y in pts],
            "attributes": {
                "pose": attrs[0],
                "expression": attrs[1],
                "illumination": attrs[2],
                "makeup": attrs[3],
                "occlusion": attrs[4],
                "blur": attrs[5],
            }
        }
    }

def convert(txt_file, img_root, out_json):
    with open(txt_file, 'r') as f:
        lines = f.readlines()

    json_list = []
    for line in tqdm.tqdm(lines, desc=f"Processing {os.path.basename(txt_file)}"):
        record = wflw_line2dict(line, img_root)
        if record:                       # 跳过脏数据或缺失图
            json_list.append(record)

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, 'w') as f:
        json.dump(json_list, f, indent=2)
    print(f"Done! {len(json_list)} samples -> {out_json}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--txt",  default="./dataset/WFLW/data/WFLW_annotations/list_98pt_rect_attr_train_test/list_98pt_rect_attr_train.txt")
    parser.add_argument("--root", default="./dataset/WFLW/data/WFLW_images")
    parser.add_argument("--out",  default="./dataset/WFLW/train.json")
    args = parser.parse_args()

    convert(args.txt, args.root, args.out)