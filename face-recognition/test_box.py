import cv2
import numpy as np

def vis_bbox(img_path, bbox, out='vis_bbox.jpg'):
    """
    bbox: list/tuple  [xmin, ymin, xmax, ymax]  4 个整数
    """
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(img_path)

    xmin, ymin, xmax, ymax = map(int, bbox)

    # 画框
    cv2.rectangle(img, (xmin, ymin), (xmax, ymax),
                  color=(0, 255, 0), thickness=2)

    # 把 4 个值写在框上方
    txt = f'{xmin} {ymin} {xmax} {ymax}'
    cv2.putText(img, txt, (xmin, ymin-7),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    cv2.imwrite(out, img)
    print(f'saved -> {out}')


# ---------------- 测试 ----------------
if __name__ == '__main__':
    img = "./dataset/ibug/ibug/image_014_01.jpg"
    # 对应官方 bbox（4 个值）
    box = [
        483,
        204,
        558,
        277
      ]
    vis_bbox(img, box)