import math
import numpy as np
from PIL import Image

def smart_resize(
    height: int, width: int, factor: int = 28, min_pixels: int = 56 * 56, max_pixels: int = 14 * 14 * 4 * 1280
):
    """Rescales the image so that the following conditions are met:
    1. Both dimensions (height and width) are divisible by 'factor'.
    2. The total number of pixels is within the range ['min_pixels', 'max_pixels'].
    3. The aspect ratio of the image is maintained as closely as possible.
    """
    if height < factor or width < factor:
        raise ValueError(f"height:{height} or width:{width} must be larger than factor:{factor}")
    elif max(height, width) / min(height, width) > 200:
        raise ValueError(
            f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}"
        )
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar

def convert_to_qwen25vl_format(points, orig_height, orig_width, factor=28, min_pixels=56*56, max_pixels=14*14*4*1280):
    new_height, new_width = smart_resize(orig_height, orig_width, factor, min_pixels, max_pixels)
    scale_w = new_width / orig_width
    scale_h = new_height / orig_height
    
    resized_points = []
    for point in points:
        x, y = point
        x_new = round(x * scale_w)
        y_new = round(y * scale_h)
        
        x_new = max(0, min(x_new, new_width - 1))
        y_new = max(0, min(y_new, new_height - 1))
        
        resized_points.append((x_new, y_new))
    
    return resized_points

def qwen25vl_to_original_points(resized_points, orig_height, orig_width,
                                factor=28, min_pixels=56*56, max_pixels=14*14*4*1280):
    """
    将 Qwen-VL 格式坐标还原到原图坐标系
    参数
    ----
    resized_points: list[tuple(int, int)]  经过 smart_resize 后的坐标
    orig_height, orig_width: int           原图尺寸
    factor/min_pixels/max_pixels: 同正过程
    返回
    ----
    list[tuple(int, int)]  原图坐标
    """
    new_height, new_width = smart_resize(orig_height, orig_width,
                                         factor, min_pixels, max_pixels)
    scale_w = orig_width / new_width
    scale_h = orig_height / new_height

    orig_points = []
    for x_new, y_new in resized_points:
        x = round(x_new * scale_w)
        y = round(y_new * scale_h)
        #  clamp 到原图边界
        x = max(0, min(x, orig_width - 1))
        y = max(0, min(y, orig_height - 1))
        orig_points.append((x, y))
    return orig_points

def get_bounding_box(points):
    x_coords = [p[0] for p in points]
    y_coords = [p[1] for p in points]
    x_min, x_max = min(x_coords), max(x_coords)
    y_min, y_max = min(y_coords), max(y_coords)
    return (x_min, y_min, x_max, y_max)

# ---------- crop & 坐标映射工具 ----------
def square_crop(img, bbox, pad=0.25, out_size=256):
    """
    bbox: [xmin, ymin, xmax, ymax] 原图坐标
    return: 正方形 patch, 新坐标偏移 + 缩放因子
    """
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    s = round(max(x2 - x1, y2 - y1) * (1 + pad))
    nx1, ny1 = round(cx - s/2), round(cy - s/2)
    # 防越界
    nx1, ny1 = max(0, nx1), max(0, ny1)
    nx2, ny2 = nx1 + s, ny1 + s
    patch = img.crop((nx1, ny1, nx2, ny2)).resize((out_size, out_size), Image.BILINEAR)
    return patch, nx1, ny1, s          # 返回偏移 & 缩放供坐标映射


def global2patch(pts, nx1, ny1, scale, out_size=256):
    """把原图坐标映射到 patch 坐标系"""
    pts = np.array(pts, dtype=np.float32)
    pts[:, 0] = (pts[:, 0] - nx1) / scale * out_size
    pts[:, 1] = (pts[:, 1] - ny1) / scale * out_size
    # assert np.all(pts >= -1) and np.all(pts <= 257), "坐标映射后超出边界"
    return np.round(pts).astype(int).tolist()

def patch2global(pts_patch, nx1, ny1, scale):
    """
    将 patch 坐标系下的点还原到原图坐标系
    参数
    ----
    pts_patch: (N,2)  list/array  patch 内坐标（0~256 或 0~out_size）
    nx1, ny1 : float   crop 框左上角在原图的位置（由 square_crop 返回）
    scale    : float   原图 crop 框边长（同 square_crop 返回）
    返回
    ----
    (N,2)  float32  原图坐标
    """
    pts = np.array(pts_patch, dtype=np.float32)
    # 先缩放回实际边长
    pts[:, 0] = pts[:, 0] / 256.0 * scale + nx1
    pts[:, 1] = pts[:, 1] / 256.0 * scale + ny1
    return np.round(pts).astype(int).tolist()