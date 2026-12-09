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
    """Map Qwen-VL coordinates back to the original image.

    Supply coordinates after smart_resize, the original height and width,
    and the same resize factor and pixel limits used for the forward transform.
    The result is a list of integer coordinate pairs in the original image."""
    new_height, new_width = smart_resize(orig_height, orig_width,
                                         factor, min_pixels, max_pixels)
    scale_w = orig_width / new_width
    scale_h = orig_height / new_height

    orig_points = []
    for x_new, y_new in resized_points:
        x = round(x_new * scale_w)
        y = round(y_new * scale_h)
        # Clamp to the original image bounds.
        x = max(0, min(x, orig_width - 1))
        y = max(0, min(y, orig_height - 1))
        orig_points.append((x, y))
    return orig_points

def get_bounding_box(points, is_expand = False, expand_ratio = 0.2, image = None, vertical_ratio = 0.2, horizontal_ratio = 0.2):
    x_coords = [p[0] for p in points]
    y_coords = [p[1] for p in points]
    x_min, x_max = min(x_coords), max(x_coords)
    y_min, y_max = min(y_coords), max(y_coords)
    if is_expand :
        box_width = x_max - x_min
        box_height = y_max - y_min
        x_min = max(0, int(x_min - box_width * horizontal_ratio))
        y_min = max(0, int(y_min - box_height * vertical_ratio))
        x_max = min(image[0], int(x_max + box_width * horizontal_ratio))
        y_max = min(image[1], int(y_max + box_height * vertical_ratio))
    return (x_min, y_min, x_max, y_max)

BBOX_MAPPING = {
    8:  [0, 17],                    
    17: [17, 27],      
    21: [17, 27],      
    22: [17, 27],     
    26: [17, 27],     
    27: [27, 36],          
    33: [27, 36],                    
    36: [36, 48],       
    39: [36, 48],       
    42: [36, 48],      
    45: [36, 48],      
    48: [48, 68],           
    51: [48, 68],            
    54: [48, 68],          
    57: [48, 68],            
}
def get_specific_bbox(gt_landmarks, target_idx, is_expand = False, image = None, vertical_ratio = 0.6, horizontal_ratio = 0.2):
    target_range = BBOX_MAPPING[target_idx]
    points = gt_landmarks[target_range[0]:target_range[1]]
    x_coords = [p[0] for p in points]
    y_coords = [p[1] for p in points]
    x_min, x_max = min(x_coords), max(x_coords)
    y_min, y_max = min(y_coords), max(y_coords)
    # scale 
    if is_expand :
        box_width = x_max - x_min
        box_height = y_max - y_min
        x_min = max(0, int(x_min - box_width * horizontal_ratio))
        y_min = max(0, int(y_min - box_height * vertical_ratio))
        x_max = min(image[0], int(x_max + box_width * horizontal_ratio))
        y_max = min(image[1], int(y_max + box_height * vertical_ratio))
        bbox_final = (x_min, y_min, x_max, y_max)
    return (x_min, y_min, x_max, y_max)

# ---------- Cropping and coordinate transforms ----------
def square_crop(img, bbox, pad=0.25, out_size=256):
    """Crop a square patch from an original-image bounding box.

    Pass the box as [xmin, ymin, xmax, ymax]. Return the resized patch,
    its top-left offset in the original image, and its original side length."""
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    s = round(max(x2 - x1, y2 - y1) * (1 + pad))
    nx1, ny1 = round(cx - s/2), round(cy - s/2)
    # Shift the square back inside the image when possible.  PIL pads
    # out-of-image crop regions with black pixels, which creates artificial
    # borders that hurt landmark training and evaluation.
    w, h = img.size
    if s <= w:
        nx1 = min(max(0, nx1), w - s)
    else:
        nx1 = 0
    if s <= h:
        ny1 = min(max(0, ny1), h - s)
    else:
        ny1 = 0
    nx2, ny2 = nx1 + s, ny1 + s
    patch = img.crop((nx1, ny1, nx2, ny2)).resize((out_size, out_size), Image.BILINEAR)
    return patch, nx1, ny1, s          # Return the offset and scale for coordinate transforms.


def global2patch(pts, nx1, ny1, scale, out_size=256):
    """Map original-image points into the square crop."""
    pts = np.array(pts, dtype=np.float32)
    pts[:, 0] = (pts[:, 0] - nx1) / scale * out_size
    pts[:, 1] = (pts[:, 1] - ny1) / scale * out_size
    # assert np.all(pts >= -1) and np.all(pts <= 257), "Mapped coordinates are out of bounds"
    return np.round(pts).astype(int).tolist()

def patch2global(pts_patch, nx1, ny1, scale):
    """Map square-crop points into the original image.

    pts_patch contains the crop coordinates. nx1 and ny1 give the original
    position of the crop's top-left corner, and scale gives its side length.
    The last three values come from square_crop."""
    pts = np.array(pts_patch, dtype=np.float32)
    # Rescale coordinates to the original crop size.
    pts[:, 0] = pts[:, 0] / 256.0 * scale + nx1
    pts[:, 1] = pts[:, 1] / 256.0 * scale + ny1
    return np.round(pts).astype(int).tolist()

def simple_crop(img, bbox):
    """Crop the bounding box given as [xmin, ymin, xmax, ymax] in original pixels."""
    x1, y1, x2, y2 = bbox
    patch = img.crop((x1, y1, x2, y2))
    return patch

def simple_global2patch(pts, x1, y1):
    """Map original-image coordinates into a crop by subtracting its offset."""
    pts = np.array(pts, dtype=np.float32)
    pts[:, 0] = pts[:, 0] - x1
    pts[:, 1] = pts[:, 1] - y1
    return np.round(pts).astype(int).tolist()

def simple_patch2global(pts_patch, x1, y1):
    """Map crop coordinates back to the original image by adding its offset."""
    pts = np.array(pts_patch, dtype=np.float32)
    pts[:, 0] = pts[:, 0] + x1
    pts[:, 1] = pts[:, 1] + y1
    return np.round(pts).astype(int).tolist()
