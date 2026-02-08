import os
import json
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.decomposition import PCA
from process_point import smart_resize, convert_to_qwen25vl_format, get_bounding_box, square_crop, global2patch

# ------------------ 配置 ------------------
DATASET_ROOT = "./dataset/ibug"
METADATA_PATH = os.path.join(DATASET_ROOT, "train.json")
EVAL_METADATA_PATH = os.path.join(DATASET_ROOT, "eval.json")  # 你按实际改名字
OUT_SIZE = 512
CONTROL_POINT_COUNT = 21  # 15, 21, or 25
ANCHOR_INDICES_15 = [8, 17, 21, 22, 26, 27, 33, 36, 39, 42, 45, 48, 51, 54, 57]
ANCHOR_INDICES_21 = [
    0, 4, 8, 12, 16,              # jawline anchors (reduced)
    17, 21, 22, 26,               # brows
    27, 31, 33, 35,               # nose
    36, 39, 42, 45,               # eyes
    48, 51, 54, 57                # mouth
]
ANCHOR_INDICES_25 = [
    0, 2, 4, 6, 8, 10, 12, 14, 16,  # jawline anchors
    17, 21, 22, 26,                 # brows
    27, 31, 33, 35,                 # nose
    36, 39, 42, 45,                 # eyes
    48, 51, 54, 57                  # mouth
]

if CONTROL_POINT_COUNT == 15:
    ANCHOR_INDICES = ANCHOR_INDICES_15
elif CONTROL_POINT_COUNT == 21:
    ANCHOR_INDICES = ANCHOR_INDICES_21
elif CONTROL_POINT_COUNT == 25:
    ANCHOR_INDICES = ANCHOR_INDICES_25
else:
    raise ValueError("CONTROL_POINT_COUNT must be 15, 21, or 25")
PCA_DIM = 40
BATCH_SIZE = 256
EPOCHS = 2000
LR = 1e-3
ANCHOR_NOISE = 0.01
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUTPUT_DIR = f"./model/geometry_{CONTROL_POINT_COUNT}"
def compute_nme(pred, gt):
    """
    pred, gt: (B,68,2) in [0,1000] coordinate
    return: mean NME (float)
    """
    # inter-ocular distance using outer eye corners 36 and 45
    d = torch.norm(gt[:, 36] - gt[:, 45], dim=1)  # (B,)
    d = torch.clamp(d, min=1e-6)  # avoid division by 0

    per_point = torch.norm(pred - gt, dim=2)      # (B,68)
    nme = (per_point.mean(dim=1) / d)             # (B,)
    return nme.mean().item()


# ------------------ Dataset ------------------
class GeometryDataset(Dataset):
    def __init__(self, metadata_path):
        self.landmarks_all = []
        metadata = json.load(open(metadata_path, "r", encoding="utf-8"))

        for item in metadata:
            # -------- image path --------
            image_path = item.get("image_path", None)
            if image_path is None:
                continue
            if not os.path.isabs(image_path):
                image_path = os.path.join(DATASET_ROOT, image_path)
            if not os.path.exists(image_path):
                continue

            # -------- landmark path --------
            annotation_data = None
            lm_path = item.get("landmark_path", None)
            if lm_path is not None:
                if not os.path.isabs(lm_path):
                    lm_path = os.path.join(DATASET_ROOT, lm_path)
                if os.path.exists(lm_path):
                    try:
                        annotation_data = np.load(lm_path, allow_pickle=True).item()
                    except Exception:
                        annotation_data = None

            # fallback: annotation inline
            if annotation_data is None:
                annotation_data = item.get("annotation", None)
                if annotation_data is None:
                    continue

            if "landmarks" not in annotation_data:
                continue

            landmarks = annotation_data["landmarks"]

            # -------- load image (for crop params) --------
            try:
                img = Image.open(image_path).convert("RGB")
            except Exception:
                continue

            bbox = get_bounding_box(landmarks)

            # ⚠️ 确保 square_crop 的 out_size = OUT_SIZE
            _, nx1, ny1, scale = square_crop(img, bbox, out_size=OUT_SIZE)

            # ✅ 只做一次 global2patch
            landmarks = global2patch(landmarks, nx1, ny1, scale, OUT_SIZE)

            # ✅ 转 numpy
            landmarks = np.asarray(landmarks, dtype=np.float32)

            # ✅ shape check
            if landmarks.shape != (68, 2):
                continue

            # ✅ normalize to [0,1000]
            landmarks[:, 0] = landmarks[:, 0] / OUT_SIZE * 1000.0
            landmarks[:, 1] = landmarks[:, 1] / OUT_SIZE * 1000.0

            # ✅ append !!!
            self.landmarks_all.append(landmarks)

        self.landmarks_all = np.asarray(self.landmarks_all, dtype=np.float32)
        print("GeometryDataset loaded:", len(self.landmarks_all))

    def __len__(self):
        return len(self.landmarks_all)

    def __getitem__(self, idx):
        full = self.landmarks_all[idx]          # (68,2)
        anchor = full[ANCHOR_INDICES]           # (15,2)
        return torch.from_numpy(anchor), torch.from_numpy(full)

# ------------------ Model ------------------
class GeometryHead(nn.Module):
    def __init__(self, num_anchor=15, pca_dim=PCA_DIM):
        super().__init__()
        in_dim = num_anchor * 2

        # 输出 PCA 系数（主形状）
        self.coeff_net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, pca_dim),
        )

        # 输出 68x2 residual（细节修正）
        self.res_net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 68 * 2),
        )

        # 可选：让 residual 初始更“保守”（更稳）
        nn.init.zeros_(self.res_net[-1].weight)
        nn.init.zeros_(self.res_net[-1].bias)

    def forward(self, anchor):
        x = anchor.view(anchor.size(0), -1)
        coeff = self.coeff_net(x)                 # (B, K)
        residual = self.res_net(x).view(-1, 68, 2) # (B, 68, 2)
        return coeff, residual


@torch.no_grad()
def evaluate(model, pca_mean, pca_comp, eval_loader, noise=0.0):
    model.eval()
    total_nme = 0.0
    total = 0

    for anchor, gt in eval_loader:
        anchor = anchor.to(DEVICE).float() / 1000.0
        gt = gt.to(DEVICE).float()

        # 可选：模拟 VLM anchor 误差
        if noise > 0:
            before = anchor.clone()
            anchor = anchor + torch.randn_like(anchor) * noise
            print("debug noise mean abs:", (anchor-before).abs().mean().item())


        coeff, residual = model(anchor)
        pca_shape = (coeff @ pca_comp + pca_mean).view(-1,68,2)
        pred = (pca_shape + residual) * 1000.0  # back to [0,1000]


        batch_nme = compute_nme(pred, gt)
        bs = anchor.size(0)
        total_nme += batch_nme * bs
        total += bs

    return total_nme / max(total, 1)

# ------------------ Training ------------------
def train():
    print(f"Using device: {DEVICE}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    dataset = GeometryDataset(METADATA_PATH)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    eval_dataset = GeometryDataset(EVAL_METADATA_PATH)
    eval_loader = DataLoader(eval_dataset, batch_size=BATCH_SIZE, shuffle=False)
    print(f"Total samples: {len(dataset)}")

    # PCA
    all_flat = dataset.landmarks_all.reshape(len(dataset), -1) / 1000.0
    pca = PCA(n_components=PCA_DIM)
    pca.fit(all_flat)
    pca_mean = torch.tensor(pca.mean_, device=DEVICE)
    pca_comp = torch.tensor(pca.components_, device=DEVICE)

    # model
    model = GeometryHead(num_anchor=len(ANCHOR_INDICES), pca_dim=PCA_DIM).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        total_loss = 0.0
        model.train()

        for anchor, gt in loader:
            # 统一到 0-1
            anchor = anchor.to(DEVICE).float() / 1000.0
            gt = gt.to(DEVICE).float() / 1000.0

            # 加噪声（在 0-1 尺度上）
            anchor = anchor + torch.randn_like(anchor) * ANCHOR_NOISE

            # forward
            coeff, residual = model(anchor)

            # PCA decode（主形状）
            pca_shape = (coeff @ pca_comp + pca_mean).view(-1, 68, 2)

            # 最终预测：主形状 + 细节
            pred = pca_shape + residual

            loss = F.l1_loss(pred, gt)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        if epoch % 10 == 0:
            nme_gt_anchor = evaluate(model, pca_mean, pca_comp, eval_loader, noise=0.0)
            nme_noisy_anchor = evaluate(model, pca_mean, pca_comp, eval_loader, noise=ANCHOR_NOISE)
            print(f"Eval NME (GT anchor): {nme_gt_anchor*100:.2f}% | (Noisy anchor): {nme_noisy_anchor*100:.2f}%")
            print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {total_loss/len(loader):.5f}")

    torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "geometry_head.pth"))
    np.save(os.path.join(OUTPUT_DIR, "pca_mean.npy"), pca.mean_)
    np.save(os.path.join(OUTPUT_DIR, "pca_components.npy"), pca.components_)

    print(f"Saved geometry head & PCA to {OUTPUT_DIR}")

if __name__=="__main__":
    train()
