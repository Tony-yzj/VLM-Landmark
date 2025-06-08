import os
import json
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch import nn
import torch.nn.functional as F
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoImageProcessor,
    AutoConfig
)

# ------------------ 配置参数 ------------------
DATASET_ROOT = "./finetune/face_dataset/"
BATCH_SIZE = 2  # 根据显存调整
NUM_EPOCHS = 50
LEARNING_RATE = 1e-5
WINDOW_SIZE = 14
IMAGE_SIZE = 448  # 必须与Qwen-VL输入尺寸一致
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------ 数据集类 ------------------
class FaceDataset(Dataset):
    def __init__(self, meta_path):
        with open(meta_path, 'r') as f:
            self.meta = json.load(f)
        self.image_processor = AutoImageProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
        
        # 数据增强管道
        self.aug = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=15, p=0.3),
            A.RandomResizedCrop(
                size=[IMAGE_SIZE, IMAGE_SIZE],
                scale=(0.7, 1.0),
                ratio=(0.8, 1.2),
            ),
            A.ColorJitter(0.2, 0.2, 0.2, 0.1, p=0.5),
            A.CoarseDropout(max_holes=8, max_height=32, max_width=32, p=0.3),
            ToTensorV2()
        ], bbox_params=A.BboxParams(format='pascal_voc'), 
           keypoint_params=A.KeypointParams(format='xy', remove_invisible=False))

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, idx):
        item = self.meta[idx]
        
        # 加载原始图像
        img = np.array(Image.open(item['image_path']).convert('RGB'))
        h, w = item['height'], item['width']
        
        # 加载标注
        ann = np.load(item['landmark_path'], allow_pickle=True).item()
        bbox = ann['bbox']  # [x1,y1,x2,y2] 归一化坐标
        keypoints = ann['landmarks']  # 68个关键点
        
        # 转换为像素坐标
        pixel_bbox = [bbox[0]*w, bbox[1]*h, bbox[2]*w, bbox[3]*h]
        pixel_keypoints = [[kp[0]*w, kp[1]*h] for kp in keypoints]
        
        # 应用增强
        transformed = self.aug(
            image=img,
            bboxes=[bbox],
            keypoints=keypoints
        )
        
        transformed['bboxes'][0] = [transformed['bboxes'][0][0]*w, transformed['bboxes'][0][1]*h, transformed['bboxes'][0][2]*w, transformed['bboxes'][0][3]*h]  # 取第一个bbox
        transformed['keypoints'] = [[kp[0]*w, kp[1]*h] for kp in transformed['keypoints']]
        # 生成注意力引导掩码
        mask = self._create_attention_mask(
            transformed['bboxes'][0],
            transformed['image'].shape[:2]
        )
        
        # 处理为模型输入
        inputs = self.image_processor(
            transformed['image'], 
            return_tensors='pt'
        ).pixel_values

        if inputs.dim() == 3:
            inputs = inputs.permute(2, 0, 1) 
        
        return {
            'pixel_values': inputs,
            # 'attention_mask': inputs['attention_mask'].squeeze(),
            'bbox_mask': mask,
            'keypoints': torch.tensor(transformed['keypoints']).float().flatten()  # [136]
        }

    def _create_attention_mask(self, bbox, img_shape):
        """生成基于bbox的高斯注意力掩码"""
        h, w = img_shape[:2]
        patch_size = 14  # Qwen-VL的patch尺寸
        feat_h, feat_w = h//patch_size, w//patch_size
        
        # 生成网格
        y = torch.linspace(0, h, feat_h)
        x = torch.linspace(0, w, feat_w)
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        
        # 计算高斯分布
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        sigma_x = (x2 - x1) / 4
        sigma_y = (y2 - y1) / 4
        
        gauss = torch.exp(-(
            ((xx - cx)**2)/(2*sigma_x**2) + 
            ((yy - cy)**2)/(2*sigma_y**2)
        ))
        return gauss.float()

def _generate_dynamic_mask(self, keypoints, img_shape):
        """基于关键点密度生成动态注意力热图 """
        grid_size = WINDOW_SIZE
        feat_h, feat_w = img_shape[0]//grid_size, img_shape[1]//grid_size
        density = np.zeros((feat_h, feat_w))
        
        for x, y in keypoints:
            i, j = int(y*feat_h), int(x*feat_w)
            if 0 <= i < feat_h and 0 <= j < feat_w:
                density[i,j] += 1
                
        density = np.log1p(density)  # 非线性增强
        return torch.from_numpy(density / density.max()).float()

def get_num_heads(config):
    if hasattr(config.vision_config, "encoder"):
        return config.vision_config.encoder.num_attention_heads  # 层级化编码器配置
    elif hasattr(config.vision_config, "window_attention_config"):
        return config.vision_config.window_attention_config.num_heads  # 窗口注意力配置
    else:
        return 16
# ------------------ 动态路由模块 ------------------
class DynamicRouter(nn.Module):
    def __init__(self, hidden_size, num_heads):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.Linear(256, num_heads)
        )
        
    def forward(self, x):
        """生成动态头权重 """
        spatial_avg = x.mean(dim=[2,3])  # [B, C]
        return torch.sigmoid(self.mlp(spatial_avg))  # [B, H]
    
class MultiScaleFusion(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.scale_convs = nn.ModuleList([
            nn.Conv2d(config.hidden_size, config.hidden_size//4, 3, padding=1)
            for _ in range(3)
        ])
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(config.hidden_size, config.hidden_size//8, 1),
            nn.ReLU(),
            nn.Conv2d(config.hidden_size//8, config.hidden_size, 1),
            nn.Sigmoid()
        )
    
    def forward(self, features):
        """多尺度特征融合 """
        scaled = [conv(f) for conv, f in zip(self.scale_convs, features)]
        weights = self.channel_attn(torch.cat(scaled, dim=1))
        return sum([w*s for w, s in zip(weights.split(1,dim=1), scaled)])
    
# ------------------ 自定义模型 ------------------
class FaceAwareQwenVL(Qwen2_5_VLForConditionalGeneration):
    def __init__(self, config):
        super().__init__(config)
        
        # 动态路由 
        self.router = DynamicRouter(
            config.vision_config.hidden_size,
            get_num_heads(config)
        )
        
        # 多尺度融合 
        self.multiscale_fusion = MultiScaleFusion(config.vision_config)
        
        # 窗口注意力参数 
        self.window_attn_bias = nn.Parameter(
            torch.zeros(1, get_num_heads(config), WINDOW_SIZE, WINDOW_SIZE)
        )
        
        self.gradient_checkpointing_enable()

    def forward(self, pixel_values, density_mask=None, **kwargs):
        if pixel_values.dim() == 3:
            pixel_values = pixel_values.unsqueeze(0)  # 单个样本增加批次维度
        
        if pixel_values.dim() == 4:
            if pixel_values.size(1) == 3:  # 通道位置正确
                B, C, H, W = pixel_values.shape
            else:  # 处理通道位置错误
                pixel_values = pixel_values.permute(0, 3, 1, 2)
                B, C, H, W = pixel_values.shape
        else:
            raise ValueError(f"Invalid input shape: {pixel_values.shape}")
    
        # 窗口注意力增强 
        B, C, H, W = pixel_values.shape
        num_windows = (H // WINDOW_SIZE) * (W // WINDOW_SIZE)
        
        # 重组为窗口序列
        x = pixel_values.view(B, C, H//WINDOW_SIZE, WINDOW_SIZE, W//WINDOW_SIZE, WINDOW_SIZE)
        x = x.permute(0,2,4,3,5,1).reshape(B*num_windows, WINDOW_SIZE*WINDOW_SIZE, C)
        
        # 注入窗口偏置
        window_bias = self.window_attn_bias.expand(B*num_windows, -1, -1, -1)
        
        # 动态路由 
        route_weights = self.router(pixel_values.mean(dim=[2,3]))  # [B, H]
        
        vision_outputs = self.vision_model(
            pixel_values=x,
            attention_bias=window_bias,
            route_weights=route_weights,
            output_attentions=True,
            **kwargs
        )
        
        # 多尺度特征融合 
        fused_features = self.multiscale_fusion([
            vision_outputs.hidden_states[-4],
            vision_outputs.hidden_states[-2],
            vision_outputs.last_hidden_state
        ])
        
        return super().forward(
            pixel_values=fused_features,
            **kwargs
        )

# ------------------ 训练组件 ------------------
class FaceLoss(nn.Module):
    def __init__(self):
        super().__init__()
        
    def forward(self, outputs, batch):
        # 关键点回归损失
        kp_pred = outputs.logits[:, :136]  # 前136维度对应68个关键点
        kp_loss = F.smooth_l1_loss(kp_pred, batch['keypoints'])
        
        # 注意力引导损失
        attn_loss = 0
        for layer_attn in outputs.vision_outputs.attentions[-4:]:  # 取最后4层
            avg_attn = layer_attn.mean(dim=1)  # [B, H, S, S]
            mask = batch['bbox_mask'].unsqueeze(1)  # 扩展维度匹配注意力头
            attn_loss += 1 - (avg_attn * mask).sum() / avg_attn.sum()
        
        return 0.7*kp_loss + 0.3*attn_loss

class DynamicFaceLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.kl_loss = nn.KLDivLoss(reduction='batchmean')
        
    def forward(self, outputs, batch):
        # 关键点回归
        kp_pred = outputs.logits[:, :136]
        kp_loss = F.smooth_l1_loss(kp_pred, batch['keypoints'])
        
        # 动态注意力对齐 
        attn_maps = outputs.vision_outputs.attentions[-1].mean(dim=1)  # [B, H, W]
        attn_loss = self.kl_loss(
            F.log_softmax(attn_maps.flatten(1), dim=-1),
            F.softmax(batch['density_mask'].flatten(1), dim=-1)
        )
        
        # 多尺度一致性 
        features = outputs.vision_outputs.hidden_states[-3:]
        consist_loss = sum([F.mse_loss(f1, f2) for f1,f2 in zip(features[:-1], features[1:])])
        
        return 0.5*kp_loss + 0.3*attn_loss + 0.2*consist_loss

# ------------------ 渐进解冻训练 ------------------
def freeze_layers(model, epoch):
    if epoch < 5:  # 前5epoch冻结底层
        for param in model.vision_model.encoder.layers[:-4].parameters():
            param.requires_grad = False
    elif 5 <= epoch < 15:  # 逐步解冻
        for layer in model.vision_model.encoder.layers[-4:-2]:
            for param in layer.parameters():
                param.requires_grad = True
    else:  # 全解冻
        for param in model.parameters():
            param.requires_grad = True
# ------------------ 训练循环 ------------------
def train():
    # 数据加载
    train_set = FaceDataset(os.path.join(DATASET_ROOT, "train.json"))
    train_loader = DataLoader(
        train_set, 
        batch_size=BATCH_SIZE,
        shuffle=True,
        pin_memory=True,
        num_workers=4
    )
    
    # 模型加载
    config = AutoConfig.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
    config.use_cache = False
    config.vision_config.window_size = WINDOW_SIZE
    model = FaceAwareQwenVL.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct",
        config=config,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.to(device)
    
    # 优化器
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS*len(train_loader))
    
    # 训练循环
    for epoch in range(NUM_EPOCHS):
        model.train()
        total_loss = 0
        
        for batch_idx, batch in enumerate(train_loader):
            # 数据转移到GPU
            pixel_values = batch['pixel_values'].to(device, dtype=torch.bfloat16)
            bbox_mask = batch['bbox_mask'].to(device)
            keypoints = batch['keypoints'].to(device)
            
            # 前向传播
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                outputs = model(
                    pixel_values=pixel_values,
                    bbox_mask=bbox_mask,
                    labels=keypoints  # 使用关键点作为标签
                )
                loss = FaceLoss()(outputs, batch)
            
            with torch.amp.autocast(dtype=torch.bfloat16):
                outputs = model(
                    pixel_values=pixel_values,
                    density_mask=batch['density_mask'],
                    labels=keypoints
                )
            
            # 梯度累积策略
            loss = loss / 2  # 假设梯度累积步长为2
            loss.backward()
            
            if batch_idx % 2 == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
            
            # # 反向传播
            # loss.backward()
            # torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            # optimizer.step()
            # scheduler.step()
            # optimizer.zero_grad()
            
            total_loss += loss.item()
            
            # 每50步打印日志
            if batch_idx % 50 == 0:
                print(f"Epoch {epoch+1}/{NUM_EPOCHS} | Step {batch_idx} | Loss: {loss.item():.4f}")
                
        # 保存检查点
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }, f"checkpoint_epoch_{epoch+1}.pt")

if __name__ == "__main__":
    train()