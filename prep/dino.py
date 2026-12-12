"""Mã hoá ảnh camera → đặc trưng DINOv3, đúng như notebook mã hoá đã làm cho dữ liệu train.

Phiên bản đặc trưng: dinov3_splus16_512x256_crop60_pool8x8_v1 (xem navsim_feat/<phiên bản>/meta.json trên Drive):
  jpg 1920 × 1080 → giải mã ở 1/2 → bỏ 60 px trên + 60 px dưới (tính theo ảnh 1080) → bicubic 512 × 256
  → chuẩn hoá ImageNet → DINOv3 ViT-S+/16 → lưới 16 × 32 ô → avg_pool (2, 4) → 8 × 8 = 64 token × 384, fp16.
Dùng ở notebook 06 (NAVSIM v2): ảnh của cảnh tổng hợp (3DGS) chưa có sẵn đặc trưng nên phải mã hoá lại.
Mọi bước phải giữ nguyên, lệch một bước là mô hình "nhìn" ảnh khác lúc train.
"""
import io

import numpy as np
from PIL import Image

ENCODER_ID = "facebook/dinov3-vits16plus-pretrain-lvd1689m"
PHIEN_BAN = "dinov3_splus16_512x256_crop60_pool8x8_v1"
W_IN, H_IN, PATCH, CROP_TB = 512, 256, 16, 60
GW, GH = W_IN // PATCH, H_IN // PATCH          # 32 × 16 ô
POOL = (GH // 8, GW // 8)                      # (2, 4) → 8 × 8 token
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def giai_ma_anh(b):
    """bytes jpg/png → [H_IN, W_IN, 3] uint8. Giống hệt notebook mã hoá (draft 1/2, cắt trên/dưới, bicubic)."""
    im = Image.open(io.BytesIO(b))
    im.draft("RGB", (im.size[0] // 2, im.size[1] // 2))   # chỉ có tác dụng với JPEG
    im = im.convert("RGB")
    w, h = im.size
    c = round(CROP_TB * h / 1080)
    im = im.crop((0, c, w, h - c)).resize((W_IN, H_IN), Image.BICUBIC, reducing_gap=2.0)
    return np.asarray(im, dtype=np.uint8)


class DinoEncoder:
    """Nạp DINOv3 lên GPU (cần quyền tải mô hình trên HuggingFace: token có quyền đọc repo gated)."""

    def __init__(self, hf_token=None, dev="cuda"):
        import torch
        from transformers import AutoModel
        self.torch, self.dev = torch, dev
        self.model = AutoModel.from_pretrained(ENCODER_ID, token=hf_token, torch_dtype=torch.float16).to(dev).eval()
        self.n_bo = 1 + int(getattr(self.model.config, "num_register_tokens", 0))   # bỏ [CLS] + register
        self.mean = torch.tensor(MEAN, device=dev, dtype=torch.float16).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=dev, dtype=torch.float16).view(1, 3, 1, 1)

    def __call__(self, anh):
        """anh: uint8 [n, H_IN, W_IN, 3] → fp16 [n, 64, 384] (hàng = 8 dòng × 8 cột, dòng 0 = trên ảnh)."""
        torch = self.torch
        import torch.nn.functional as F
        with torch.inference_mode():
            x = torch.from_numpy(anh).to(self.dev, non_blocking=True).permute(0, 3, 1, 2).half().div_(255)
            x = (x - self.mean) / self.std
            o = self.model(pixel_values=x).last_hidden_state[:, self.n_bo:]
            n, L, D = o.shape
            assert L == GH * GW, f"số ô {L} ≠ {GH}×{GW}"
            o = o.float().reshape(n, GH, GW, D).permute(0, 3, 1, 2)
            o = F.avg_pool2d(o, POOL)
            return o.flatten(2).transpose(1, 2).half().cpu().numpy()


def cosine_rows(a, b):
    """Độ giống cosine trung bình giữa 2 mảng đặc trưng cùng shape [n, 64, D] (để kiểm tra mã hoá lại có khớp)."""
    a = a.astype(np.float32).reshape(-1, a.shape[-1])
    b = b.astype(np.float32).reshape(-1, b.shape[-1])
    num = (a * b).sum(1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8
    return float((num / den).mean())
