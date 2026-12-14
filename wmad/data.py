"""Đọc thư mục dữ liệu do notebook 01 tạo (định dạng trong README), trả từng cảnh cho DataLoader."""
import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import Cfg


def to4_np(traj3):
    return np.concatenate([traj3[..., :2], np.cos(traj3[..., 2:3]), np.sin(traj3[..., 2:3])], -1)


def pool_side(x, n_out):
    """[64, D] (lưới 8 × 8) → [32, D]: trung bình từng cặp hàng (0, 1), (2, 3)… → lưới 4 × 8."""
    if n_out == 64:
        return x
    assert n_out == 32, n_out
    return x.astype(np.float32).reshape(4, 2, 8, -1).mean(1).reshape(32, -1)


class SceneData(Dataset):
    def __init__(self, root, cfg: Cfg, split="train", limit=None):
        self.root, self.cfg = root, cfg
        self.meta = json.load(open(os.path.join(root, "meta.json")))
        ix = np.load(os.path.join(root, "index.npz"))
        want = {"train": 0, "val": 1}.get(split)
        sel = np.arange(len(ix["split"])) if want is None else np.nonzero(ix["split"] == want)[0]
        if limit:
            sel = sel[:limit]
        self.sel = sel
        self.token = ix["token"]
        self.ego, self.gt = ix["ego"], ix["gt"]
        self.row_t, self.row_tm, self.row_fut = ix["row_t"], ix["row_tm"], ix["row_fut"]
        self.frames, self.ok = {}, {}
        for c in cfg.cams:
            p = os.path.join(root, f"frames_{c}.npy")
            if not os.path.exists(p):
                raise FileNotFoundError(f"Thiếu {p}. Chạy lại notebook 01 với {c} trong CAMS_LUU.")
            self.frames[c] = np.load(p, mmap_mode="r")
            self.ok[c] = np.load(os.path.join(root, f"frames_ok_{c}.npy"))
        self.labels = np.load(os.path.join(root, "labels.npy"), mmap_mode="r")
        if self.meta.get("nhan") == "pdm_xap_xi_v1":     # EP bản v1 bị thấp: sửa khi nạp (≈ 130 MB RAM)
            from prep.labels import fix_ep_v1
            self.labels = fix_ep_v1(self.labels).astype(np.float16)
        self.label_mask = np.load(os.path.join(root, "label_mask.npy"))
        self.bev = np.load(os.path.join(root, "bev.npy"), mmap_mode="r")
        self.bev_mask = np.load(os.path.join(root, "bev_mask.npy"))
        self.D = self.frames["CAM_F0"].shape[-1]

    def __len__(self):
        return len(self.sel)

    def _frame(self, cam, row):
        n = self.cfg.tok_per_cam[cam]
        if row < 0 or not self.ok[cam][row]:
            return np.zeros((n, self.D), np.float16), False
        return pool_side(np.asarray(self.frames[cam][row]), n).astype(np.float16), True

    def __getitem__(self, i):
        j = int(self.sel[i])
        parts = []
        for row in (self.row_t[j], self.row_tm[j]):             # thứ tự: [t: cam…][t − 0.5: cam…]
            for c in self.cfg.cams:
                parts.append(self._frame(c, int(row))[0])
        fut, has_fut = self._frame("CAM_F0", int(self.row_fut[j]))
        gt = self.gt[j].astype(np.float32)
        return {
            "img": torch.from_numpy(np.concatenate(parts, 0)),                  # [n_img, 384] fp16
            "ego": torch.from_numpy(self.ego[j].astype(np.float32)),             # [20]
            "gt": torch.from_numpy(gt),                                          # [8, 3]
            "gt4": torch.from_numpy(to4_np(gt).astype(np.float32)),              # [8, 4]
            "fut": torch.from_numpy(fut if has_fut else np.zeros((64, self.D), np.float16)),
            "has_fut": torch.tensor(float(has_fut)),
            "labels": torch.from_numpy(np.asarray(self.labels[j], np.float32)),  # [257, 5]
            "label_mask": torch.from_numpy(self.label_mask[j].astype(np.float32)),
            "bev": torch.from_numpy(np.asarray(self.bev[j], np.float32)),        # [3, 64, 64]
            "bev_mask": torch.from_numpy(self.bev_mask[j].astype(np.float32)),
            "idx": torch.tensor(j),
        }


def trong_so_mau(ds, cfg, gat=5.0, k_gan=16, nguong=0.25, chunk=4096):
    """Trọng số lấy mẫu [len(ds)] cho tập train (f3_v2, cfg.w_mau_re / cfg.w_mau_kho), dùng với WeightedRandomSampler.
    - cảnh rẽ gắt: người lái lệch > gat m sau 4 s → × w_mau_re (rẽ gắt hiếm nên ⑦ ít được học);
    - cảnh khó đặt ngang: trong k_gan quỹ đạo vocab gần người lái nhất, ≥ nguong có nhãn DAC = 0 → × w_mau_kho
      (đặt lệch vài mét là ra khỏi đường: đúng kiểu lỗi "rẽ nhưng ra khỏi đường" của notebook 11).
    → (w [n], {"re": tỉ lệ cảnh rẽ gắt, "kho": tỉ lệ cảnh khó})"""
    sel = ds.sel
    gt = np.asarray(ds.gt[sel], np.float32)
    w = np.ones(len(sel))
    re_ = np.abs(gt[:, -1, 1]) > gat
    w[re_] *= cfg.w_mau_re
    kho = np.zeros(len(sel), bool)
    if cfg.w_mau_kho != 1.0:
        vocab = np.load(os.path.join(ds.root, "vocab.npy"))[None, :, :, :2].astype(np.float32)     # [1, 256, 8, 2]
        co_dac = ds.label_mask[sel, 1] > 0                                                         # cảnh có bản đồ
        for s in range(0, len(sel), chunk):
            e = min(len(sel), s + chunk)
            d = np.linalg.norm(vocab - gt[s:e, None, :, :2], axis=-1).mean(-1)                     # [b, 256]
            gan = np.argpartition(d, k_gan - 1, axis=1)[:, :k_gan]
            dac = np.asarray(ds.labels[sel[s:e]], np.float32)[:, :256, 1]                          # [b, 256]
            kho[s:e] = (np.take_along_axis(dac, gan, 1) < 0.5).mean(1) >= nguong
        kho &= co_dac
        w[kho] *= cfg.w_mau_kho
    return w, {"re": float(re_.mean()), "kho": float(kho.mean())}


def to_device(batch, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
