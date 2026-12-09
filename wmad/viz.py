"""Vẽ một cảnh val: BEV đáp án + 256 quỹ đạo vocab, top-16 của ⑦, quỹ đạo được chọn, quỹ đạo người lái; bên phải là BEV ⑧ đoán."""
import numpy as np
import torch

from .data import to_device
from .model import to3

BEV_COLORS = np.array([[192, 57, 43], [217, 130, 43], [150, 156, 166]], np.float32) / 255


def bev_rgb(bev):
    """[3, 64, 64] (0…1) → ảnh RGB; nền nhạt, mặt đường xám, xe đỏ, người cam."""
    img = np.ones((64, 64, 3), np.float32) * np.array([0.91, 0.92, 0.87])
    for ch in (2, 0, 1):
        a = np.clip(bev[ch], 0, 1)[..., None]
        img = img * (1 - a) + BEV_COLORS[ch] * a
    return img


@torch.no_grad()
def plot_scene(model, ds, i, dev, lam=None, ax=None):
    import matplotlib.pyplot as plt
    batch = {k: v.unsqueeze(0) for k, v in ds[i].items()}
    b = to_device(batch, dev)
    model.eval()
    with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
        res = model.infer(b["img"], b["ego"])
        bev_pred = torch.sigmoid(model.bev(res["z"]).float())[0].cpu().numpy()
    best, traj = model.select(res, lam)
    voc = to3(model.vocab).cpu().numpy()
    idx = res["idx"][0].cpu().numpy()
    gt = b["gt"][0].cpu().numpy()
    lab = b["labels"][0].cpu().numpy()
    P = lab[:, 0] * lab[:, 1] * (5 * lab[:, 2] + 5 * lab[:, 3] + 2 * lab[:, 4]) / 12
    k = int(best[0])
    if ax is None:
        fig, ax = plt.subplots(1, 2, figsize=(11, 5.4))
    ext = (-32, 32, -32, 32)                          # trục ngang = −y (trái ở bên trái), trục đứng = x (phía trước ở trên)
    ax[0].imshow(bev_rgb(b["bev"][0].cpu().numpy()), extent=ext)
    for tr in voc:
        ax[0].plot(-tr[:, 1], tr[:, 0], color="#8b97a6", lw=0.4, alpha=0.35)
    for j in idx:
        ax[0].plot(-voc[j, :, 1], voc[j, :, 0], color="#d9822b", lw=1.0)
    ax[0].plot(-gt[:, 1], gt[:, 0], "o--", color="#1f8a5b", ms=3, lw=1.6, label=f"người lái (PDMS≈{P[256]:.2f})")
    ax[0].plot(-voc[k, :, 1], voc[k, :, 0], "o-", color="#c0392b", ms=3, lw=2, label=f"mô hình chọn #{k} (PDMS≈{P[k]:.2f})")
    ax[0].add_patch(plt.Rectangle((-1.15, -1.13), 2.3, 5.18, color="#14304f"))
    ax[0].set_xlim(-32, 32)
    ax[0].set_ylim(-20, 44)
    ax[0].legend(loc="lower left", fontsize=8)
    ax[0].set_title("BEV đáp án + vocab (xám), top-16 (cam)", fontsize=9)
    ax[1].imshow(bev_rgb(bev_pred), extent=ext)
    ax[1].set_title("dau BEV (8) doan tu z_t", fontsize=9)
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
    return {"chon": k, "pdms_chon": float(P[k]), "pdms_nguoi": float(P[256]), "top16": idx.tolist()}
