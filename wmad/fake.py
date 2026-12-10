"""Tạo thư mục dữ liệu GIẢ (đúng định dạng của notebook 01) để chạy thử code trước khi có dữ liệu thật.

Đặc trưng ảnh được dựng từ quỹ đạo thật + nhiễu, nên mô hình học được: loss phải giảm rõ sau vài trăm bước.
"""
import json
import os

import numpy as np

ALL_CAMS = ("CAM_F0", "CAM_L0", "CAM_R0", "CAM_L1", "CAM_R1", "CAM_L2", "CAM_R2", "CAM_B0")


def make_fake_root(root, n=512, cams=("CAM_F0", "CAM_L0", "CAM_R0"), D=384, seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(root, exist_ok=True)
    t = np.arange(1, 9) * 0.5
    v = rng.uniform(0, 14, n)
    curv = rng.normal(0, 0.03, n)
    th = curv[:, None] * v[:, None] * t
    x = v[:, None] * t * np.cos(th / 2)
    y = v[:, None] * t * np.sin(th / 2)
    gt = np.stack([x, y, th], -1).astype(np.float32)                      # [n, 8, 3]
    ego = np.zeros((n, 20), np.float32)
    ego[:, 0] = v
    ego[np.arange(n), 4 + np.where(curv > 0.01, 0, np.where(curv < -0.01, 2, 1))] = 1
    # khung: mỗi cảnh 3 hàng riêng (t, t − 0.5, t + 2)
    M = 3 * n
    code = np.c_[gt[:, :, :2].reshape(n, -1) / 20, curv[:, None] * 10, v[:, None] / 10]    # [n, 18]
    W = rng.normal(0, 1, (code.shape[1], D)).astype(np.float32) / 5
    base = code @ W                                                       # [n, D]
    for c in cams:
        fr = np.lib.format.open_memmap(os.path.join(root, f"frames_{c}.npy"), "w+", np.float16, (M, 64, D))
        for j in range(3):
            fr[j::3] = (base[:, None] + rng.normal(0, 0.3, (n, 64, D))).astype(np.float16)
        del fr
        np.save(os.path.join(root, f"frames_ok_{c}.npy"), np.ones(M, np.uint8))
    rows = np.arange(n) * 3
    split = (np.arange(n) % 10 == 0).astype(np.uint8)
    np.savez(os.path.join(root, "index.npz"), token=np.array([f"tok{i}" for i in range(n)]),
             log=np.array([f"log{i // 20}" for i in range(n)]), ego=ego, gt=gt,
             row_t=rows, row_tm=rows + 1, row_fut=np.where(np.arange(n) % 4 == 0, -1, rows + 2), split=split)
    # vocab: lấy 256 quỹ đạo ngẫu nhiên
    pick = rng.choice(n, 256, replace=n < 256)
    vocab = np.concatenate([gt[pick, :, :2], np.cos(gt[pick, :, 2:]), np.sin(gt[pick, :, 2:])], -1).astype(np.float32)
    np.save(os.path.join(root, "vocab.npy"), vocab)
    # nhãn: quỹ đạo càng xa quỹ đạo thật càng dễ "đâm"
    d = np.linalg.norm(vocab[None, :, :, :2] - gt[:, None, :, :2], axis=-1).mean(-1)          # [n, 256]
    lab = np.ones((n, 257, 5), np.float32)
    lab[:, :256, 0] = (d < 6).astype(np.float32)
    lab[:, :256, 2] = (d < 4).astype(np.float32)
    lab[:, :256, 3] = np.clip(1 - d / 20, 0, 1)
    np.save(os.path.join(root, "labels.npy"), lab.astype(np.float16))
    np.save(os.path.join(root, "label_mask.npy"), np.ones((n, 5), np.uint8))
    bev = (rng.random((n, 3, 64, 64)) < 0.05).astype(np.uint8)
    bev[:, 2, :, 24:40] = 1
    np.save(os.path.join(root, "bev.npy"), bev)
    np.save(os.path.join(root, "bev_mask.npy"), np.ones((n, 3), np.uint8))
    for c in ALL_CAMS:
        with open(os.path.join(root, f"frame_keys_{c}.txt"), "w") as f:
            f.write("\n".join(f"fake/{c}/{i}" for i in range(M)) + "\n")
    json.dump({"n_scenes": n, "n_frames": M, "fake": True}, open(os.path.join(root, "meta.json"), "w"))
    return root
