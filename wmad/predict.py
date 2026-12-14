"""Chạy mô hình đã train trên các cảnh KHÔNG có nhãn (vd. navtest) → quỹ đạo [8, 3] cho từng cảnh.

Dùng ở notebook 03. Kết quả được notebook 04 đưa vào bộ chấm PDM Score chính thức của navsim v1.1.
Quỹ đạo theo đúng quy ước navsim: 8 điểm (x, y, θ) lúc t + 0.5 … t + 4 s, hệ toạ độ trục sau xe lúc t.
"""
from contextlib import contextmanager

import numpy as np
import torch

from .config import Cfg
from .model import WorldModelPlanner


def load_checkpoint(path, dev):
    """best.pt / last.pt → (mô hình ở chế độ eval, cfg, epoch). Vocab lấy luôn trong checkpoint."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = Cfg.from_dict(ck["cfg"])
    model = WorldModelPlanner(cfg, ck["model"]["vocab"].float().numpy())
    model.load_state_dict(ck["model"])
    return model.to(dev).eval(), cfg, ck.get("epoch")


@contextmanager
def dung_trong_so(model, ts):
    """Tạm đổi công thức chọn quỹ đạo theo bộ trọng số của notebook 09 (w_im, w_NC … w_C, lam, top_k), xong thì trả lại.
    with dung_trong_so(model, ts) as lam:  predict(model, …, (lam,))
    Notebook 12 thêm (tuỳ chọn): w_cmd (thưởng quỹ đạo khớp lệnh), du_phong (chỉ chọn trong ứng viên khớp lệnh), thang (m)."""
    cfg = model.cfg
    cu = (cfg.w_im, cfg.w_sub, cfg.top_k, cfg.lam, model.w_sub)
    cu_lenh = {k: getattr(model, k) for k in ("w_cmd", "du_phong", "thang") if hasattr(model, k)}
    try:
        cfg.w_im = float(ts["w_im"])
        cfg.w_sub = tuple(float(ts[k]) for k in ("w_NC", "w_DAC", "w_TTC", "w_EP", "w_C"))
        cfg.top_k = int(ts["top_k"])
        cfg.lam = float(ts["lam"])
        model.w_sub = torch.tensor(cfg.w_sub, dtype=torch.float32, device=model.vocab.device)
        model.w_cmd = float(ts.get("w_cmd", 0.0))
        model.du_phong = bool(ts.get("du_phong", False))
        model.thang = float(ts.get("thang", 2.0))
        yield cfg.lam
    finally:
        cfg.w_im, cfg.w_sub, cfg.top_k, cfg.lam, model.w_sub = cu
        for k in ("w_cmd", "du_phong", "thang"):
            if k in cu_lenh:
                setattr(model, k, cu_lenh[k])
            elif hasattr(model, k):
                delattr(model, k)


def constant_velocity(ego):
    """Mốc so sánh của navsim (ConstantVelocityAgent): đi thẳng với tốc độ hiện tại. ego [N, 20] → [N, 8, 3]."""
    speed = np.hypot(ego[:, 0], ego[:, 1])
    t = np.arange(1, 9) * 0.5
    out = np.zeros((len(ego), 8, 3), np.float32)
    out[:, :, 0] = speed[:, None] * t
    return out


@torch.no_grad()
def predict(model, frames, row_t, row_tm, ego, lams=(0.0, 1.0, 2.0), batch=256, dev=None, log_every=10, ok=None):
    """Chạy mô hình cho N cảnh, 1 cam hoặc 3 cam (theo model.cfg.cams).
    frames: {cam: mảng/memmap [M, 64, D]} (hàng giống nhau giữa các cam), hoặc một mảng = chỉ CAM_F0;
    ok: {cam: [M]} khung có đặc trưng (thiếu → token 0, như lúc train); row_t, row_tm [N] số hàng của khung t và
    t − 0.5 s (row_tm = −1 → dùng tạm khung t); ego [N, 20].
    → {"lam<λ>": [N, 8, 3]} cho từng λ, "vocab_idx_lam<λ>": [N] và "s_wm": [N, 16] (điểm ⑥ của top-16)."""
    from prep.build import ghep_anh
    cams = tuple(model.cfg.cams)
    if not isinstance(frames, dict):
        frames = {"CAM_F0": frames}
    thieu = [c for c in cams if c not in frames]
    assert not thieu, f"mô hình dùng {cams} nhưng thiếu đặc trưng {thieu}"
    dev = dev or next(model.parameters()).device
    batch = max(8, batch * 16 // max(model.cfg.top_k, 16))   # top_k lớn (notebook 09) → ⑥ chấm nhiều ứng viên: giảm lô cho vừa GPU
    N = len(row_t)
    row_t = np.asarray(row_t)
    row_tm = np.where(np.asarray(row_tm) < 0, row_t, row_tm)
    out = {f"lam{l:g}": np.zeros((N, 8, 3), np.float32) for l in lams}
    out.update({f"vocab_idx_lam{l:g}": np.zeros(N, np.int64) for l in lams})
    out["s_wm"] = np.zeros((N, model.cfg.top_k), np.float32)
    n_batch = (N + batch - 1) // batch
    for bi, s in enumerate(range(0, N, batch)):
        e = min(N, s + batch)
        img = ghep_anh(frames, cams, model.cfg.tok_per_cam, row_t[s:e], row_tm[s:e], ok)    # [b, n_img, D]
        img = torch.from_numpy(img).to(dev)
        eg = torch.from_numpy(np.asarray(ego[s:e], np.float32)).to(dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            res = model.infer(img, eg)
        for l in lams:
            best, traj = model.select(res, l)
            out[f"lam{l:g}"][s:e] = traj.float().cpu().numpy()
            out[f"vocab_idx_lam{l:g}"][s:e] = best.cpu().numpy()
        out["s_wm"][s:e] = res["s_wm"].float().cpu().numpy()
        if log_every and ((bi + 1) % log_every == 0 or bi + 1 == n_batch):
            print(f"  {e}/{N} cảnh", flush=True)
    return out


def l2_report(pred, gt):
    """Sai lệch L2 (m) so với người lái ở 1, 2, 3, 4 s, trung bình trên các cảnh."""
    err = np.linalg.norm(pred[:, [1, 3, 5, 7], :2] - gt[:, [1, 3, 5, 7], :2], axis=-1)
    return {f"l2_{s + 1}s": float(err[:, s].mean()) for s in range(4)}
