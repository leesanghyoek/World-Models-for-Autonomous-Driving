"""Chạy thử toàn bộ mô hình trên dữ liệu GIẢ (cần PyTorch; chạy trên Kaggle ở notebook 02, ô "chạy thử").

Kiểm tra: shape từng khối, số tham số, loss giảm, evaluate, chọn quỹ đạo, nạp checkpoint 1 cam vào mô hình 3 cam.
Chạy:  python tests/smoke_model.py [thư_mục_tạm]
"""
import os
import sys
import tempfile
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wmad.config import Cfg  # noqa: E402
from wmad.fake import make_fake_root  # noqa: E402
from wmad.model import load_compatible, param_report  # noqa: E402
from wmad.train import build_model, train  # noqa: E402


def check(cond, msg):
    print(("OK   " if cond else "LỖI ") + msg, flush=True)
    if not cond:
        raise SystemExit(1)


def main(tmp=None):
    tmp = tmp or tempfile.mkdtemp()
    root = make_fake_root(os.path.join(tmp, "fake"), n=640)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. shape từng khối, 1 cam
    cfg = Cfg(cams=("CAM_F0",))
    m = build_model(cfg, root, dev)
    rep = param_report(m)
    print("     tham số:", {k: f"{v / 1e6:.2f}M" for k, v in rep.items()})
    check(abs(rep["⑤ Fusion"] / 1e6 - 7.1) < 0.3, "⑤ ≈ 7.1M tham số như sổ tay")
    check(14 < rep["⑥ World model"] / 1e6 < 18, "⑥ ≈ 16M tham số")
    from wmad.data import SceneData
    ds = SceneData(root, cfg, "train")
    b = {k: v.unsqueeze(0).repeat(2, *([1] * v.dim())).to(dev) for k, v in ds[0].items()}
    check(tuple(b["img"].shape) == (2, 128, 384), f"ảnh 1 cam × 2 thời điểm: {tuple(b['img'].shape)}")
    z = m.encode(b["img"], b["ego"])
    check(tuple(z.shape) == (2, 129, 384), f"z_t {tuple(z.shape)}")
    out = m(b)
    check(tuple(out["sub"].shape) == (2, 256, 5) and tuple(out["s5"].shape) == (2, 4, 5), "⑦ [B, 256, 5], ⑥ [B, 4, 5]")
    check(tuple(out["zhat0"].shape) == (2, 64, 384) and tuple(out["bev"].shape) == (2, 3, 64, 64), "ẑ [B, 64, 384], ⑧ [B, 3, 64, 64]")
    res = m.infer(b["img"], b["ego"])
    best, traj = m.select(res)
    check(tuple(traj.shape) == (2, 8, 3) and tuple(res["s_wm"].shape) == (2, 16), "chọn quỹ đạo → [B, 8, 3]")

    # 2. train ngắn: loss phải giảm
    t = time.time()
    _, hist = train(cfg, root, os.path.join(tmp, "run1"), epochs=6, batch_size=32, lr=5e-4, warmup=20, workers=2,
                    log_every=1000, val_limit=None)
    l0, l1 = hist[0]["train_total"], hist[-1]["train_total"]
    check(l1 < 0.9 * l0, f"loss train giảm: {l0:.3f} → {l1:.3f} ({time.time() - t:.0f} s)")
    # chỉ in, không chặn: 64 cảnh val giả quá ít để PDMS tăng đều
    print(f"     PDMS val (dữ liệu giả): {hist[0]['pdms_lam1']:.3f} → {hist[-1]['pdms_lam1']:.3f}")

    # 3. 1 cam → 3 cam
    cfg3 = Cfg(cams=("CAM_F0", "CAM_L0", "CAM_R0"))
    m3 = build_model(cfg3, root, dev)
    ck = torch.load(os.path.join(tmp, "run1", "last.pt"), map_location=dev, weights_only=False)
    info = load_compatible(m3, ck["model"])
    check(not info["bỏ"] and info["một_phần"] == 2, f"nạp 1 cam vào 3 cam: {info}")
    ds3 = SceneData(root, cfg3, "val")
    b3 = {k: v.unsqueeze(0).to(dev) for k, v in ds3[0].items()}
    check(tuple(b3["img"].shape) == (1, 256, 384), "3 cam × 2 thời điểm = 256 token như sổ tay")
    m3(b3)
    # predict() (notebook 03, 06) phải ghép ảnh đúng như lúc train
    import numpy as np
    from prep.build import ghep_anh
    from wmad.predict import predict
    j = int(ds3.sel[0])
    fr = {c: ds3.frames[c] for c in cfg3.cams}
    img = ghep_anh(fr, cfg3.cams, cfg3.tok_per_cam, ds3.row_t[j:j + 1], ds3.row_tm[j:j + 1], ds3.ok)
    check(np.array_equal(img[0], ds3[0]["img"].numpy()), "predict ghép ảnh 3 cam giống hệt lúc train")
    m3.eval()
    P = predict(m3, fr, ds3.row_t[ds3.sel[:8]], ds3.row_tm[ds3.sel[:8]], ds3.ego[ds3.sel[:8]], (0.0, 1.0), dev=dev,
                log_every=0, ok=ds3.ok)
    check(P["lam1"].shape == (8, 8, 3) and np.isfinite(P["lam1"]).all(), "predict 3 cam → [8, 8, 3]")
    print("Chạy thử thành công.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
