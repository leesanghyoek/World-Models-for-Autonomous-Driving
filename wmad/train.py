"""Vòng train + đánh giá trên tập val (PDMS xấp xỉ từ nhãn, L2 so với quỹ đạo người lái).

Đánh giá ở đây KHÔNG thay cho bộ chấm NAVSIM thật: PDMS ở đây = PDMS (xấp xỉ) của quỹ đạo vocab được chọn,
tra từ labels.npy. Dùng để so các lần chạy, chọn λ, phát hiện mô hình "lười".
"""
import json
import math
import os
import time
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import Cfg
from .data import SceneData, to_device
from .losses import compute_losses, soft_target
from .model import WorldModelPlanner, param_report


def pdms_t(lab):
    return lab[..., 0] * lab[..., 1] * (5 * lab[..., 2] + 5 * lab[..., 3] + 2 * lab[..., 4]) / 12


def _amp(dev):
    return dev.type == "cuda"


@torch.no_grad()
def evaluate(model, loader, dev, lams=(0.0, 0.5, 1.0, 2.0), max_batches=None):
    model.eval()
    acc = defaultdict(list)
    for bi, batch in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        b = to_device(batch, dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=_amp(dev)):
            out = model(b)
            res = model.infer(b["img"], b["ego"])
        L = compute_losses(out, b, model)
        for k, v in L.items():
            acc["loss_" + k].append(v.detach().float().reshape(1))
        P = pdms_t(b["labels"].float())                                   # [B, 257]
        lab = b["labels"].float()
        acc["pdms_gt"].append(P[:, 256])
        acc["pdms_oracle"].append(P[:, :256].max(1).values)
        near = soft_target(model.vocab, b["gt"], 1.0).argmax(-1)
        acc["pdms_gan_gt"].append(P.gather(1, near[:, None])[:, 0])
        best7 = res["score"].argmax(-1)
        acc["pdms_chi_k7"].append(P.gather(1, best7[:, None])[:, 0])
        for lam in lams:
            best, traj = model.select(res, lam)
            acc[f"pdms_lam{lam:g}"].append(P.gather(1, best[:, None])[:, 0])
            acc[f"nc_lam{lam:g}"].append(lab[torch.arange(len(best), device=best.device), best, 0])
            err = (traj[:, [1, 3, 5, 7], :2] - b["gt"][:, [1, 3, 5, 7], :2]).norm(dim=-1)  # [B, 4] = 1, 2, 3, 4 s
            acc[f"l2_lam{lam:g}"].append(err.mean(1))
            if lam == model.cfg.lam:
                for s in range(4):
                    acc[f"l2_{s + 1}s"].append(err[:, s])
        # ⑥ có đoán đúng nhãn không (AUC thô: ứng viên NC = 0 có ŝ thấp hơn?)
        acc["s_wm_mean"].append(res["s_wm"].mean(1))
    model.train()
    return {k: float(torch.cat(v).mean()) for k, v in acc.items()}


def _param_groups(model, wd):
    decay, no = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no if p.dim() < 2 or "E_" in n or n.endswith(".q") or "norm" in n else decay).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no, "weight_decay": 0.0}]


def build_model(cfg, data_root, dev):
    vocab = np.load(os.path.join(data_root, "vocab.npy"))
    return WorldModelPlanner(cfg, vocab).to(dev)


def train(cfg: Cfg, data_root, out_dir, epochs=20, batch_size=64, lr=3e-4, wd=0.05, warmup=500, workers=4,
          max_hours=11.0, train_limit=None, val_limit=4000, resume=True, log_every=100, on_epoch=None,
          init_from=None, t0=None):
    """Train; lưu out_dir/last.pt mỗi epoch, best.pt theo PDMS val (λ = cfg.lam), history.json.
    on_epoch(ep, metrics): gọi sau mỗi epoch (vd. đẩy checkpoint lên Drive). init_from: checkpoint 1 cam để khởi tạo 3 cam."""
    t0 = t0 or time.time()
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_tr = SceneData(data_root, cfg, "train", train_limit)
    ds_va = SceneData(data_root, cfg, "val", val_limit)
    mpc = "fork" if workers > 0 else None              # fork: tiến trình con dùng chung memmap, không sao chép
    sampler = None
    if cfg.w_mau_re != 1.0 or cfg.w_mau_kho != 1.0:   # f3_v2: lấy cảnh rẽ gắt / khó đặt ngang nhiều hơn
        from torch.utils.data import WeightedRandomSampler
        from .data import trong_so_mau
        w_mau, tl = trong_so_mau(ds_tr, cfg)
        sampler = WeightedRandomSampler(torch.as_tensor(w_mau, dtype=torch.double), len(ds_tr), replacement=True)
        print(f"lấy mẫu có trọng số: rẽ gắt {tl['re']:.1%} cảnh (× {cfg.w_mau_re:g}), khó đặt ngang {tl['kho']:.1%} "
              f"(× {cfg.w_mau_kho:g}) → chiếm {w_mau[w_mau > 1].sum() / w_mau.sum():.1%} số lần lấy")
    dl_tr = DataLoader(ds_tr, batch_size, shuffle=sampler is None, sampler=sampler, num_workers=workers, pin_memory=True,
                       drop_last=True, persistent_workers=workers > 0, multiprocessing_context=mpc)
    dl_va = DataLoader(ds_va, batch_size, shuffle=False, num_workers=workers, pin_memory=True,
                       multiprocessing_context=mpc)
    model = build_model(cfg, data_root, dev)
    print(f"train {len(ds_tr)} cảnh, val {len(ds_va)} cảnh, {len(dl_tr)} bước/epoch, thiết bị {dev}")
    print("tham số:", {k: f"{v / 1e6:.2f}M" for k, v in param_report(model).items()})

    opt = torch.optim.AdamW(_param_groups(model, wd), lr=lr, betas=(0.9, 0.95))
    total = epochs * len(dl_tr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total)))))
    scaler = torch.amp.GradScaler("cuda", enabled=_amp(dev))
    start, best, hist = 0, -1.0, []
    last = os.path.join(out_dir, "last.pt")
    if resume and os.path.exists(last):
        ck = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start, best, hist = ck["epoch"] + 1, ck["best"], ck.get("hist", [])
        print(f"tiếp tục từ epoch {start}, best {best:.4f}")
    elif init_from:
        from .model import load_compatible
        ck = torch.load(init_from, map_location=dev, weights_only=False)
        print("khởi tạo từ", init_from, load_compatible(model, ck["model"]))

    def save(path, ep):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": ep, "best": best, "hist": hist, "cfg": cfg.to_dict()}, path)

    key = f"pdms_lam{cfg.lam:g}"
    for ep in range(start, epochs):
        model.train()
        run, n, te = defaultdict(float), 0, time.time()
        for it, batch in enumerate(dl_tr):
            b = to_device(batch, dev)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=_amp(dev)):
                out = model(b)
            L = compute_losses(out, b, model)
            opt.zero_grad(set_to_none=True)
            scaler.scale(L["total"]).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            for k, v in L.items():
                run[k] += float(v)
            n += 1
            if (it + 1) % log_every == 0:
                print(f"ep {ep} bước {it + 1}/{len(dl_tr)} | " + " ".join(f"{k} {v / n:.4f}" for k, v in run.items())
                      + f" | grad {float(gn):.2f} | lr {sched.get_last_lr()[0]:.2e} | {(time.time() - te) / n:.3f} s/bước", flush=True)
            if (time.time() - t0) / 3600 > max_hours:
                save(last, ep - 1)
                print(f"hết giờ ({max_hours} h): đã lưu {last}; chạy lại notebook để train tiếp")
                return model, hist
        m = evaluate(model, dl_va, dev)
        m.update({"epoch": ep, **{"train_" + k: v / max(n, 1) for k, v in run.items()}, "phut": (time.time() - te) / 60})
        hist.append(m)
        if m[key] > best:
            best = m[key]
            save(os.path.join(out_dir, "best.pt"), ep)
        save(last, ep)
        with open(os.path.join(out_dir, "history.json"), "w") as f:
            json.dump(hist, f, indent=1)
        print(f"== epoch {ep}: val PDMS(xấp xỉ) λ={cfg.lam:g}: {m[key]:.4f} | chỉ ⑦: {m['pdms_chi_k7']:.4f} | "
              f"L2 4 s: {m['l2_4s']:.2f} m | oracle {m['pdms_oracle']:.4f} | người lái {m['pdms_gt']:.4f} | "
              f"{m['phut']:.1f} phút", flush=True)
        if on_epoch:
            on_epoch(ep, m)
    return model, hist
