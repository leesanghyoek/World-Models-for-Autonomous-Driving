"""5 loss của sổ tay: L = L_im + L_sub + 0.5·L_wm + 0.5·L_rr + 0.5·L_bev (trọng số trong Cfg.loss_w)."""
import torch
import torch.nn.functional as F


def soft_target(vocab4, gt3, tau):
    """Nhãn mềm softmax(−d²/τ): d = khoảng cách trung bình 8 điểm (m) giữa quỹ đạo vocab và quỹ đạo thật. → [B, 256]"""
    d = (vocab4[None, :, :, :2] - gt3[:, None, :, :2].float()).norm(dim=-1).mean(-1)
    return torch.softmax(-d * d / tau, -1)


def dice_loss(logit, target):
    p = torch.sigmoid(logit)
    inter = (p * target).sum((2, 3))
    return 1 - (2 * inter + 1) / (p.sum((2, 3)) + target.sum((2, 3)) + 1)        # [B, 3]


def compute_losses(out, batch, model):
    cfg = model.cfg
    w = cfg.loss_w
    L = {}

    # L_im (⑦): cross-entropy với nhãn mềm
    tgt = soft_target(model.vocab, batch["gt"], cfg.tau)
    L["im"] = -(tgt * F.log_softmax(out["im"].float(), -1)).sum(-1).mean()

    # L_sub (⑦): BCE 5 điểm phụ của 256 quỹ đạo với nhãn PDM; điểm nào cảnh không có nhãn (vd. DAC thiếu bản đồ) thì bỏ
    lab = batch["labels"].float()                                   # [B, 257, 5]
    lm = batch["label_mask"].float()                                # [B, 5]
    bce = F.binary_cross_entropy_with_logits(out["sub"].float(), lab[:, :256], reduction="none")
    sw = torch.tensor(getattr(cfg, "sub_loss_w", (1.0,) * 5), dtype=torch.float32, device=bce.device)   # f3_v2: vd. DAC × 2
    L["sub"] = (bce * (lm * sw)[:, None]).sum() / (lm.sum() * 256).clamp_min(1)

    # L_rr (⑥): 5 điểm của 4 ứng viên (cột 0 = quỹ đạo thật = hàng 256 của nhãn)
    neg = out["neg"]
    cand_lab = torch.cat([lab[:, 256:257], lab.gather(1, neg[..., None].expand(-1, -1, 5))], 1)   # [B, 4, 5]
    bce = F.binary_cross_entropy_with_logits(out["s5"].float(), cand_lab, reduction="none")
    L["rr"] = (bce * lm[:, None]).sum() / (lm.sum() * cand_lab.shape[1]).clamp_min(1)

    # L_wm (⑥): ẑ(a_gt) với đặc trưng F0 thật lúc t + 2 s (đã layer-norm từng token), chỉ cảnh có khung tương lai
    fm = batch["has_fut"].float()
    z_fut = F.layer_norm(batch["fut"].float(), (batch["fut"].shape[-1],))
    sl1 = F.smooth_l1_loss(out["zhat0"].float(), z_fut, reduction="none").mean((1, 2))
    L["wm"] = (sl1 * fm).sum() / fm.sum().clamp_min(1)

    # L_bev (⑧): BCE + Dice cho 3 kênh; kênh mặt đường bỏ nếu cảnh không có bản đồ
    if "bev" in out:
        g = batch["bev"].float()
        bm = batch["bev_mask"].float()                              # [B, 3]
        b = F.binary_cross_entropy_with_logits(out["bev"].float(), g, reduction="none").mean((2, 3))
        L["bev"] = ((b + dice_loss(out["bev"].float(), g)) * bm).sum() / bm.sum().clamp_min(1)

    L["total"] = sum(w[k] * v for k, v in L.items() if k in w)
    return L
