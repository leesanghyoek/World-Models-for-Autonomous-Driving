"""Mô hình World Model lái xe (cấu hình B): ② ③ ④ ⑤ ⑦ ⑥ ⑧ + khối chọn quỹ đạo.

① (DINOv3) đã chạy trước, đặc trưng đọc từ đĩa. Ký hiệu kích thước theo sổ tay: B = batch, d = 384.
  ② ImageTokens   img [B, n_img, 384] → [B, n_img, d]       (n_img = 128 với 1 cam, 256 với 3 cam)
  ③ EgoMLP        ego [B, 20] → [B, 1, d]
  ⑤ Fusion        [B, 1 + n_img, d] → z_t [B, 1 + n_img, d] (hàng 0 = ego, hàng 1–64 = F0 lúc t)
  ④ TrajEncoder   [..., 8, 4] → [..., d]
  ⑦ Planner       256 token quỹ đạo hỏi z_t → [B, 256, 6] (p_im + NC DAC TTC EP C) → Score [B, 256]
  ⑥ WorldModel    [B·K, 66, d] (ego + 64 F0 + 1 hành động), điều kiện c = token quỹ đạo + E(Δ) → ẑ [B, K, 64, 384], 5 điểm [B, K, 5]
  ⑧ BEVHead       z_t → [B, 3, 64, 64] (chỉ dùng khi train / để xem)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Cfg


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


def _enc_layer(cfg):
    return nn.TransformerEncoderLayer(cfg.d, cfg.heads, cfg.ffn, cfg.dropout, activation="gelu",
                                      batch_first=True, norm_first=True)


def _dec_layer(cfg):
    return nn.TransformerDecoderLayer(cfg.d, cfg.heads, cfg.ffn, cfg.dropout, activation="gelu",
                                      batch_first=True, norm_first=True)


# --------------------------------------------------------------------------- ②
class ImageTokens(nn.Module):
    """Đặc trưng đã gộp (8 × 8 hoặc 4 × 8 mỗi ảnh) + nhúng camera, thời điểm, vị trí ô."""

    def __init__(self, cfg: Cfg):
        super().__init__()
        tok = cfg.tok_per_cam
        self.norm = nn.LayerNorm(cfg.feat_dim)
        self.proj = nn.Identity() if cfg.feat_dim == cfg.d else nn.Linear(cfg.feat_dim, cfg.d)
        off, o = {}, 0
        for c in cfg.cams:
            off[c], o = o, o + tok[c]
        ids_cam, ids_time, ids_pos = [], [], []
        for ti in range(2):                                   # 0 = t, 1 = t − 0.5 s
            for ci, c in enumerate(cfg.cams):
                n = tok[c]
                ids_cam += [ci] * n
                ids_time += [ti] * n
                ids_pos += list(range(off[c], off[c] + n))
        self.register_buffer("ids_cam", torch.tensor(ids_cam), persistent=False)
        self.register_buffer("ids_time", torch.tensor(ids_time), persistent=False)
        self.register_buffer("ids_pos", torch.tensor(ids_pos), persistent=False)
        self.E_cam = nn.Embedding(len(cfg.cams), cfg.d)
        self.E_time = nn.Embedding(2, cfg.d)
        self.E_pos = nn.Embedding(o, cfg.d)
        for e in (self.E_cam, self.E_time, self.E_pos):
            nn.init.normal_(e.weight, std=0.02)

    def forward(self, img):                                   # [B, n_img, feat]
        x = self.proj(self.norm(img.float()))
        return x + self.E_cam(self.ids_cam) + self.E_time(self.ids_time) + self.E_pos(self.ids_pos)


# --------------------------------------------------------------------------- ③
class EgoMLP(nn.Module):
    def __init__(self, cfg: Cfg):
        super().__init__()
        self.register_buffer("scale", torch.tensor(cfg.ego_scale, dtype=torch.float32), persistent=False)
        self.net = mlp(20, 256, cfg.d)

    def forward(self, ego):                                   # [B, 20] → [B, 1, d]
        return self.net(ego.float() / self.scale).unsqueeze(1)


# --------------------------------------------------------------------------- ④
class TrajEncoder(nn.Module):
    def __init__(self, cfg: Cfg):
        super().__init__()
        sx, sy = cfg.traj_scale
        self.register_buffer("scale", torch.tensor([sx, sy, 1.0, 1.0]), persistent=False)
        self.net = mlp(32, cfg.d, cfg.d)

    def forward(self, traj4):                                 # [..., 8, 4] → [..., d]
        return self.net((traj4.float() / self.scale).flatten(-2))


# --------------------------------------------------------------------------- ⑤
class Fusion(nn.Module):
    def __init__(self, cfg: Cfg):
        super().__init__()
        self.enc = nn.TransformerEncoder(_enc_layer(cfg), cfg.fusion_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(cfg.d)

    def forward(self, x):                                     # [B, 1 + n_img, d]
        return self.norm(self.enc(x))


# --------------------------------------------------------------------------- ⑦
class Planner(nn.Module):
    """2 lớp giải mã: self-attn giữa 256 quỹ đạo, cross-attn sang z_t, FFN; 6 đầu MLP."""

    def __init__(self, cfg: Cfg):
        super().__init__()
        self.dec = nn.TransformerDecoder(_dec_layer(cfg), cfg.plan_layers)
        self.norm = nn.LayerNorm(cfg.d)
        self.heads = nn.ModuleList([mlp(cfg.d, cfg.d, 1) for _ in range(6)])   # p_im, NC, DAC, TTC, EP, C

    def forward(self, traj_tok, z, add=None):                 # [K, d], [B, N, d], add [B, d] (nhúng lệnh lái, f3_v2)
        q = traj_tok.unsqueeze(0).expand(z.shape[0], -1, -1)
        if add is not None:
            q = q + add[:, None].to(q.dtype)
        h = self.norm(self.dec(q, z))                         # [B, K, d]
        out = torch.cat([hd(h) for hd in self.heads], -1)     # [B, K, 6]
        return out[..., 0], out[..., 1:]                      # im [B, K], sub [B, K, 5]


def plan_score(im_logit, sub_logit, w_im, w_sub):
    """Score = w_im·log p_im + Σ w·log(điểm phụ) (mục 7.4). Luôn ≤ 0."""
    return w_im * F.log_softmax(im_logit.float(), -1) + (F.logsigmoid(sub_logit.float()) * w_sub).sum(-1)


def wm_score(p5):
    """5 xác suất → ŝ = NC·DAC·(5·TTC + 5·EP + 2·C)/12."""
    return p5[..., 0] * p5[..., 1] * (5 * p5[..., 2] + 5 * p5[..., 3] + 2 * p5[..., 4]) / 12


# --------------------------------------------------------------------------- ⑥
class AdaLNBlock(nn.Module):
    """Một lớp AdaLN-Zero (kiểu DiT/WoTE): γ, β, α sinh từ c; α khởi tạo 0 nên lớp ban đầu là hàm đồng nhất."""

    def __init__(self, cfg: Cfg):
        super().__init__()
        d = cfg.d
        self.ln1 = nn.LayerNorm(d, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d, cfg.heads, dropout=cfg.dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d, elementwise_affine=False)
        self.ffn = nn.Sequential(nn.Linear(d, cfg.ffn), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(cfg.ffn, d))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def forward(self, x, c):                                  # x [M, 66, d], c [M, d]
        g1, b1, a1, g2, b2, a2 = self.ada(c).unsqueeze(1).chunk(6, -1)
        h = self.ln1(x) * (1 + g1) + b1
        x = x + a1 * self.attn(h, h, h, need_weights=False)[0]
        h = self.ln2(x) * (1 + g2) + b2
        return x + a2 * self.ffn(h)


class WorldModel(nn.Module):
    def __init__(self, cfg: Cfg):
        super().__init__()
        d = cfg.d
        self.E_type = nn.Parameter(torch.zeros(d))            # đánh dấu token hành động
        self.E_dt = nn.Embedding(cfg.n_dt, d)                 # E(Δ)
        self.E_slot = nn.Parameter(torch.zeros(66, d))        # vị trí 66 ô đầu vào
        nn.init.normal_(self.E_type, std=0.02)
        nn.init.normal_(self.E_dt.weight, std=0.02)
        nn.init.normal_(self.E_slot, std=0.02)
        self.blocks = nn.ModuleList([AdaLNBlock(cfg) for _ in range(cfg.wm_layers)])
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        nn.init.zeros_(self.final_ada[1].weight)
        nn.init.zeros_(self.final_ada[1].bias)
        self.final_ln = nn.LayerNorm(d, elementwise_affine=False)
        self.out = nn.Linear(d, cfg.feat_dim)                 # ẑ trong không gian đặc trưng DINOv3 (đã layer-norm)
        self.score = mlp(2 * d, d, 5)                         # [trung bình ẑ, token hành động] → NC DAC TTC EP C

    def forward(self, ctx, cand, dt_idx):
        """ctx = z_t hàng 0–64 [B, 65, d]; cand [B, K, d] token quỹ đạo → ẑ [B, K, 64, feat], logit [B, K, 5]."""
        B, K, d = cand.shape
        x = torch.cat([ctx.unsqueeze(1).expand(B, K, 65, d), (cand + self.E_type).unsqueeze(2)], 2)
        x = x.reshape(B * K, 66, d) + self.E_slot
        c = (cand + self.E_dt.weight[dt_idx]).reshape(B * K, d)
        for blk in self.blocks:
            x = blk(x, c)
        sh, sc = self.final_ada(c).unsqueeze(1).chunk(2, -1)
        h = self.final_ln(x) * (1 + sc) + sh
        zhat = self.out(h[:, 1:65])                           # [B·K, 64, feat]
        s = self.score(torch.cat([h[:, 1:65].mean(1), h[:, 65]], -1))
        return zhat.reshape(B, K, 64, -1), s.reshape(B, K, 5)


# --------------------------------------------------------------------------- ⑧
class BEVHead(nn.Module):
    """256 truy vấn (lưới 16 × 16, mỗi ô 4 m) hỏi z_t → ConvTranspose ×2 ×2 → [B, 3, 64, 64]."""

    def __init__(self, cfg: Cfg):
        super().__init__()
        self.q = nn.Parameter(torch.randn(256, cfg.d) * 0.02)
        self.dec = nn.TransformerDecoder(_dec_layer(cfg), cfg.bev_layers)
        self.norm = nn.LayerNorm(cfg.d)
        self.up = nn.Sequential(
            nn.ConvTranspose2d(cfg.d, 128, 4, 2, 1), nn.GroupNorm(8, 128), nn.GELU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv2d(64, 3, 1))

    def forward(self, z):
        B = z.shape[0]
        h = self.norm(self.dec(self.q.unsqueeze(0).expand(B, -1, -1), z))      # [B, 256, d]
        h = h.transpose(1, 2).reshape(B, -1, 16, 16)
        return self.up(h)                                                       # [B, 3, 64, 64]


# --------------------------------------------------------------------------- toàn mô hình
def to3(traj4):
    """[..., 8, 4] → [..., 8, 3] với θ = atan2(sin, cos)."""
    return torch.cat([traj4[..., :2], torch.atan2(traj4[..., 3:4], traj4[..., 2:3])], -1)


class WorldModelPlanner(nn.Module):
    def __init__(self, cfg: Cfg, vocab4):
        super().__init__()
        assert cfg.cams[0] == "CAM_F0", "CAM_F0 phải đứng đầu (⑥ dùng hàng 1–64 của z_t = F0 lúc t)"
        self.cfg = cfg
        self.register_buffer("vocab", torch.as_tensor(vocab4, dtype=torch.float32))        # [256, 8, 4]
        self.register_buffer("w_sub", torch.tensor(cfg.w_sub, dtype=torch.float32), persistent=False)
        self.img = ImageTokens(cfg)       # ②
        self.ego = EgoMLP(cfg)            # ③
        self.traj = TrajEncoder(cfg)      # ④
        self.fusion = Fusion(cfg)         # ⑤
        self.planner = Planner(cfg)       # ⑦
        self.wm = WorldModel(cfg)         # ⑥
        self.bev = BEVHead(cfg)           # ⑧
        if cfg.cmd_embed:                 # f3_v2: lệnh lái đi thẳng vào truy vấn quỹ đạo của ⑦; khởi tạo 0 = lúc đầu giống f3_v1
            self.E_cmd = nn.Embedding(4, cfg.d)
            nn.init.zeros_(self.E_cmd.weight)

    def encode(self, img, ego):
        return self.fusion(torch.cat([self.ego(ego), self.img(img)], 1))          # z_t [B, 1 + n_img, d]

    def plan(self, z, ego=None):
        traj_tok = self.traj(self.vocab)                                           # [256, d]
        add = None
        if self.cfg.cmd_embed:
            assert ego is not None, "cfg.cmd_embed = True: plan() cần ego (lệnh lái ở ego[:, 4:8])"
            add = self.E_cmd(ego[:, 4:8].argmax(-1))                               # [B, d]
        im, sub = self.planner(traj_tok, z, add)
        score = plan_score(im, sub, self.cfg.w_im, self.w_sub)                     # [B, 256]
        return traj_tok, im, sub, score

    def forward(self, batch, with_bev=True):
        """Lượt train: ⑦ chấm 256; ⑥ nhận 4 ứng viên = quỹ đạo thật + 2 âm trong top-16 + 1 âm ngẫu nhiên."""
        cfg = self.cfg
        z = self.encode(batch["img"], batch["ego"])
        traj_tok, im, sub, score = self.plan(z, batch["ego"])
        B, dev = z.shape[0], z.device
        idx = score.detach().topk(cfg.top_k, -1).indices                         # [B, 16]
        pick = torch.rand(B, cfg.top_k, device=dev).argsort(-1)[:, :cfg.n_neg_top]
        neg = torch.cat([idx.gather(1, pick), torch.randint(0, cfg.n_vocab, (B, cfg.n_neg_rand), device=dev)], 1)
        cand = torch.cat([self.traj(batch["gt4"]).unsqueeze(1), traj_tok[neg]], 1)   # [B, 4, d]
        zhat, s5 = self.wm(z[:, :65], cand, cfg.dt_idx)
        out = {"im": im, "sub": sub, "score": score, "neg": neg, "zhat0": zhat[:, 0], "s5": s5}
        if with_bev:
            out["bev"] = self.bev(z)
        return out

    def khop_lenh(self, ego):
        """[B, 256] bool: quỹ đạo vocab lệch ≥ self.thang m (mặc định 2) về phía lệnh rẽ sau 4 s.
        ego[:, 4:8] = lệnh (trái, thẳng, phải, không rõ) one-hot; lệnh thẳng / không rõ → toàn False.
        Giống wmad/lenh_lai.ma_tran_khop (numpy)."""
        s = (ego[:, 4] - ego[:, 6]).float()                                        # +1 trái, −1 phải
        return s[:, None] * self.vocab[None, :, -1, 1] >= getattr(self, "thang", 2.0)

    @torch.no_grad()
    def infer(self, img, ego):
        """Chạy thật: ⑦ chấm 256 → top-16 → ⑥ chấm lại 16. Trả về đủ thứ để chọn với nhiều λ.
        Điều kiện khớp lệnh (notebook 12, mặc định tắt): self.w_cmd > 0 → Score += w_cmd · khớp lệnh."""
        z = self.encode(img, ego)
        traj_tok, im, sub, score = self.plan(z, ego)
        khop = self.khop_lenh(ego)                                                 # [B, 256]
        w_cmd = float(getattr(self, "w_cmd", 0.0))
        if w_cmd:
            score = score.float() + w_cmd * khop.float()
        s7, idx = score.topk(self.cfg.top_k, -1)                                   # [B, 16]
        _, s5 = self.wm(z[:, :65], traj_tok[idx], self.cfg.dt_idx)
        s_wm = wm_score(torch.sigmoid(s5.float()))                                 # [B, 16]
        return {"z": z, "score": score, "s7": s7, "idx": idx, "s_wm": s_wm, "sub": torch.sigmoid(sub.float()),
                "khop": khop.gather(1, idx)}

    def select(self, res, lam=None):
        """Final = Score₇ + λ·log ŝ → argmax → số thứ tự vocab [B] và quỹ đạo [B, 8, 3].
        self.du_phong = True (notebook 12): nếu top-k có quỹ đạo khớp lệnh thì chỉ chọn trong các quỹ đạo đó."""
        lam = self.cfg.lam if lam is None else lam
        final = res["s7"].float() + lam * torch.log(res["s_wm"].float().clamp_min(1e-6))
        if getattr(self, "du_phong", False) and "khop" in res:
            k = res["khop"]
            final = final.masked_fill(k.any(1, keepdim=True) & ~k, float("-inf"))
        best = res["idx"].gather(1, final.argmax(-1, keepdim=True)).squeeze(1)
        return best, to3(self.vocab[best])


def param_report(model):
    names = {"img": "② gộp + nhúng", "ego": "③ Ego MLP", "traj": "④ mã hoá quỹ đạo", "fusion": "⑤ Fusion",
             "planner": "⑦ Planner", "wm": "⑥ World model", "bev": "⑧ Đầu BEV"}
    rep = {v: sum(p.numel() for p in getattr(model, k).parameters()) for k, v in names.items()}
    rep["tổng"] = sum(p.numel() for p in model.parameters())
    return rep


def load_compatible(model, state):
    """Nạp checkpoint khác số cam (vd. 1 cam → 3 cam): tham số cùng shape chép nguyên; bảng nhúng chép phần chung."""
    own = model.state_dict()
    done, part, skip = 0, 0, []
    for k, v in state.items():
        if k not in own:
            skip.append(k)
            continue
        if own[k].shape == v.shape:
            own[k].copy_(v)
            done += 1
        elif own[k].dim() == v.dim() and own[k].shape[1:] == v.shape[1:]:
            n = min(own[k].shape[0], v.shape[0])
            own[k][:n].copy_(v[:n])
            part += 1
        else:
            skip.append(k)
    model.load_state_dict(own)
    return {"đủ": done, "một_phần": part, "bỏ": skip}
