"""Nhãn PDM XẤP XỈ (NC, DAC, TTC, EP, C) cho 256 quỹ đạo vocab + quỹ đạo thật, bản đồ BEV đáp án, k-means vocab.

Chỉ cần numpy + PIL. Đây KHÔNG phải bộ chấm PDM của navsim (không có LQR, không có tuyến đường thật, bước 0.5 s thay vì 0.1 s).
Dùng để train trước khi có nhãn PDM thật; sau này thay file labels.npy bằng nhãn thật cùng định dạng [N, 257, 5].
Ngưỡng và luật lấy theo navsim v1.1 (pdm_scorer.py, pdm_comfort_metrics.py).
"""
import numpy as np
from PIL import Image, ImageDraw

from .meta import AGENT_TYPES, wrap

DT = 0.5
EGO_FRONT, EGO_REAR, EGO_WIDTH = 4.049, 1.127, 2.297      # Pacifica của nuPlan (rộng tính cả gương)
EGO_LEN = EGO_FRONT + EGO_REAR
EGO_CX = (EGO_FRONT - EGO_REAR) / 2                       # tâm hộp xe trước trục sau 1.46 m
# lưới mặt đường quanh xe (hệ ego lúc t): x ∈ [−32, 96), y ∈ [−64, 64), ô 0.5 m
RX0, RY1, RRES, RN = -32.0, 64.0, 0.5, 256
COMFORT = dict(lon_max=2.40, lon_min=-4.05, lat=4.89, jerk=8.37, lon_jerk=4.13, yaw_rate=0.95, yaw_acc=1.93)
TTC_DT = (0.3, 0.6, 0.9)


# --------------------------------------------------------------------------- hộp chữ nhật xoay
def box_corners(x, y, th, length, width, cx=0.0):
    """Tâm hộp = (x, y) + cx dọc hướng th. Ra [..., 4, 2]."""
    x, y, th = np.asarray(x, float), np.asarray(y, float), np.asarray(th, float)
    c, s = np.cos(th), np.sin(th)
    mx, my = x + cx * c, y + cx * s
    hl, hw = np.asarray(length, float) / 2, np.asarray(width, float) / 2
    dx = np.stack([hl, hl, -hl, -hl], -1)
    dy = np.stack([hw, -hw, -hw, hw], -1)
    if np.ndim(dx) < np.ndim(mx) + 1:
        dx, dy = np.broadcast_to(dx, mx.shape + (4,)), np.broadcast_to(dy, mx.shape + (4,))
    px = mx[..., None] + c[..., None] * dx - s[..., None] * dy
    py = my[..., None] + s[..., None] * dx + c[..., None] * dy
    return np.stack([px, py], -1)


def boxes_overlap(A, B):
    """A [..., 4, 2], B [..., 4, 2] (broadcast được) → bool [...]. Định lý trục tách (SAT)."""
    sep = None
    for P in (A, B):
        for e in (P[..., 1, :] - P[..., 0, :], P[..., 2, :] - P[..., 1, :]):
            n = np.stack([-e[..., 1], e[..., 0]], -1)[..., None, :]          # [..., 1, 2]
            pa, pb = (A * n).sum(-1), (B * n).sum(-1)                         # [..., 4]
            s = (pa.max(-1) < pb.min(-1)) | (pb.max(-1) < pa.min(-1))
            sep = s if sep is None else (sep | s)
    return ~sep


# --------------------------------------------------------------------------- mặt đường
def rasterize(polys_local):
    """polys_local: list (exterior [n, 2], [interior [m, 2], ...]) trong hệ ego → lưới bool [RN, RN].
    Hàng i ↔ x = RX0 + RRES·i (tăng dần ra trước); cột j ↔ y = RY1 − RRES·j (cột 0 = bên trái)."""
    im = Image.new("L", (RN, RN), 0)
    d = ImageDraw.Draw(im)

    def pix(p):
        p = np.asarray(p, float)
        return [(float(c), float(r)) for r, c in zip((p[:, 0] - RX0) / RRES, (RY1 - p[:, 1]) / RRES)]

    for ext, holes in polys_local:
        if len(ext) >= 3:
            d.polygon(pix(ext), fill=1)
    for ext, holes in polys_local:
        for h in holes:
            if len(h) >= 3:
                d.polygon(pix(h), fill=0)
    return np.asarray(im, dtype=bool)


def lookup(raster, pts):
    """pts [..., 2] hệ ego → bool; điểm ra ngoài lưới coi như hợp lệ (không biết)."""
    i = np.floor((pts[..., 0] - RX0) / RRES).astype(int)
    j = np.floor((RY1 - pts[..., 1]) / RRES).astype(int)
    out = (i < 0) | (i >= RN) | (j < 0) | (j >= RN)
    ii, jj = np.clip(i, 0, RN - 1), np.clip(j, 0, RN - 1)
    return out | raster[ii, jj]


# --------------------------------------------------------------------------- tiến độ dọc đường thật
def progress_along(path, pts):
    """path [M, 2] (bắt đầu tại gốc), pts [P, 2] → quãng đường chiếu lên path [P]."""
    a, b = path[:-1], path[1:]
    ab = b - a
    L = np.linalg.norm(ab, axis=-1)
    cum = np.r_[0, np.cumsum(L)][:-1]
    ap = pts[:, None, :] - a[None]
    t = np.clip((ap * ab[None]).sum(-1) / np.maximum(L ** 2, 1e-9)[None], 0, 1)
    proj = a[None] + t[..., None] * ab[None]
    d = np.linalg.norm(pts[:, None, :] - proj, axis=-1)
    k = d.argmin(1)
    return cum[k] + t[np.arange(len(pts)), k] * L[k]


def centerline(gt):
    """Thay cho tuyến đường thật: gốc → 8 điểm quỹ đạo người lái → kéo dài 200 m theo hướng cuối."""
    pts = np.vstack([[0.0, 0.0], gt[:, :2]])
    th = gt[-1, 2]
    return np.vstack([pts, pts[-1] + 200.0 * np.array([np.cos(th), np.sin(th)])])


# --------------------------------------------------------------------------- 5 điểm
def comfort(traj, v0):
    """traj [T, 8, 3], v0 = (vx, vy) lúc t → C [T] ∈ {0, 1}."""
    T = len(traj)
    P = np.concatenate([np.zeros((T, 1, 2)), traj[:, :, :2]], 1)             # [T, 9, 2]
    th = np.concatenate([np.zeros((T, 1)), traj[:, :, 2]], 1)                 # [T, 9]
    seg = np.diff(P, axis=1) / DT                                              # [T, 8, 2]
    vel = np.concatenate([np.broadcast_to(np.asarray(v0, float)[None, None], (T, 1, 2)), seg], 1)  # [T, 9, 2]
    hd = np.stack([np.cos(th), np.sin(th)], -1)
    v_lon = (vel * hd).sum(-1)                                                 # [T, 9]
    a_lon = np.diff(v_lon, axis=1) / DT                                        # [T, 8]
    yaw_rate = wrap(np.diff(th, axis=1)) / DT                                  # [T, 8]
    a_lat = v_lon[:, 1:] * yaw_rate
    yaw_acc = np.diff(yaw_rate, axis=1) / DT
    acc = np.diff(vel, axis=1) / DT                                            # [T, 8, 2]
    jerk = np.linalg.norm(np.diff(acc, axis=1), axis=-1) / DT                  # [T, 7]
    lon_jerk = np.diff(a_lon, axis=1) / DT
    ok = ((a_lon <= COMFORT["lon_max"]) & (a_lon >= COMFORT["lon_min"])).all(1)
    ok &= (np.abs(a_lat) <= COMFORT["lat"]).all(1) & (np.abs(yaw_rate) <= COMFORT["yaw_rate"]).all(1)
    ok &= (np.abs(yaw_acc) <= COMFORT["yaw_acc"]).all(1)
    ok &= (jerk <= COMFORT["jerk"]).all(1) & (np.abs(lon_jerk) <= COMFORT["lon_jerk"]).all(1)
    return ok.astype(np.float32)


def _agents_steps(agents):
    """agents: list 9 phần tử (khung t, t+0.5 … t+4) của (boxes [n, 5], type [n], track id [n] int).
    Bỏ vật đang chồng lên xe mình lúc t (thường là lỗi nhãn). Ra 8 bước tương lai đã đệm: B [8, A, 4, 2], typ [8, A], ok [8, A]."""
    b0, t0, k0 = agents[0]
    bad = np.zeros(0, np.int64)
    if len(b0):
        ego0 = box_corners(0.0, 0.0, 0.0, EGO_LEN, EGO_WIDTH, EGO_CX)
        hit = boxes_overlap(ego0[None], box_corners(b0[:, 0], b0[:, 1], b0[:, 2], b0[:, 3], b0[:, 4]))
        bad = np.asarray(k0)[hit]
    steps = []
    for boxes, typ, trk in agents[1:9]:
        keep = ~np.isin(np.asarray(trk), bad)
        steps.append((boxes[keep], typ[keep]))
    A = max(1, max(len(b) for b, _ in steps))
    B = np.zeros((8, A, 4, 2))
    typ = np.zeros((8, A), np.int8)
    ok = np.zeros((8, A), bool)
    centers = np.zeros((8, A, 2))
    for s, (b, t) in enumerate(steps):
        n = len(b)
        if n:
            B[s, :n] = box_corners(b[:, 0], b[:, 1], b[:, 2], b[:, 3], b[:, 4])
            typ[s, :n], ok[s, :n], centers[s, :n] = t, True, b[:, :2]
    return B, typ, ok, centers


def pdm_labels(trajs, gt, agents, v0, raster=None):
    """trajs [T, 8, 3] (vd. 256 vocab + 1 quỹ đạo thật) → nhãn [T, 5] = NC, DAC, TTC, EP, C (float32)."""
    T = len(trajs)
    x, y, th = trajs[..., 0], trajs[..., 1], trajs[..., 2]                     # [T, 8]
    ego = box_corners(x, y, th, EGO_LEN, EGO_WIDTH, EGO_CX)                     # [T, 8, 4, 2]
    B, typ, ok, centers = _agents_steps(agents)                                 # [8, A, ...]
    P = np.concatenate([np.zeros((T, 1, 2)), trajs[:, :, :2]], 1)
    speed = np.linalg.norm(np.diff(P, axis=1), axis=-1) / DT                    # [T, 8]

    # NC: chạm ở bước s, xe mình đang chạy, vật không nằm sau trục sau xe mình (bị tông từ sau: không phải lỗi mình)
    hit = boxes_overlap(ego[:, :, None], B[None]) & ok[None]                   # [T, 8, A]
    c, s_ = np.cos(th)[..., None], np.sin(th)[..., None]
    rel = centers[None] - np.stack([x, y], -1)[:, :, None]                     # [T, 8, A, 2]
    rel_x = rel[..., 0] * c + rel[..., 1] * s_
    fault = hit & (speed[..., None] > 0.5) & (rel_x > 0.0)
    pen = np.where(np.isin(typ, AGENT_TYPES), 0.0, 0.5)[None]                  # [1, 8, A]
    nc = np.where(fault, pen, 1.0).min(axis=(1, 2))

    # DAC: 4 góc xe ở cả 8 bước nằm trong mặt đường
    if raster is None:
        dac = np.ones(T)
    else:
        dac = lookup(raster, ego).all(axis=(1, 2)).astype(float)

    # TTC: chiếu xe mình tới trước 0.3 / 0.6 / 0.9 s với vận tốc hiện tại, so với vật ở cùng bước
    ttc = np.ones(T)
    for d in TTC_DT:
        sh = (speed * d)[..., None, None] * np.stack([np.cos(th), np.sin(th)], -1)[:, :, None, :]
        hit2 = boxes_overlap((ego + sh)[:, :, None], B[None]) & ok[None]
        bad = hit2 & (speed[..., None] > 0.05) & (rel_x > 0.0) & np.isin(typ, AGENT_TYPES)[None]
        ttc[bad.any(axis=(1, 2))] = 0.0
    ttc[nc < 1] = 0.0

    # EP: tiến độ dọc đường người lái, chia cho tiến độ lớn nhất trong các quỹ đạo "làm được":
    # NC, DAC, TTC đều 1 và êm (C = 1, tức tăng tốc được từ vận tốc hiện tại), cộng quỹ đạo thật (hàng cuối).
    # Bản v1 chỉ đòi NC, DAC: quỹ đạo vocab phóng 58 m từ xe đang đứng cũng tính, làm EP quỹ đạo thật chỉ còn ≈ 0.52.
    cm = comfort(trajs, v0)
    prog = progress_along(centerline(gt), trajs[:, -1, :2])
    safe = (nc == 1) & (dac == 1) & (ttc == 1) & (cm == 1)
    safe[-1] = True
    pmax = prog[safe].max()
    ep = np.ones(T) if pmax < 5.0 else np.clip(prog / pmax, 0, 1)
    return np.stack([nc, dac, ttc, ep, cm], -1).astype(np.float32)


def fix_ep_v1(lab):
    """Đổi nhãn bản pdm_xap_xi_v1 sang cách tính EP mới mà không cần tính lại hình học.
    lab [N, T, 5], hàng cuối = quỹ đạo thật. EP_v1 = prog / pmax_v1, nên EP_mới = EP_v1 / max(EP_v1 trên tập làm được)."""
    lab = np.array(lab, np.float32)
    nc, dac, ttc, ep, cm = (lab[..., i] for i in range(5))
    safe = (nc == 1) & (dac == 1) & (ttc == 1) & (cm == 1)
    safe[:, -1] = True
    m = np.where(safe, ep, 0).max(1, keepdims=True)
    lab[..., 3] = np.where(m > 0, np.clip(ep / np.maximum(m, 1e-6), 0, 1), 1.0)
    return lab


def pdms(lab):
    """lab [..., 5] → PDMS [...] = NC·DAC·(5·TTC + 5·EP + 2·C)/12."""
    lab = np.asarray(lab, float)
    return lab[..., 0] * lab[..., 1] * (5 * lab[..., 2] + 5 * lab[..., 3] + 2 * lab[..., 4]) / 12


# --------------------------------------------------------------------------- BEV đáp án [3, 64, 64]
VEH_CH = (0, 1, 3, 4, 5, 6)    # kênh 0: xe, xe đạp, vật cản; kênh 1: người đi bộ; kênh 2: mặt đường


def bev_target(agents0, raster=None, ss=4):
    """Lưới 64 × 64, ô 1 m, xe ở giữa, đầu xe hướng lên: hàng 0 = x ∈ [31, 32), cột 0 = y ∈ [31, 32) (bên trái)."""
    boxes, typ, _ = agents0
    out = np.zeros((3, 64, 64), np.uint8)
    n = 64 * ss
    for ch, types in ((0, VEH_CH), (1, (2,))):
        im = Image.new("L", (n, n), 0)
        d = ImageDraw.Draw(im)
        for b, t in zip(boxes, typ):
            if int(t) not in types:
                continue
            cs = box_corners(b[0], b[1], b[2], b[3], b[4])
            d.polygon([(float((32 - py) * ss), float((32 - px) * ss)) for px, py in cs], fill=255)
        a = np.asarray(im, np.float32).reshape(64, ss, 64, ss).mean((1, 3)) / 255
        out[ch] = a >= 0.25
    if raster is not None:
        sub = raster[0:128, 64:192].reshape(64, 2, 64, 2).mean((1, 3))[::-1]
        out[2] = sub >= 0.5
    return out


# --------------------------------------------------------------------------- vocab
def to4(traj):
    """[..., 8, 3] (x, y, θ) → [..., 8, 4] (x, y, cos θ, sin θ)."""
    return np.concatenate([traj[..., :2], np.cos(traj[..., 2:3]), np.sin(traj[..., 2:3])], -1)


def kmeans_vocab(gt, k=256, iters=40, seed=0, w_dir=5.0, max_pts=200_000):
    """gt [N, 8, 3] → vocab [k, 8, 4]. Phân cụm trên x, y và 5·(cos θ, sin θ) (để hướng không bị x, y lấn át)."""
    rng = np.random.default_rng(seed)
    X = to4(gt).astype(np.float64)
    if len(X) > max_pts:
        X = X[rng.choice(len(X), max_pts, replace=False)]
    F = X.copy()
    F[..., 2:] *= w_dir
    F = F.reshape(len(F), -1)
    # k-means++
    C = [F[rng.integers(len(F))]]
    d2 = ((F - C[0]) ** 2).sum(1)
    for _ in range(1, k):
        C.append(F[rng.choice(len(F), p=d2 / d2.sum())] if d2.sum() > 0 else F[rng.integers(len(F))])
        d2 = np.minimum(d2, ((F - C[-1]) ** 2).sum(1))
    C = np.stack(C)
    for _ in range(iters):
        lab = np.concatenate([(((F[i:i + 20000, None] - C[None]) ** 2).sum(-1)).argmin(1) for i in range(0, len(F), 20000)])
        for j in range(k):
            m = lab == j
            if m.any():
                C[j] = F[m].mean(0)
            else:
                C[j] = F[rng.integers(len(F))]
    V = C.reshape(k, 8, 4)
    V[..., 2:] /= w_dir
    V[..., 2:] /= np.maximum(np.linalg.norm(V[..., 2:], axis=-1, keepdims=True), 1e-6)
    return V.astype(np.float32)


def vocab3(vocab4):
    """[k, 8, 4] → [k, 8, 3] (θ = atan2(sin, cos))."""
    return np.concatenate([vocab4[..., :2], np.arctan2(vocab4[..., 3:4], vocab4[..., 2:3])], -1)
