"""Dò trọng số chọn quỹ đạo (notebook 09). Không train lại: mạng giữ nguyên, chỉ đổi công thức chọn.

Công thức chọn của mô hình (wmad/model.py, mục 7.4 của sổ tay):
    Score = w_im·log p_im + w_NC·log NC + w_DAC·log DAC + w_TTC·log TTC + w_EP·log EP + w_C·log C     (⑦, 256 quỹ đạo)
    top-k theo Score → Final = Score + λ·log ŝ (⑥) → argmax
Mặc định mọi trọng số = 1, λ = 1, k = 16 (chưa từng dò).

Cách làm: chạy mô hình MỘT lần trên tập val, lưu log p_im, log 5 điểm phụ và ŝ của CẢ 256 quỹ đạo (⑥ chấm hết 256,
không chỉ top-16, vì đổi trọng số thì top-16 đổi). Sau đó mỗi bộ trọng số chỉ là phép cộng trên mảng numpy (vài chục ms),
và PDMS (xấp xỉ) của quỹ đạo được chọn tra ngay từ nhãn labels.npy (có nhãn cho cả 256 quỹ đạo).

Chỉ tỉ lệ giữa các trọng số mới quan trọng (nhân tất cả với cùng một số thì argmax không đổi), nên giữ w_im = 1.

Điều kiện khớp lệnh (notebook 12, tuỳ chọn, mặc định tắt): quỹ đạo "khớp lệnh" = lệch ≥ thang m về phía lệnh rẽ sau 4 s
(D["khop"] [N, 256], chỉ khác 0 ở cảnh có lệnh trái/phải; giống model.khop_lenh).
    w_cmd > 0        → Score += w_cmd · khớp_lệnh (thưởng quỹ đạo khớp lệnh trước khi lấy top-k)
    du_phong = True  → nếu top-k có quỹ đạo khớp lệnh thì chỉ chọn trong các quỹ đạo đó
"""
from collections import defaultdict

import numpy as np

SUB = ("NC", "DAC", "TTC", "EP", "C")
MAC_DINH = {"w_im": 1.0, "w_NC": 1.0, "w_DAC": 1.0, "w_TTC": 1.0, "w_EP": 1.0, "w_C": 1.0, "lam": 1.0, "top_k": 16}
LUOI = {
    "w_NC": [0, 0.5, 1, 1.5, 2, 3, 4, 6, 8],
    "w_DAC": [0, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32],   # lần chạy f3_v1 đầu tiên chạm biên 8
    "w_TTC": [0, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12],
    "w_EP": [0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6],
    "w_C": [0, 0.5, 1, 2, 4, 8],
    "lam": [0, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32],     # lần chạy f3_v1 đầu tiên chạm biên 8
    "top_k": [4, 8, 16, 32, 64, 128, 256],
}
LUOI_LENH = {"w_cmd": [0, 0.5, 1, 2, 4, 8, 16, 32, 64]}           # notebook 12: thưởng quỹ đạo khớp lệnh


def tu_cfg(cfg):
    """Công thức chọn đang lưu trong checkpoint (Cfg) → dict cùng dạng MAC_DINH."""
    return {"w_im": float(cfg.w_im), **{f"w_{s}": float(w) for s, w in zip(SUB, cfg.w_sub)}, "lam": float(cfg.lam),
            "top_k": int(cfg.top_k)}


def pdms_np(lab):
    """[..., 5] (NC, DAC, TTC, EP, C) → PDMS xấp xỉ = NC·DAC·(5·TTC + 5·EP + 2·C)/12 (giống wmad/train.py)."""
    lab = lab.astype(np.float32)
    return lab[..., 0] * lab[..., 1] * (5 * lab[..., 2] + 5 * lab[..., 3] + 2 * lab[..., 4]) / 12


# --------------------------------------------------------------------------- chạy mô hình một lần (cần torch)
def diem_tat_ca(model, loader, dev, chunk=64, log_every=10):
    """Với mỗi cảnh: ⑦ chấm 256 quỹ đạo, ⑥ chấm CẢ 256. Trả về mảng numpy:
    lp_im [N, 256] = log p_im; ls_sub [N, 256, 5] = log điểm phụ của ⑦; p7 [N, 256, 5] fp16 = điểm phụ ⑦;
    p6 [N, 256, 5] fp16 = 5 điểm của ⑥; s_wm [N, 256] = ŝ; lab [N, 257, 5] fp16 = nhãn (hàng 256 = người lái);
    chon_goc [N] = quỹ đạo model.select chọn với công thức mặc định (để kiểm tra numpy tái tạo đúng); ego, gt, idx."""
    import time

    import torch
    import torch.nn.functional as F

    from .model import wm_score

    model.eval()
    cfg = model.cfg
    acc = defaultdict(list)
    t0, n_b = time.time(), len(loader)
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            img = batch["img"].to(dev, non_blocking=True)
            ego = batch["ego"].to(dev, non_blocking=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                z = model.encode(img, ego)
                traj_tok, im, sub, _ = model.plan(z, ego)
                B, K = im.shape
                s5 = torch.cat([model.wm(z[:, :65], traj_tok[s:s + chunk].unsqueeze(0).expand(B, -1, -1), cfg.dt_idx)[1]
                                for s in range(0, K, chunk)], 1)                      # [B, 256, 5]
                res = model.infer(img, ego)
            best, _ = model.select(res)
            p6 = torch.sigmoid(s5.float())
            acc["lp_im"].append(F.log_softmax(im.float(), -1).cpu().numpy())
            acc["ls_sub"].append(F.logsigmoid(sub.float()).cpu().numpy())
            acc["p7"].append(torch.sigmoid(sub.float()).cpu().numpy().astype(np.float16))
            acc["p6"].append(p6.cpu().numpy().astype(np.float16))
            acc["s_wm"].append(wm_score(p6).cpu().numpy())
            acc["chon_goc"].append(best.cpu().numpy())
            acc["lab"].append(batch["labels"].numpy().astype(np.float16))
            acc["ego"].append(batch["ego"].numpy())
            acc["gt"].append(batch["gt"].numpy())
            acc["idx"].append(batch["idx"].numpy())
            if log_every and ((bi + 1) % log_every == 0 or bi + 1 == n_b):
                print(f"  {bi + 1}/{n_b} lô, {time.time() - t0:.0f} s", flush=True)
    D = {k: np.concatenate(v) for k, v in acc.items()}
    D["vocab"] = model.vocab.cpu().numpy()
    return D


def chuan_bi(D, thang=2.0):
    """Thêm các mảng dùng lại nhiều lần: P [N, 256] PDMS xấp xỉ của từng quỹ đạo vocab, log ŝ,
    khop [N, 256] quỹ đạo khớp lệnh rẽ (lệch ≥ thang m về phía lệnh)."""
    from .lenh_lai import ma_tran_khop
    D["P"] = pdms_np(D["lab"][:, :256])
    D["P_nguoi"] = pdms_np(D["lab"][:, 256])
    D["log_swm"] = np.log(np.maximum(D["s_wm"].astype(np.float32), 1e-6))
    D["khop"] = ma_tran_khop(D["ego"], D["vocab"][:, -1, 1], thang)
    D["thang"] = float(thang)
    return D


# --------------------------------------------------------------------------- chọn quỹ đạo với một bộ trọng số (numpy)
def _lay(D, key, sel):
    return D[key] if sel is None else D[key][sel]


def score7(D, ts, sel=None):
    lp, ls = _lay(D, "lp_im", sel), _lay(D, "ls_sub", sel)
    w = np.array([ts["w_" + s] for s in SUB], np.float32)
    sc = ts["w_im"] * lp + ls @ w                                                      # [n, 256]
    if ts.get("w_cmd", 0):
        sc = sc + np.float32(ts["w_cmd"]) * _lay(D, "khop", sel)
    return sc


def chon(D, ts, sel=None):
    """Bộ trọng số ts → số thứ tự vocab được chọn [n] (giống model.plan + infer + select)."""
    sc = score7(D, ts, sel)
    lw = _lay(D, "log_swm", sel)
    k = int(ts["top_k"])
    if k >= sc.shape[1]:
        idx = np.broadcast_to(np.arange(sc.shape[1]), sc.shape)
    else:
        idx = np.argpartition(-sc, k - 1, axis=1)[:, :k]                              # top-k (không cần thứ tự)
    final = np.take_along_axis(sc, idx, 1) + ts["lam"] * np.take_along_axis(lw, idx, 1)
    if ts.get("du_phong"):                                                             # chỉ chọn trong ứng viên khớp lệnh (nếu có)
        kh = np.take_along_axis(_lay(D, "khop", sel), idx, 1)
        final = np.where(kh.any(1, keepdims=True) & ~kh, -np.inf, final)
    return np.take_along_axis(idx, final.argmax(1)[:, None], 1)[:, 0]


def top_k_idx(D, ts, sel=None):
    sc = score7(D, ts, sel)
    k = min(int(ts["top_k"]), sc.shape[1])
    return np.argpartition(-sc, k - 1, axis=1)[:, :k]


def danh_gia(D, best, sel=None):
    """Điểm (nhãn xấp xỉ) của quỹ đạo được chọn: PDMS, 5 điểm phụ, tỉ lệ đâm, L2 4 s so với người lái."""
    lab = D["lab"] if sel is None else D["lab"][sel]
    P = D["P"] if sel is None else D["P"][sel]
    gt = D["gt"] if sel is None else D["gt"][sel]
    r = np.arange(len(best))
    L = lab[r, best].astype(np.float32)                                                # [n, 5]
    out = {"PDMS": float(P[r, best].mean())}
    out.update({s: float(L[:, i].mean()) for i, s in enumerate(SUB)})
    out["ty_le_dam"] = float((L[:, 0] < 1).mean())
    out["l2_4s"] = float(np.linalg.norm(D["vocab"][best, -1, :2] - gt[:, -1, :2], axis=-1).mean())
    return out


def pdms_tung_canh(D, best, sel=None):
    P = D["P"] if sel is None else D["P"][sel]
    return P[np.arange(len(best)), best]


# --------------------------------------------------------------------------- dò
def do_tim(D, sel=None, bat_dau=None, luoi=None, vong=3, eps=1e-4, in_ra=False):
    """Dò từng trọng số một (coordinate search) trên lưới, lặp tới khi không còn cải thiện (tối đa `vong` vòng).
    Chỉ nhận thay đổi nếu PDMS tăng > eps (0.01 điểm), tránh chạy theo nhiễu. → (bộ tốt nhất, PDMS, lịch sử)."""
    luoi = luoi or LUOI
    tot = dict(bat_dau or MAC_DINH)
    f = danh_gia(D, chon(D, tot, sel), sel)["PDMS"]
    lich_su = [(0, "bắt đầu", None, f)]
    for v in range(1, vong + 1):
        doi = False
        for k, vals in luoi.items():
            for x in vals:
                if x == tot[k]:
                    continue
                ts = {**tot, k: x}
                s = danh_gia(D, chon(D, ts, sel), sel)["PDMS"]
                if s > f + eps:
                    tot, f, doi = ts, s, True
                    lich_su.append((v, k, x, f))
                    if in_ra:
                        print(f"  vòng {v}: {k} = {x:g} → PDMS {100 * f:.2f}")
        if not doi:
            break
    return tot, f, lich_su


def chia_theo_log(logs, so_phan=4, seed=0):
    """Chia cảnh thành so_phan phần theo log (cảnh cùng log rất giống nhau, không được nằm ở cả 2 phía)."""
    u = np.unique(logs)
    perm = np.random.default_rng(seed).permutation(len(u))
    phan_log = dict(zip(u[perm], np.arange(len(u)) % so_phan))
    return np.array([phan_log[l] for l in logs])


def kiem_dinh_cheo(D, phan, goc=None, **kw):
    """Dò trên (so_phan − 1) phần, chọn trên phần còn lại → lựa chọn "ngoài mẫu" cho mọi cảnh (đánh giá trung thực)."""
    goc = goc or MAC_DINH
    best = np.zeros(len(phan), np.int64)
    bo = []
    for p in np.unique(phan):
        tr, te = np.nonzero(phan != p)[0], np.nonzero(phan == p)[0]
        ts, f, _ = do_tim(D, tr, bat_dau=goc, **kw)
        best[te] = chon(D, ts, te)
        bo.append({"phan": int(p), "so_canh_do": len(tr), "so_canh_thu": len(te), "trong_so": ts, "pdms_do": f,
                   "pdms_thu": danh_gia(D, best[te], te)["PDMS"],
                   "pdms_thu_mac_dinh": danh_gia(D, chon(D, goc, te), te)["PDMS"]})
    return best, bo


def ci_theo_log(d, logs, B=2000, seed=0):
    """Khoảng tin cậy 95 % của trung bình d, bootstrap theo log (lấy lại cả log, không lấy lẻ từng cảnh)."""
    u, inv = np.unique(logs, return_inverse=True)
    tong = np.bincount(inv, weights=d, minlength=len(u))
    dem = np.bincount(inv, minlength=len(u))
    i = np.random.default_rng(seed).integers(0, len(u), (B, len(u)))
    m = tong[i].sum(1) / np.maximum(dem[i].sum(1), 1)
    return np.percentile(m, [2.5, 97.5])


def do_nhay(D, ts, luoi=None, sel=None):
    """Giữ các trọng số khác ở ts, đổi từng trọng số trên lưới → {tên: [(giá trị, điểm), …]}."""
    luoi = luoi or LUOI
    out = {}
    for k, vals in luoi.items():
        out[k] = [(x, danh_gia(D, chon(D, {**ts, k: x}, sel), sel)) for x in vals]
    return out


# --------------------------------------------------------------------------- chẩn đoán
def auc(score, y):
    """Diện tích dưới đường ROC: xác suất một quỹ đạo an toàn (y = 1) được chấm cao hơn một quỹ đạo không an toàn."""
    score = np.asarray(score, np.float64).ravel()
    y = np.asarray(y).ravel().astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = np.empty(len(score))
    r[np.argsort(score, kind="mergesort")] = np.arange(1, len(score) + 1)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def nhom_tinh_huong(ego, gt):
    """Giống notebook 04 (navtest), tính từ trạng thái xe và quỹ đạo người lái của cảnh val."""
    v = np.hypot(ego[:, 0], ego[:, 1])
    x, y = gt[:, -1, 0], gt[:, -1, 1]
    return {"đang chạy rồi dừng (v > 3 m/s, đi < 8 m)": (v > 3) & (x < 8), "xuất phát (v < 0.5, đi > 4 m)": (v < .5) & (x > 4),
            "chậm (0.5–5 m/s)": (v >= .5) & (v < 5), "vừa (5–10 m/s)": (v >= 5) & (v < 10), "nhanh (> 10 m/s)": v >= 10,
            "đi thẳng (|y| < 1 m)": np.abs(y) < 1, "rẽ nhẹ (1–5 m)": (np.abs(y) >= 1) & (np.abs(y) < 5),
            "rẽ trái gắt (y > 5 m)": y > 5, "rẽ phải gắt (y < −5 m)": y < -5, "TẤT CẢ": np.ones(len(gt), bool)}


def chan_doan(D, ts=None):
    """Lỗi nằm ở đâu: ⑦/⑥ đoán sai, hay đoán đúng nhưng công thức chọn chưa nghe theo?"""
    ts = ts or MAC_DINH
    N = len(D["P"])
    r = np.arange(N)
    best = chon(D, ts)
    top = top_k_idx(D, ts)
    lab = D["lab"][:, :256].astype(np.float32)
    out = {"auc": {}}
    for i, s in enumerate(SUB[:3]):                                    # NC, DAC, TTC: nhãn 0/1
        y = lab[..., i] >= 0.5
        out["auc"][s] = {"⑦": auc(D["p7"][..., i], y), "⑥": auc(D["p6"][..., i], y), "ty_le_an_toan": float(y.mean())}
    out["pdms"] = {"chọn hiện tại": float(D["P"][r, best].mean()),
                   f"tốt nhất trong top-{int(ts['top_k'])} hiện tại": float(np.take_along_axis(D["P"], top, 1).max(1).mean()),
                   "tốt nhất trong 256 (oracle)": float(D["P"].max(1).mean()),
                   "người lái": float(D["P_nguoi"].mean())}
    dam = lab[r, best, 0] < 1
    p_nc = D["p7"][r, best, 0].astype(np.float32)
    nc_top = np.take_along_axis(lab[..., 0], top, 1)                    # NC thật của top-k
    out["cảnh chọn quỹ đạo đâm"] = {
        "số cảnh": int(dam.sum()), "tỉ lệ": float(dam.mean()),
        "⑦ đã đoán NC < 0.5 (biết nguy hiểm mà vẫn chọn)": float((p_nc[dam] < 0.5).mean()) if dam.any() else float("nan"),
        "⑦ đoán NC ≥ 0.5 (không thấy nguy hiểm)": float((p_nc[dam] >= 0.5).mean()) if dam.any() else float("nan"),
        "top-k có quỹ đạo không đâm (chọn lại là sửa được)": float((nc_top[dam] >= 1).any(1).mean()) if dam.any() else float("nan"),
        "NC ⑦ đoán trung bình cho quỹ đạo đã chọn": float(p_nc[dam].mean()) if dam.any() else float("nan"),
    }
    return out


def cham_bien(ts, luoi=None):
    """Trọng số nào nằm ở đầu/cuối lưới (có thể tốt hơn nữa nếu mở rộng lưới). Trọng số = 0 thì không tính: không âm được."""
    luoi = luoi or LUOI
    return [k for k, v in luoi.items() if len(v) > 1 and (ts[k] == max(v) or (ts[k] == min(v) and min(v) > 0))]
