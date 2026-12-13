"""So sánh hai lần train (vd. 1 cam và 3 cam) trên cùng một cảnh: 3 ảnh camera (L0, F0, R0) có chiếu quỹ đạo,
bản đồ nhìn từ trên xuống có hộp xe chạy theo từng quỹ đạo, bảng điểm từng tiêu chí. Dùng ở notebook 08.

Chỉ cần numpy, matplotlib, PIL (cv2 nếu có để chiếu méo ảnh). Toạ độ: hệ ego lúc t (x trước, y trái).
"""
import logging
import warnings

import numpy as np

from . import scene_viz as V
from . import v2_viz as W
from .meta import CUR, frame_key, pose_se2, to_global, to_local

CAMS = ("CAM_L0", "CAM_F0", "CAM_R0")
TEN_CAM = {"CAM_L0": "camera trái trước (L0)", "CAM_F0": "camera trước (F0)", "CAM_R0": "camera phải trước (R0)"}
MAU = {"nguoi_lai": V.MAU["nguoi_lai"], "a": "#7048e8", "b": "#d62728"}
logging.getLogger("matplotlib.legend").setLevel(logging.ERROR)   # camera bên không thấy quỹ đạo → legend rỗng, bỏ cảnh báo


def thu_nho(img, cam, k=0.5):
    """Thu nhỏ ảnh camera cho nhanh, đồng thời nhân ma trận nội K (2 hàng đầu) với k để phép chiếu vẫn đúng."""
    from PIL import Image
    im = Image.fromarray(np.asarray(img)[..., :3])
    im = im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))), Image.BILINEAR)
    K = np.array(cam["cam_intrinsic"], np.float64).copy()
    K[:2] *= k
    return np.asarray(im), dict(cam, cam_intrinsic=K)


def ve_bang(ax, cot, hang, tieu_de=None):
    """Bảng điểm: cot = tên cột; hang = [(nhãn, màu, {cột: giá trị 0–1 hoặc None})]. Ô tô màu đỏ → xanh theo giá trị."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    cmap = plt.get_cmap("RdYlGn")
    ax.clear(); ax.axis("off")
    x0 = 2.6
    ax.set_xlim(0, x0 + len(cot)); ax.set_ylim(len(hang) + 1.05, -0.1)
    for j, c in enumerate(cot):
        ax.text(x0 + j + 0.5, 0.5, c, ha="center", va="center", fontsize=10.5, weight="bold")
    for i, (nhan, mau, d) in enumerate(hang):
        ax.text(0.05, i + 1.5, nhan, ha="left", va="center", fontsize=10.5, color=mau, weight="bold")
        for j, c in enumerate(cot):
            v = d.get(c)
            ok = v is not None and np.isfinite(v)
            ax.add_patch(Rectangle((x0 + j + 0.04, i + 1.06), 0.92, 0.88, fc=cmap(float(v)) if ok else "#f1f3f5",
                                   ec="none", alpha=0.55))
            ax.text(x0 + j + 0.5, i + 1.5, f"{v:.2f}" if ok else "—", ha="center", va="center", fontsize=10)
    if tieu_de:
        ax.set_title(tieu_de, fontsize=10, loc="left")


def _bo_cuc(title, cot, hang, ghi_chu, tieu_de_bang):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(16, 10), dpi=100)
    fig.text(0.008, 0.993, title, fontsize=12.5, ha="left", va="top", weight="bold", wrap=True)
    ax_cam = [fig.add_axes([0.004 + i * 0.332, 0.585, 0.326, 0.315]) for i in range(3)]
    ax_b = fig.add_axes([0.006, 0.01, 0.33, 0.56])
    ax_t = fig.add_axes([0.36, 0.25, 0.63, 0.29])
    ve_bang(ax_t, cot, hang, tieu_de_bang)
    fig.text(0.36, 0.225, "\n".join(ghi_chu), fontsize=10, ha="left", va="top", linespacing=1.55)
    return fig, ax_cam, ax_b


def _ve_cam(ax, img, cam, loc, tieu_de, chu_thich):
    if img is None:
        ax.clear(); ax.axis("off")
        ax.text(0.5, 0.5, "không có ảnh", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(tieu_de, fontsize=9)
        return
    with warnings.catch_warnings():                  # camera bên không thấy quỹ đạo nào → legend rỗng
        warnings.simplefilter("ignore")
        V.draw_camera(ax, img, cam, loc, title=tieu_de)
    lg = ax.get_legend()
    if lg is not None and not chu_thich:
        lg.remove()


def _ts(fps, hold):
    return np.r_[np.zeros(int(hold * fps)), np.arange(0, 4.0 + 1e-9, 1 / fps), np.full(int(hold * fps), 4.0)]


def render_v1(fl, trajs, cot, hang, imgs, geoms=None, fps=10, hold=1.0, title="", ghi_chu=(), tieu_de_bang=None, k_anh=0.5):
    """Cảnh thật (navtest): khung hình video ≈ 6 s.

    fl: 14 khung metadata (khung t ở CUR); trajs: {nhãn: (traj [8, 3] hệ ego lúc t, màu, "dac"/"vien")};
    imgs: {cam: {meta.frame_key: ảnh RGB}} ảnh thật đã ghi (2 Hz). Camera đổi ảnh mỗi 0.5 s, quỹ đạo còn lại được chiếu
    vào hệ ego của khung ảnh đó. Xe khác chạy đúng như dữ liệu ghi lại.
    """
    import matplotlib.pyplot as plt
    origin = pose_se2(fl[CUR])
    tracks = V.agents_track(fl, origin)
    geoms = geoms or {}
    den = V.MapLayers.lights(geoms, fl[CUR].get("traffic_lights"))
    fig, ax_cam, ax_b = _bo_cuc(title, cot, hang, ghi_chu, tieu_de_bang)
    tt = np.r_[0.0, np.arange(1, 9) * 0.5]
    g = {nhan: to_global(origin, np.r_[np.zeros((1, 3)), tr]) for nhan, (tr, _, _) in trajs.items()}
    out, da_ve = [], None
    for t in _ts(fps, hold):
        k = int(np.clip(np.floor(t / 0.5 + 1e-6), 0, 8))
        if k != da_ve:
            for ax, c in zip(ax_cam, CAMS):
                kk = k
                while kk > 0 and imgs.get(c, {}).get(_khoa(fl[CUR + kk], c)) is None:
                    kk -= 1                                   # thiếu ảnh khung này → dùng ảnh gần nhất trước đó
                f = fl[CUR + kk]
                img = imgs.get(c, {}).get(_khoa(f, c))
                cam = f["cams"][c]
                if img is not None:
                    img, cam = thu_nho(img, cam, k_anh)
                pk = pose_se2(f)
                loc = {nhan: (to_local(pk, gg[tt >= kk * 0.5 - 1e-6])[:, :2], trajs[nhan][1]) for nhan, gg in g.items()}
                _ve_cam(ax, img, cam, loc, f"{TEN_CAM[c]} · ảnh thật t + {kk * 0.5:.1f} s", c == "CAM_F0")
            da_ve = k
        V.draw_bev(ax_b, geoms, tracks, trajs, t, title=f"nhìn từ trên xuống · t + {t:.1f} s", lights=den)
        out.append(V.fig_to_rgb(fig))
    plt.close(fig)
    return out


def _khoa(f, cam):
    try:
        return frame_key(f, cam)
    except (KeyError, TypeError):
        return None


def render_v2(canh, trajs, cot, hang, imgs, geoms=None, duong_nguoi=None, fps=10, hold=1.0, title="", ghi_chu=(),
              tieu_de_bang=None, k_anh=0.5):
    """Cảnh tổng hợp GĐ2 (NAVSIM v2): ảnh camera là ảnh DỰNG NHÂN TẠO lúc t (đứng yên), xe khác đứng yên trong hình.

    canh: kết quả v2_viz.doc_canh_tong_hop (cần khoá "cams"); imgs: {cam: ảnh RGB hoặc None};
    duong_nguoi: [n, 3] đường người lái THẬT của cảnh gốc trong hệ ego của cảnh này (để thấy xe bị đặt lệch bao nhiêu).
    """
    import matplotlib.pyplot as plt
    geoms = geoms or {}
    tracks = W._hop_tinh(canh["hop"])
    den = V.MapLayers.lights(geoms, canh["den"])
    fig, ax_cam, ax_b = _bo_cuc(title, cot, hang, ghi_chu, tieu_de_bang)
    loc = {nhan: (np.r_[np.zeros((1, 2)), tr[:, :2]], mau) for nhan, (tr, mau, _) in trajs.items()}
    if duong_nguoi is not None and len(duong_nguoi) > 1:
        loc["người lái thật (cảnh gốc)"] = (np.asarray(duong_nguoi)[:, :2], MAU["nguoi_lai"])
    for ax, c in zip(ax_cam, CAMS):
        img, cam = imgs.get(c), canh["cams"].get(c)
        if img is not None and cam is not None:
            img, cam = thu_nho(img, cam, k_anh)
        _ve_cam(ax, img if cam is not None else None, cam, loc, f"{TEN_CAM[c]} · ảnh DỰNG NHÂN TẠO lúc t", c == "CAM_F0")
    out = []
    for t in _ts(fps, hold):
        V.draw_bev(ax_b, geoms, tracks, trajs, t, title=f"nhìn từ trên xuống · t + {t:.1f} s (xe khác đứng yên trong hình)",
                   lights=den)
        if duong_nguoi is not None and len(duong_nguoi) > 1:
            W.ve_duong_phu(ax_b, duong_nguoi, MAU["nguoi_lai"], "người lái thật (cảnh gốc)")
            ax_b.legend(loc="lower left", fontsize=7, framealpha=0.85)
        out.append(V.fig_to_rgb(fig))
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- thống kê
def ci(d, B=2000, seed=0):
    """Khoảng tin cậy 95 % (bootstrap) của trung bình d."""
    d = np.asarray(d, np.float64)
    if len(d) == 0:
        return np.nan, np.nan
    i = np.random.default_rng(seed).integers(0, len(d), (B, len(d)))
    return tuple(np.percentile(d[i].mean(1), [2.5, 97.5]))


NGUYEN_NHAN_V1 = ("va chạm (NC = 0)", "ra khỏi đường (DAC = 0)", "quá gần xe khác (TTC = 0)", "đi quá chậm (EP < 0.5)",
                  "điểm thấp khác")


def nguyen_nhan_v1(M):
    """M [N, 5] = NC, DAC, TTC, EP, PDMS → chỉ số nguyên nhân chính cho từng cảnh (theo thứ tự ưu tiên của NGUYEN_NHAN_V1)."""
    M = np.asarray(M)
    return np.select([M[:, 0] == 0, M[:, 1] == 0, M[:, 2] == 0, M[:, 3] < 0.5], [0, 1, 2, 3], 4)


def hinh_so_sanh_v1(nhom, d, A, B, ten_a, ten_b, path, nguong=0.5):
    """Trái: chênh PDMS (B − A) theo tình huống, có khoảng tin cậy 95 %. Phải: nguyên nhân của các cảnh điểm < nguong."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1.15, 1]})
    ten = list(nhom)
    for y, k in enumerate(ten):
        m = nhom[k]
        lo, hi = ci(d[m])
        tb = d[m].mean()
        mau = "#2f9e44" if lo > 0 else ("#e03131" if hi < 0 else "#868e96")
        a1.plot([lo * 100, hi * 100], [y, y], color=mau, lw=3)
        a1.plot(tb * 100, y, "o", color=mau, ms=7)
        a1.text(max(hi * 100, 0) + 0.3, y, f"{tb * 100:+.2f}  (n = {m.sum()})", va="center", fontsize=9)
    a1.axvline(0, color="k", lw=0.8)
    a1.set_yticks(range(len(ten))); a1.set_yticklabels(ten, fontsize=9); a1.invert_yaxis()
    a1.set_xlabel(f"PDMS {ten_b} − {ten_a} (×100), khoảng tin cậy 95 %")
    a1.set_title("Chênh lệch theo tình huống: xanh = chắc chắn tốt hơn, đỏ = chắc chắn kém hơn, xám = chưa rõ", fontsize=10)
    lo_, hi_ = a1.get_xlim(); a1.set_xlim(lo_, hi_ + 1.5)
    na, nb = nguyen_nhan_v1(A), nguyen_nhan_v1(B)
    xa, xb = A[:, 4] < nguong, B[:, 4] < nguong
    ca = np.array([(xa & (na == i)).sum() for i in range(len(NGUYEN_NHAN_V1))])
    cb = np.array([(xb & (nb == i)).sum() for i in range(len(NGUYEN_NHAN_V1))])
    y = np.arange(len(NGUYEN_NHAN_V1))
    a2.barh(y - 0.2, ca, 0.4, color=MAU["a"], label=f"{ten_a} ({xa.sum()} cảnh)")
    a2.barh(y + 0.2, cb, 0.4, color=MAU["b"], label=f"{ten_b} ({xb.sum()} cảnh)")
    for yy, a, b in zip(y, ca, cb):
        a2.text(max(a, b) + 3, yy, f"{a} → {b} ({b - a:+d})", va="center", fontsize=9)
    a2.set_yticks(y); a2.set_yticklabels(NGUYEN_NHAN_V1, fontsize=9); a2.invert_yaxis()
    a2.set_xlim(0, max(ca.max(), cb.max()) * 1.35 + 5)
    a2.set_xlabel("số cảnh"); a2.legend(fontsize=9, loc="lower right")
    a2.set_title(f"Các cảnh bị điểm thấp (PDMS < {nguong}): lỗi chính là gì", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
    return path


V2_LOI = (("NC", "va chạm"), ("DAC", "ra khỏi đường"), ("DDC", "ngược chiều"), ("TLC", "vượt đèn đỏ"),
          ("LK", "không giữ làn"), ("TTC", "quá gần xe khác"))


def hinh_so_sanh_v2(g2a, g2b, ten_a, ten_b, path):
    """GĐ2: tỉ lệ cảnh bị 0 ở từng tiêu chí (A và B), và phân bố chênh EPDMS từng cảnh."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tok = sorted(set(g2a) & set(g2b))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.6))
    x = np.arange(len(V2_LOI))
    ra = [np.mean([g2a[t].get(k, 1) == 0 for t in tok]) * 100 for k, _ in V2_LOI]
    rb = [np.mean([g2b[t].get(k, 1) == 0 for t in tok]) * 100 for k, _ in V2_LOI]
    a1.bar(x - 0.2, ra, 0.4, color=MAU["a"], label=ten_a)
    a1.bar(x + 0.2, rb, 0.4, color=MAU["b"], label=ten_b)
    for xx, a, b in zip(x, ra, rb):
        a1.text(xx, max(a, b) + 1, f"{a:.0f}→{b:.0f}", ha="center", fontsize=9)
    a1.set_xticks(x); a1.set_xticklabels([f"{k}\n{y}" for k, y in V2_LOI], fontsize=9)
    a1.set_ylim(0, max(ra + rb + [1]) * 1.18)
    a1.set_ylabel("% cảnh GĐ2 bị 0 điểm ở tiêu chí này"); a1.legend(fontsize=9)
    a1.set_title(f"GĐ2 ({len(tok)} cảnh tổng hợp): lỗi theo tiêu chí, thấp hơn = tốt hơn", fontsize=10)
    d = np.array([g2b[t]["score"] - g2a[t]["score"] for t in tok])
    a2.hist(d, bins=np.linspace(-1, 1, 21), color="#868e96", ec="w")
    a2.axvline(0, color="k", lw=0.8)
    a2.set_xlabel(f"EPDMS {ten_b} − {ten_a} từng cảnh")
    a2.set_ylabel("số cảnh")
    a2.set_title(f"tốt hơn {np.sum(d > 0.05)} · như nhau {np.sum(np.abs(d) <= 0.05)} · kém hơn {np.sum(d < -0.05)} cảnh",
                 fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
    return path
