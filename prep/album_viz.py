"""Album cảnh navtest (notebook 13): chọn cảnh KHÔNG chọn lọc, hình tổng quan tốt / khá / tệ, lưới bản đồ nhiều cảnh.

Chỉ cần numpy + matplotlib (bản đồ: geoms từ scene_viz.MapLayers.local). Quy ước như scene_viz: hệ ego lúc t
(x trước, y trái), quỹ đạo [8, 3] lúc t + 0.5 … t + 4 s; điểm từng cảnh M [N, 5] = NC, DAC, TTC, EP, PDMS.
"""
import numpy as np

from . import scene_viz as V
from .compare_viz import NGUYEN_NHAN_V1, nguyen_nhan_v1
from .labels import EGO_CX, EGO_LEN, EGO_WIDTH, box_corners
from .meta import pose_se2

MUC = ("tốt", "khá", "tệ")
NGUONG = {"tốt": "PDMS ≥ 0.9", "khá": "0.5 ≤ PDMS < 0.9", "tệ": "PDMS < 0.5"}
MAU_MUC = {"tốt": "#2f9e44", "khá": "#f08c00", "tệ": "#e03131"}


def muc_do(score):
    """PDMS từng cảnh → 0 tốt (≥ 0.9), 1 khá (0.5 … 0.9), 2 tệ (< 0.5)."""
    s = np.asarray(score, np.float64)
    return np.select([s >= 0.9, s >= 0.5], [0, 1], 2)


def tinh_huong(gt, v0):
    """Quỹ đạo người lái [N, 8, 3] + vận tốc lúc t [N] → {tình huống: mặt nạ [N]} (giống notebook 10; có thể chồng nhau)."""
    x, y = gt[:, -1, 0], gt[:, -1, 1]
    return {"đang chạy rồi dừng": (v0 > 3) & (x < 8), "xuất phát": (v0 < .5) & (x > 4),
            "chậm (0.5–5 m/s)": (v0 >= .5) & (v0 < 5), "vừa (5–10 m/s)": (v0 >= 5) & (v0 < 10), "nhanh (> 10 m/s)": v0 >= 10,
            "đi thẳng": np.abs(y) < 1, "rẽ nhẹ (1–5 m)": (np.abs(y) >= 1) & (np.abs(y) < 5),
            "rẽ trái gắt (> 5 m)": y > 5, "rẽ phải gắt (> 5 m)": y < -5}


def ten_tinh_huong(TH, i):
    return ", ".join(k for k, m in TH.items() if m[i]) or "—"


def danh_gia(m_row):
    """Một hàng điểm [5] → ('tốt'/'khá'/'tệ', lý do ngắn)."""
    muc = MUC[int(muc_do(m_row[4]))]
    if muc == "tốt":
        return muc, "đạt mọi tiêu chí" if m_row[4] >= 0.999 else f"chỉ mất ít điểm (EP {m_row[3]:.2f})"
    ly_do = [t for t, ok in (("va chạm", m_row[0] == 0), ("ra khỏi đường", m_row[1] == 0), ("quá gần xe khác", m_row[2] == 0),
                             ("đi quá chậm", m_row[3] < 0.5)) if ok]
    return muc, ", ".join(ly_do) or f"EP {m_row[3]:.2f}"


# --------------------------------------------------------------------------- chọn cảnh
def chon_goi_anh(nhom, goi_cua, goi, so_goi):
    """nhom: {khoá: (mặt nạ [N], số cảnh cần)}; goi_cua [N]: gói ảnh của từng cảnh. Chọn tham lam so_goi gói phủ được
    nhiều suất nhất (mỗi log nằm trọn trong một gói nên chỉ cần đọc vài gói)."""
    def gia_tri(gs):
        o = np.isin(goi_cua, gs)
        return sum(min(n, int((m & o).sum())) for m, n in nhom.values())
    chon = []
    for _ in range(min(so_goi, len(goi))):
        chon.append(max((g for g in goi if g not in chon), key=lambda g: gia_tri(chon + [g])))
    return chon, gia_tri(chon)


def chon_canh(nhom, duoc_phep, rng, da=None, xoay=None):
    """Ngẫu nhiên trong từng nhóm (không xét điểm ngoài điều kiện của nhóm), không lặp cảnh giữa các nhóm.

    nhom: {khoá: (mặt nạ, n)}; duoc_phep: mặt nạ cảnh có ảnh; xoay: nhãn phụ [N] để lấy xoay vòng (vd. tình huống)
    → [(khoá, chỉ số cảnh)].
    """
    da = set() if da is None else da
    out = []
    for k, (m, n) in nhom.items():
        ung = [int(i) for i in rng.permutation(np.flatnonzero(m & duoc_phep)) if int(i) not in da]
        if xoay is not None:
            theo = {}
            for i in ung:
                theo.setdefault(int(xoay[i]), []).append(i)
            ung = []
            while any(theo.values()):
                for g in sorted(theo):
                    if theo[g]:
                        ung.append(theo[g].pop(0))
        for i in ung[:n]:
            out.append((k, i))
            da.add(i)
    return out


# --------------------------------------------------------------------------- hình tổng quan
def hinh_tong_quan(M, H, TH, path, ten="mô hình", ten_nguoi="người lái"):
    """M, H [N, 5]: điểm của mô hình và người lái. Ba phần: phân bố PDMS từng cảnh, nguyên nhân các cảnh tệ,
    tỉ lệ tốt / khá / tệ theo tình huống. → dict số liệu."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    N = len(M)
    md, mh = muc_do(M[:, 4]), muc_do(H[:, 4])
    fig = plt.figure(figsize=(17, 12.5), dpi=100)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.25], hspace=0.5, wspace=0.3)
    fig.suptitle(f"{ten} trên navtest ({N:,} cảnh): lái tốt hay tệ?".replace(",", " "), fontsize=17, weight="bold", x=0.02,
                 ha="left")

    a1 = fig.add_subplot(gs[0, 0])
    bins = np.linspace(0, 1, 21)
    for s, mau, nhan in ((H[:, 4], "#1f9d55", ten_nguoi), (M[:, 4], "#d62728", ten)):
        a1.hist(np.clip(s, 0, 1), bins, histtype="step", lw=2.2, color=mau, label=f"{nhan} (TB {100 * s.mean():.1f})")
    for x0, x1, k in ((0, .5, "tệ"), (.5, .9, "khá"), (.9, 1.0001, "tốt")):
        a1.axvspan(x0, x1, color=MAU_MUC[k], alpha=0.07)
    a1.set_yscale("log")
    a1.set_xlabel("PDMS của từng cảnh"); a1.set_ylabel("số cảnh (thang log)")
    a1.legend(fontsize=10, loc="center left")
    chu = "\n".join(f"{k} ({NGUONG[k]}): {int((md == j).sum()):,} cảnh = {100 * (md == j).mean():.1f} %"
                    f"  ·  {ten_nguoi} {100 * (mh == j).mean():.1f} %".replace(",", " ") for j, k in enumerate(MUC))
    a1.text(0.0, -0.2, chu, transform=a1.transAxes, va="top", fontsize=10.5, linespacing=1.5)
    a1.set_title("1. Phân bố điểm từng cảnh", loc="left", fontsize=12, weight="bold")

    a2 = fig.add_subplot(gs[0, 1])
    te = md == 2
    nn = nguyen_nhan_v1(M[te])
    cung = (H[te, 4] < 0.5)
    dem = [int((nn == j).sum()) for j in range(len(NGUYEN_NHAN_V1))]
    dem_cung = [int(((nn == j) & cung).sum()) for j in range(len(NGUYEN_NHAN_V1))]
    mat = [100 * (H[te, 4][nn == j] - M[te, 4][nn == j]).sum() / N for j in range(len(NGUYEN_NHAN_V1))]
    y = np.arange(len(NGUYEN_NHAN_V1))
    a2.barh(y, dem, color=MAU_MUC["tệ"], alpha=0.85, label="mô hình tệ")
    a2.barh(y, dem_cung, color="#868e96", label=f"trong đó {ten_nguoi} cũng < 0.5")
    for yy, d, mm in zip(y, dem, mat):
        a2.text(d + max(dem) * 0.01, yy, f"{d} cảnh · mất {mm:.2f} điểm PDMS", va="center", fontsize=10)
    a2.set_yticks(y); a2.set_yticklabels(NGUYEN_NHAN_V1, fontsize=10); a2.invert_yaxis()
    a2.set_xlim(0, max(dem) * 1.6 + 1); a2.set_xlabel("số cảnh tệ (PDMS < 0.5)")
    a2.legend(fontsize=9, loc="lower right")
    a2.set_title(f"2. Vì sao tệ? ({int(te.sum())} cảnh tệ)", loc="left", fontsize=12, weight="bold")
    a2.text(0.0, -0.2, f"'mất' = PDMS trung bình toàn navtest bị mất ở các cảnh đó so với {ten_nguoi}",
            transform=a2.transAxes, va="top", fontsize=10, color="#495057")

    a3 = fig.add_subplot(gs[1, :])
    ten_th = list(TH)
    for yy, k in enumerate(ten_th):
        m = TH[k]
        left = 0
        for j, mk in enumerate(MUC):
            w = 100 * (md[m] == j).mean() if m.any() else 0
            a3.barh(yy, w, left=left, color=MAU_MUC[mk], label=mk if yy == 0 else None)
            if w >= 4:
                a3.text(left + w / 2, yy, f"{w:.0f} %", ha="center", va="center", color="white", fontsize=9.5, weight="bold")
            left += w
        if m.any():
            a3.text(101.5, yy, f"n = {int(m.sum()):,} · PDMS {ten} {100 * M[m, 4].mean():.1f} / {ten_nguoi} "
                               f"{100 * H[m, 4].mean():.1f}".replace(",", " "), va="center", fontsize=10)
    a3.set_yticks(range(len(ten_th))); a3.set_yticklabels(ten_th, fontsize=10.5); a3.invert_yaxis()
    a3.set_xlim(0, 150); a3.set_xticks(range(0, 101, 20)); a3.set_xlabel("% số cảnh của tình huống")
    a3.legend(ncol=3, fontsize=10, loc="lower right")
    a3.spines[["top", "right"]].set_visible(False)
    a3.set_title("3. Theo tình huống: bao nhiêu % cảnh lái tốt / khá / tệ", loc="left", fontsize=12, weight="bold")
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return {"tot": float((md == 0).mean()), "kha": float((md == 1).mean()), "te": float((md == 2).mean()),
            "nguyen_nhan_te": dict(zip(NGUYEN_NHAN_V1, dem)), "mat_theo_nguyen_nhan": dict(zip(NGUYEN_NHAN_V1, mat))}


# --------------------------------------------------------------------------- lưới bản đồ
def _rot(a):
    a = np.asarray(a)
    return np.c_[-a[:, 1], a[:, 0]]                    # x trước → lên trên, y trái → bên trái


def ve_o(ax, fl, geoms, trajs, dong1, dong2="", mau="k", view=(-15, 55, -28, 28)):
    """Một ô của lưới: bản đồ lúc t, xe khác ở t (hộp) + đường đi 4 s của chúng (nét mảnh, chấm = vị trí lúc t + 4 s),
    xe mình ở t (hộp đen rỗng) và quỹ đạo 4 s của từng phương án (hộp ở t + 4 s).
    trajs: {nhãn: (traj [8, 3], màu, đặc?)}."""
    from matplotlib.patches import Polygon as MPoly
    origin = pose_se2(fl[V.CUR])
    tracks = V.agents_track(fl, origin)
    den = V.MapLayers.lights(geoms or {}, fl[V.CUR].get("traffic_lights")) if geoms else ()
    V.draw_bev(ax, geoms or {}, tracks, {}, 0.0, view=view, lights=den)
    if ax.get_legend() is not None:
        ax.get_legend().remove()
    for name, B in tracks.values():
        ok = ~np.isnan(B[:, 0])
        if ok.sum() < 2:
            continue
        loai = "nguoi" if name in ("pedestrian", "bicycle") else ("xe" if name == "vehicle" else "vat")
        r = _rot(B[ok, :2])
        ax.plot(r[:, 0], r[:, 1], "-", color=V.MAU[loai], lw=0.8, alpha=0.7, zorder=5)
        ax.plot(r[-1, 0], r[-1, 1], "o", color=V.MAU[loai], ms=2.5, alpha=0.9, zorder=5)
    c = box_corners(np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([EGO_LEN]), np.array([EGO_WIDTH]), EGO_CX)[0]
    ax.add_patch(MPoly(_rot(c), closed=True, fc="none", ec="k", lw=1.0, zorder=7))
    for _, (tr, mau_tr, dac) in trajs.items():
        p = _rot(np.r_[np.zeros((1, 3)), tr][:, :2])
        ax.plot(p[:, 0], p[:, 1], "-", color=mau_tr, lw=1.8, zorder=8)
        c = box_corners(np.array([tr[-1, 0]]), np.array([tr[-1, 1]]), np.array([tr[-1, 2]]), np.array([EGO_LEN]),
                        np.array([EGO_WIDTH]), EGO_CX)[0]
        ax.add_patch(MPoly(_rot(c), closed=True, fc=mau_tr if dac else "none", ec=mau_tr, lw=1.2, alpha=0.85,
                           ls="-" if dac else "--", zorder=9))
    ax.set_title(dong1 + ("\n" + dong2 if dong2 else ""), fontsize=8, color=mau, loc="left")
    for s in ax.spines.values():
        s.set_edgecolor(mau); s.set_linewidth(2.0)


def ve_luoi(o, path, cot=6, tieu_de="", chu_thich=""):
    """o: danh sách dict {fl, geoms, trajs, dong1, dong2, mau} → một trang png nhiều ô."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hang = int(np.ceil(len(o) / cot))
    fig, axs = plt.subplots(hang, cot, figsize=(cot * 3.1, hang * 4.15 + 1.1), dpi=80, squeeze=False)
    for ax, d in zip(axs.flat, o):
        ve_o(ax, d["fl"], d.get("geoms"), d["trajs"], d["dong1"], d.get("dong2", ""), d.get("mau", "k"))
    for ax in axs.flat[len(o):]:
        ax.axis("off")
    fig.suptitle(tieu_de, fontsize=15, weight="bold", x=0.01, ha="left", y=0.995)
    if chu_thich:
        fig.text(0.01, 0.005, chu_thich, fontsize=10, color="#495057")
    fig.tight_layout(rect=(0, 0.02, 1, 0.975))
    fig.savefig(path, dpi=80)
    plt.close(fig)
