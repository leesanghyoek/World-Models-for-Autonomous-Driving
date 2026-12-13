"""Hình và video so sánh NAVSIM v1 (cảnh thật, lái bình thường) với giai đoạn 2 của NAVSIM v2 (xe bị đặt lệch).

Dùng ở notebook 07. Chỉ cần numpy, matplotlib, PIL (+ geopandas/shapely qua scene_viz.MapLayers để vẽ bản đồ).
Không cần navsim: cảnh tổng hợp đọc từ `openscene_meta_datas/*.pkl` (định dạng OpenScene, đọc bằng meta.load_pickle).

Quy ước giống scene_viz: toạ độ ego tại khung t (x trước, y trái), quỹ đạo [8, 3] lúc t + 0.5 … t + 4 s.
"""
import csv
import pickle

import numpy as np

from . import scene_viz as V
from .labels import EGO_CX, EGO_LEN, EGO_WIDTH, box_corners
from .meta import _ALLOWED, to_local, wrap

# tên cột CSV của navsim → viết tắt
V1_COT = {"no_at_fault_collisions": "NC", "drivable_area_compliance": "DAC", "driving_direction_compliance": "DDC",
          "time_to_collision_within_bound": "TTC", "ego_progress": "EP", "comfort": "C"}
V2_COT = {"no_at_fault_collisions": "NC", "drivable_area_compliance": "DAC", "driving_direction_compliance": "DDC",
          "traffic_light_compliance": "TLC", "ego_progress": "EP", "time_to_collision_within_bound": "TTC",
          "lane_keeping": "LK", "history_comfort": "HC", "two_frame_extended_comfort": "EC"}


# --------------------------------------------------------------------------- đọc cảnh tổng hợp (không cần navsim)
class _VatTro:
    """Thay cho mọi class lạ trong pickle (nuplan, navsim): không chạy code nào, chỉ giữ tham số / trạng thái."""

    def __init__(self, *a, **k):
        self._args = a

    def __setstate__(self, st):
        self._state = st


def _duong_dan(*parts):
    return "/".join(str(x) for x in parts)


class _TongHopUnpickler(pickle.Unpickler):
    """Như meta._SafeUnpickler (chỉ dựng mảng numpy, kiểu cơ bản) + pathlib.Path → chuỗi; class lạ → _VatTro."""

    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        if module == "pathlib" and name.endswith("Path"):
            return _duong_dan
        return type(name, (_VatTro,), {"_module": module})


def doc_canh_tong_hop(path):
    """synthetic_scene_pickles/<token>.pkl → dict gọn:
    token, log, map, goc (token cảnh thật GĐ1), song_sinh (token khung thật cùng lúc, t + 4 s của cảnh gốc),
    pose (x, y, θ toàn cục lúc t), v (m/s), hop [(loại, x, y, θ, dài, rộng)] hệ ego lúc t, cam (calib + đường dẫn ảnh
    CAM_F0 lúc t), cams ({CAM_xx: như cam} cho mọi cam có trong file), den [(id, đỏ?)], lich_su [4, 3] toàn cục.
    """
    with open(path, "rb") as f:
        d = _TongHopUnpickler(f).load()
    sm, fr = d["scene_metadata"], d["frames"]
    cur = fr[-1]
    es = cur["ego_status"]
    a = cur.get("annotations") or {}
    hop = []
    if isinstance(a, dict) and len(a.get("boxes", [])):
        b = np.asarray(a["boxes"], np.float64).reshape(-1, 7)
        hop = [(n, b[i, 0], b[i, 1], b[i, 6], b[i, 3], b[i, 4]) for i, n in enumerate(a["names"])]
    cd = cur["camera_dict"]
    cams = {c: dict(cd.get(c.lower()) or cd.get(c)) for c in ("CAM_F0", "CAM_L0", "CAM_R0", "CAM_L1", "CAM_R1", "CAM_L2",
                                                               "CAM_R2", "CAM_B0") if cd.get(c.lower()) or cd.get(c)}
    cam = cams["CAM_F0"]
    den = [(int(x[0]), bool(x[1])) for x in (cur.get("traffic_lights") or []) if isinstance(x, (tuple, list)) and len(x) == 2]
    return {"token": sm["initial_token"], "log": sm["log_name"], "map": sm.get("map_name", ""),
            "goc": sm["corresponding_original_initial_token"],
            "song_sinh": sm["corresponding_original_scene"], "pose": np.asarray(es["ego_pose"], np.float64),
            "v": float(np.linalg.norm(np.asarray(es["ego_velocity"], np.float64)[:2])), "hop": hop, "cam": cam, "cams": cams,
            "den": den, "lich_su": np.array([np.asarray(f["ego_status"]["ego_pose"], np.float64) for f in fr])}


# --------------------------------------------------------------------------- đọc điểm
def doc_v1(path):
    """CSV điểm navsim v1 → {token: {"score": .., "NC": .., ...}} (bỏ dòng average)."""
    out = {}
    for r in csv.DictReader(open(path)):
        if r["token"] == "average":
            continue
        d = {"score": float(r["score"])}
        d.update({v: float(r[k]) for k, v in V1_COT.items() if r.get(k, "") != ""})
        out[r["token"]] = d
    return out


def doc_v2(path):
    """CSV điểm navsim v2 → ({token: điểm GĐ1}, {token: điểm GĐ2}, {dòng tổng hợp}).

    Mỗi cảnh chỉ có cột *_stage_one (cảnh thật) hoặc *_stage_two (cảnh tổng hợp); 'score' là EPDMS của riêng cảnh đó.
    """
    g1, g2, tong = {}, {}, {}
    for r in csv.DictReader(open(path)):
        tok = r["token"]
        if tok.startswith("extended_pdm_score"):
            tong[tok.replace("extended_pdm_score_", "")] = float(r["score"])
            continue
        for duoi, dich in (("stage_one", g1), ("stage_two", g2)):
            if r.get(f"no_at_fault_collisions_{duoi}", "") != "":
                d = {"score": float(r["score"])}
                d.update({v: float(r[f"{k}_{duoi}"]) for k, v in V2_COT.items() if r.get(f"{k}_{duoi}", "") != ""})
                dich[tok] = d
    return g1, g2, tong


def trung_binh(d, k="score"):
    return float(np.mean([v[k] for v in d.values()])) if d else float("nan")


def ti_le_0(d):
    return float(np.mean([v["score"] == 0 for v in d.values()])) if d else float("nan")


# --------------------------------------------------------------------------- độ lệch của điểm xuất phát
def _diem_gan_nhat(lines, p):
    """lines: [mảng [n, 2]]; p [2] → (khoảng cách, hướng tiếp tuyến tại điểm gần nhất) tới từng đường."""
    res = []
    for a in lines:
        a = np.asarray(a, np.float64)[:, :2]
        if len(a) < 2:
            continue
        s, e = a[:-1], a[1:]
        d = e - s
        L2 = np.maximum((d ** 2).sum(1), 1e-9)
        u = np.clip(((p - s) * d).sum(1) / L2, 0, 1)
        q = s + u[:, None] * d
        dist = np.linalg.norm(q - p, axis=1)
        i = int(np.argmin(dist))
        res.append((float(dist[i]), float(np.arctan2(d[i, 1], d[i, 0]))))
    return res


def lech_lan(geoms, max_goc=np.deg2rad(60)):
    """Độ lệch của xe (gốc toạ độ, hướng 0) so với tim làn gần nhất CÙNG CHIỀU (±60°).

    geoms: kết quả MapLayers.local(..) quanh xe (lớp 'vach' = tim làn, baseline_paths của nuPlan).
    → (khoảng cách ngang m, góc lệch độ) hoặc (nan, nan) nếu không có tim làn cùng chiều trong 70 m.
    """
    best = (np.nan, np.nan)
    for dist, huong in _diem_gan_nhat(geoms.get("vach", []), np.zeros(2)):
        goc = float(wrap(0.0 - huong))
        if abs(goc) <= max_goc and (np.isnan(best[0]) or dist < best[0]):
            best = (dist, float(np.rad2deg(goc)))
    return best


def lech_so_voi(origin_goc, pose_dich):
    """Vị trí xuất phát pose_dich (toàn cục) trong hệ của origin_goc → (dọc m, ngang m, góc độ)."""
    x, y, th = to_local(origin_goc, np.asarray(pose_dich)[None])[0]
    return float(x), float(y), float(np.rad2deg(th))


# --------------------------------------------------------------------------- hình tổng quan
MAU_NHOM = {"v1": "#4a6fa5", "gd1": "#2f9e44", "gd2": "#e8590c"}


def hinh_tong_quan(v1, g1, g2, v1_cv, g1_cv, g2_cv, path, ten_mo_hinh="mô hình λ = 1"):
    """3 ô: điểm trung bình, tỉ lệ cảnh 0 điểm, từng tiêu chí — cho navtest v1, warmup GĐ1, warmup GĐ2.

    v1/g1/g2: dict điểm từng cảnh của mô hình; *_cv: của mốc vận tốc không đổi.
    Điểm GĐ2 ở đây là trung bình ĐỀU các cảnh (không trọng số như EPDMS chính thức) để so được giữa các nhóm.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nhom = [("navtest v1\n(cảnh thật, %d)" % len(v1), v1, v1_cv, MAU_NHOM["v1"]),
            ("v2 GĐ1\n(cảnh thật, %d)" % len(g1), g1, g1_cv, MAU_NHOM["gd1"]),
            ("v2 GĐ2\n(bị đặt lệch, %d)" % len(g2), g2, g2_cv, MAU_NHOM["gd2"])]
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw={"width_ratios": [1, 1, 2.2]})
    x = np.arange(3)
    for j, (lab, d, dcv, mau) in enumerate(nhom):
        a = 100 * trung_binh(d)
        b = 100 * trung_binh(dcv)
        ax[0].bar(j - 0.2, a, 0.4, color=mau)
        ax[0].bar(j + 0.2, b, 0.4, color="#ced4da", hatch="//", ec="#868e96")
        ax[0].text(j - 0.2, a + 1, f"{a:.1f}", ha="center", fontsize=9)
        ax[0].text(j + 0.2, b + 1, f"{b:.1f}", ha="center", fontsize=8, color="#495057")
        z = 100 * ti_le_0(d)
        ax[1].bar(j, z, 0.6, color=mau)
        ax[1].text(j, z + 0.8, f"{z:.0f}%", ha="center", fontsize=9)
    ax[0].set_xticks(x, [n[0] for n in nhom], fontsize=8.5)
    ax[0].set_ylim(0, 105)
    ax[0].set_title(f"Điểm trung bình (PDMS v1 / EPDMS từng cảnh v2)\nmàu: {ten_mo_hinh}, xám: vận tốc không đổi", fontsize=9.5)
    ax[1].set_xticks(x, [n[0] for n in nhom], fontsize=8.5)
    ax[1].set_ylim(0, max(45, ax[1].get_ylim()[1]))
    ax[1].set_title("Tỉ lệ cảnh bị 0 điểm\n(va chạm, ra khỏi đường, ngược chiều, vượt đèn đỏ)", fontsize=9.5)
    cot = ["NC", "DAC", "DDC", "TTC", "EP", "LK"]
    w = 0.26
    for j, (lab, d, _, mau) in enumerate(nhom):
        vals = [100 * trung_binh(d, c) if d and c in next(iter(d.values())) else np.nan for c in cot]
        xs = np.arange(len(cot)) + (j - 1) * w
        ax[2].bar(xs, vals, w, color=mau, label=lab.replace("\n", " "))
        for xx, vv in zip(xs, vals):
            if not np.isnan(vv):
                ax[2].text(xx, vv + 1, f"{vv:.0f}", ha="center", fontsize=7)
    ax[2].set_xticks(np.arange(len(cot)), ["NC\nkhông va chạm", "DAC\ntrong mặt đường", "DDC\nđúng chiều",
                                            "TTC\nđủ khoảng cách", "EP\ntiến độ", "LK\ngiữ làn (chỉ v2)"], fontsize=8)
    ax[2].set_ylim(0, 125)
    ax[2].legend(fontsize=8, loc="upper center", ncol=3, frameon=False)
    ax[2].set_title(f"Từng tiêu chí của {ten_mo_hinh} (%, trung bình đều các cảnh)", fontsize=9.5)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Cảnh thật (lái bình thường) → tốt;  xe bị đặt lệch khỏi đường đi chuẩn (GĐ2) → tụt mạnh",
                 fontsize=12, weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def hinh_theo_do_lech(bang, path, cot_lech="lech_lan", nhan_lech="khoảng cách tới tim làn cùng chiều (m)",
                      bins=(0, 0.5, 1.0, 1.5, 2.5, 10)):
    """Điểm GĐ2 theo độ lệch của điểm xuất phát.

    bang: list dict, mỗi cảnh GĐ2 có cot_lech và các khoá 'mo_hinh' / 'cv' (dict điểm của cảnh đó).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lech = np.array([b[cot_lech] for b in bang], np.float64)
    ok = ~np.isnan(lech)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
    bins = np.asarray(bins, np.float64)
    idx = np.digitize(lech, bins[1:-1])
    ten_bin = [f"{bins[i]:g}–{bins[i + 1]:g}" for i in range(len(bins) - 1)]
    for k, (ma, nhan, mau, dx) in enumerate((("mo_hinh", "mô hình λ = 1", MAU_NHOM["gd2"], -0.2),
                                             ("cv", "vận tốc không đổi", "#adb5bd", 0.2))):
        s = np.array([b[ma]["score"] for b in bang])
        lk = np.array([b[ma].get("LK", np.nan) for b in bang])
        tb, n, lkb = [], [], []
        for i in range(len(bins) - 1):
            m = ok & (idx == i)
            n.append(int(m.sum()))
            tb.append(100 * s[m].mean() if m.any() else np.nan)
            lkb.append(100 * np.nanmean(lk[m]) if m.any() else np.nan)
        xs = np.arange(len(tb)) + dx
        ax[0].bar(xs, tb, 0.4, color=mau, label=nhan)
        ax[1].bar(xs, lkb, 0.4, color=mau, label=nhan)
        if k == 0:
            for xx, vv, nn in zip(xs, tb, n):
                if not np.isnan(vv):
                    ax[0].text(xx, vv + 1.5, f"{vv:.0f}\n(n={nn})", ha="center", fontsize=7.5)
    for a, t in ((ax[0], "EPDMS từng cảnh GĐ2 (trung bình, %)"), (ax[1], "LK giữ làn (%)")):
        a.set_xticks(np.arange(len(ten_bin)), ten_bin)
        a.set_xlabel(nhan_lech)
        a.set_ylim(0, 110)
        a.set_title(t, fontsize=10)
        a.legend(fontsize=8)
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Xe xuất phát càng lệch → điểm càng thấp?  (warmup, cảnh tổng hợp GĐ2)", fontsize=12, weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- vẽ cảnh tổng hợp
def _rot(a):
    return np.c_[-np.asarray(a)[:, 1], np.asarray(a)[:, 0]]


def _hop_tinh(hop):
    """Hộp vật thể đứng yên (cảnh tổng hợp không có tương lai ghi sẵn) → dạng tracks của scene_viz.agents_at."""
    return {i: (n, np.tile([x, y, th, l, w], (9, 1))) for i, (n, x, y, th, l, w) in enumerate(hop)}


def ve_duong_phu(ax, xy, mau, nhan, hop_tai=None, ls="--", z=6):
    """Vẽ thêm một đường (hệ ego, không bắt đầu ở gốc) lên BEV; hop_tai = (x, y, θ) → khung xe rỗng."""
    from matplotlib.patches import Polygon as MPoly
    r = _rot(np.asarray(xy)[:, :2])
    ax.plot(r[:, 0], r[:, 1], ls, color=mau, lw=2.2, zorder=z, label=nhan)
    if hop_tai is not None:
        x, y, th = hop_tai
        c = box_corners(np.array([x]), np.array([y]), np.array([th]), np.array([EGO_LEN]), np.array([EGO_WIDTH]), EGO_CX)[0]
        ax.add_patch(MPoly(_rot(c), closed=True, fc="none", ec=mau, lw=2.0, ls=ls, zorder=z + 1))


def render_tong_hop(canh, trajs, scores, img=None, geoms=None, duong_nguoi=None, fps=10, hold=1.0, title=""):
    """Khung hình video cho một cảnh tổng hợp GĐ2.

    canh: kết quả doc_canh_tong_hop; trajs: {nhãn: (traj [8, 3] hệ ego lúc t, màu, "dac"/"vien"/None)};
    img: ảnh CAM_F0 dựng nhân tạo lúc t; duong_nguoi: [n, 3] đường người lái THẬT (cảnh gốc) trong hệ ego này.
    Xe khác đứng yên trong hình (khi chấm, navsim cho chúng phản ứng theo IDM).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    geoms = geoms or {}
    tracks = _hop_tinh(canh["hop"])
    den = V.MapLayers.lights(geoms, canh["den"])
    co_anh = img is not None
    fig = plt.figure(figsize=(14.4, 6.8) if co_anh else (7.2, 7.6), dpi=100)
    if co_anh:
        ax_c = fig.add_axes([0.01, 0.03, 0.60, 0.72])
        ax_b = fig.add_axes([0.63, 0.02, 0.36, 0.74])
    else:
        ax_b = fig.add_axes([0.02, 0.02, 0.96, 0.66])
    fig.text(0.01, 0.985, title, fontsize=11.5, ha="left", va="top", weight="bold", wrap=True)
    if scores:
        fig.text(0.01, 0.87, "\n".join(f"{k}: {v}" for k, v in scores.items()), fontsize=9, ha="left", va="top", wrap=True)
    if co_anh:
        loc = {nhan: (np.r_[np.zeros((1, 2)), tr[:, :2]], mau) for nhan, (tr, mau, _) in trajs.items()}
        if duong_nguoi is not None and len(duong_nguoi) > 1:
            loc["người lái thật (cảnh gốc)"] = (np.asarray(duong_nguoi)[:, :2], V.MAU["nguoi_lai"])
        V.draw_camera(ax_c, img, canh["cam"], loc, title="camera trước: ảnh DỰNG NHÂN TẠO lúc t · dải màu = quỹ đạo")
    ts = np.r_[np.zeros(int(hold * fps)), np.arange(0, 4.0 + 1e-9, 1 / fps), np.full(int(hold * fps), 4.0)]
    out = []
    for t in ts:
        V.draw_bev(ax_b, geoms, tracks, trajs, t, title=f"nhìn từ trên xuống · t + {t:.1f} s (xe khác đứng yên trong hình)",
                   lights=den)
        if duong_nguoi is not None and len(duong_nguoi) > 1:
            ve_duong_phu(ax_b, duong_nguoi, V.MAU["nguoi_lai"], "người lái thật (cảnh gốc)")
            ax_b.legend(loc="lower left", fontsize=7, framealpha=0.85)
        out.append(V.fig_to_rgb(fig))
    plt.close(fig)
    return out


def hinh_canh_goc(origin, geoms, hop_that, duong_nguoi, duong_mo_hinh, diem_xp, path, title="", view=(-25, 35, -22, 22)):
    """Một cảnh gốc nhìn từ trên xuống tại t + 4 s: chỗ người lái thật tới (gốc toạ độ), quỹ đạo GĐ1 của mô hình,
    và các điểm xuất phát GĐ2 (hộp nhỏ) tô màu theo điểm EPDMS của mô hình ở cảnh đó.

    origin: pose toàn cục của người lái lúc t + 4 s; hop_that: hộp vật thể thật lúc đó (hệ ego của origin);
    duong_nguoi / duong_mo_hinh: [n, 3] toàn cục; diem_xp: [(pose toàn cục, điểm 0–1)].
    """
    import warnings

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MPoly
    cmap = plt.get_cmap("RdYlGn")
    fig = plt.figure(figsize=(7.6, 8.4), dpi=110)
    ax = fig.add_axes([0.03, 0.10, 0.94, 0.78])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        V.draw_bev(ax, geoms, _hop_tinh(hop_that), {}, 0.0, view=view)
    for pose, s in sorted(diem_xp, key=lambda z: -z[1]):
        x, y, th = to_local(origin, np.asarray(pose)[None])[0]
        c = box_corners(np.array([x]), np.array([y]), np.array([th]), np.array([EGO_LEN]), np.array([EGO_WIDTH]), EGO_CX)[0]
        ax.add_patch(MPoly(_rot(c), closed=True, fc=cmap(s), ec="k", lw=0.5, alpha=0.6, zorder=6))
    ve_duong_phu(ax, to_local(origin, duong_nguoi), V.MAU["nguoi_lai"], "người lái thật (t → t + 4 s)", hop_tai=(0, 0, 0), z=9)
    ml = to_local(origin, duong_mo_hinh)
    ve_duong_phu(ax, ml, V.MAU["mo_hinh"], "mô hình λ = 1, GĐ1 (t → t + 4 s)", hop_tai=ml[-1], ls="-", z=9)
    ax.legend(loc="lower left", fontsize=7.5, framealpha=0.9)
    cax = fig.add_axes([0.25, 0.05, 0.5, 0.018])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    fig.colorbar(sm, cax=cax, orientation="horizontal").set_label("EPDMS của mô hình ở điểm xuất phát GĐ2 đó", fontsize=8)
    fig.text(0.02, 0.985, title, fontsize=10.5, va="top", weight="bold")
    fig.text(0.02, 0.935, "hộp màu = các điểm xuất phát GĐ2 (navsim đặt xe lệch quanh chỗ xe tới sau 4 s)", fontsize=8.5,
             va="top")
    fig.savefig(path)
    rgb = V.fig_to_rgb(fig)
    plt.close(fig)
    return rgb


# --------------------------------------------------------------------------- tiện ích video
LOI = (("NC", "va chạm"), ("DAC", "ra khỏi mặt đường"), ("DDC", "đi ngược chiều"), ("TLC", "vượt đèn đỏ"),
       ("LK", "không giữ làn"), ("TTC", "quá gần xe khác"))


def mo_ta_diem(d):
    """Điểm một cảnh v2 → 'EPDMS 0.41 · lỗi: NC 0 (va chạm), LK 0 (không giữ làn)'."""
    loi = [f"{k} {d[k]:g} ({y})" for k, y in LOI if k in d and d[k] < 1]
    return f"EPDMS {d['score']:.2f} · " + ("lỗi: " + ", ".join(loi) if loi else "không lỗi") + f" · tiến độ EP {d.get('EP', 0):.2f}"


def dat_vao_khung(img, hw, nen=255):
    """Thu/phóng ảnh RGB giữ tỉ lệ rồi đặt giữa khung [h, w] nền trắng (để ghép vào video)."""
    from PIL import Image
    h, w = hw
    im = Image.fromarray(np.asarray(img)[..., :3])
    k = min(w / im.width, h / im.height)
    im = im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))), Image.BICUBIC)
    out = np.full((h, w, 3), nen, np.uint8)
    y0, x0 = (h - im.height) // 2, (w - im.width) // 2
    out[y0:y0 + im.height, x0:x0 + im.width] = np.asarray(im)
    return out


def the_chu(chu, hw, co=20):
    """Thẻ tiêu đề (ảnh RGB [h, w]) có thể nhiều dòng."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h, w = hw
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    fig.text(0.5, 0.5, chu, ha="center", va="center", fontsize=co, wrap=True, linespacing=1.6)
    a = V.fig_to_rgb(fig)
    plt.close(fig)
    return a
