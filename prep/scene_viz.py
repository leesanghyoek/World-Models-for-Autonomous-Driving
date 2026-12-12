"""Vẽ cảnh NAVSIM: bản đồ nhìn từ trên xuống (BEV) + ảnh camera trước, và dựng video quỹ đạo 4 s.

Chỉ cần numpy, matplotlib, PIL (+ geopandas/shapely cho bản đồ, cv2 hoặc ffmpeg để ghi mp4). Không cần navsim.
Dùng ở notebook 05.

Quy ước: toạ độ ego tại khung t (x trước, y trái, gốc ở trục sau trên mặt đất), quỹ đạo [8, 3] lúc t + 0.5 … t + 4 s.
Ảnh camera: điểm trong hệ ego → hệ camera bằng sensor2lidar (lidar2ego của OpenScene là đơn vị) → chiếu bằng
cam_intrinsic + hệ số méo ảnh (distortion), vì ảnh nuPlan là ảnh gốc chưa khử méo.
"""
import os

import numpy as np

from .drivable import ALIAS, find_gpkg
from .labels import EGO_CX, EGO_LEN, EGO_WIDTH, box_corners
from .meta import CUR, pose_se2, to_global, to_local

MAU = {"nguoi_lai": "#1f9d55", "mo_hinh": "#d62728", "lam0": "#ff9f1c", "xe": "#4a6fa5", "nguoi": "#e377c2",
       "vat": "#8c8c8c", "duong": "#e9ecef", "via_he": "#f8f9fa", "vach": "#adb5bd", "vach_qua_duong": "#ced4da"}


# --------------------------------------------------------------------------- bản đồ
class MapLayers:
    """Các lớp bản đồ nuPlan cần để vẽ: mặt đường, vạch qua đường, tim làn. Toạ độ UTM như DrivableMaps."""
    POLY = {"duong": ("lane_groups_polygons", "lane_group_connectors", "carpark_areas", "intersections"),
            "vach_qua_duong": ("crosswalks",), "via_he": ("walkways",)}
    LINE = {"vach": ("baseline_paths",)}

    def __init__(self, map_root, locations):
        import geopandas as gpd
        from shapely.strtree import STRtree
        self.layers = {}
        for loc in sorted({l for l in locations if l}):
            p = find_gpkg(map_root, loc)
            if p is None:
                print(f"[bản đồ] không thấy map.gpkg cho '{loc}'")
                continue
            try:
                meta = gpd.read_file(p, layer="meta")
                crs = meta[meta["key"] == "projectedCoordSystem"]["value"].iloc[0]
            except Exception:  # noqa: BLE001
                crs = None
            d = {}
            for ten, names in {**self.POLY, **self.LINE}.items():
                gs = []
                for name in names:
                    try:
                        g = gpd.read_file(p, layer=name)
                    except Exception:  # noqa: BLE001
                        continue
                    if crs is not None:
                        g = g.to_crs(crs)
                    gs += [x for x in g.geometry if x is not None and not x.is_empty]
                if gs:
                    d[ten] = (gs, STRtree(gs))
            # đèn giao thông: navsim ghi (id lane connector, đèn đỏ?) → cần hình của lane connector theo id
            try:
                g = gpd.read_file(p, layer="baseline_paths")
                if crs is not None:
                    g = g.to_crs(crs)
                if "lane_connector_fid" in g:
                    m = g[g["lane_connector_fid"].notna()]
                    d["_den"] = {str(int(k)): geom for k, geom in zip(m["lane_connector_fid"], m.geometry) if geom is not None}
            except Exception as e:  # noqa: BLE001
                print(f"[bản đồ] {loc}: không đọc được đèn giao thông ({e})")
            self.layers[loc] = d
            print(f"[bản đồ] {loc}: " + ", ".join(f"{k} {len(v[0]) if isinstance(v, tuple) else len(v)}" for k, v in d.items()))

    def local(self, location, origin, r=70.0):
        """→ {lớp: [mảng điểm [n, 2] trong hệ ego của origin]}; đa giác trả cả lỗ (tách riêng ở khoá '<lớp>_lo')."""
        from shapely.geometry import box
        out = {}
        d = self.layers.get(ALIAS.get(location, location)) or self.layers.get(location) or {}
        q = box(origin[0] - r, origin[1] - r, origin[0] + r, origin[1] + r)
        f = lambda a: to_local(origin, np.c_[np.asarray(a)[:, :2], np.zeros(len(a))])[:, :2]  # noqa: E731
        for ten, v in d.items():
            if ten == "_den":
                continue
            gs, tree = v
            arrs, holes = [], []
            for i in tree.query(q):
                g = gs[int(i)]
                for part in getattr(g, "geoms", [g]):
                    if part.geom_type == "Polygon":
                        arrs.append(f(part.exterior.coords))
                        holes += [f(h.coords) for h in part.interiors]
                    elif part.geom_type == "LineString":
                        arrs.append(f(part.coords))
            out[ten], out[ten + "_lo"] = arrs, holes
        out["_ham"] = f
        out["_den"] = d.get("_den", {})
        return out

    @staticmethod
    def lights(geoms, traffic_lights):
        """traffic_lights của khung t: [(id lane connector, đỏ?)] → [(điểm [n, 2] hệ ego, đỏ?)]."""
        res, den, f = [], geoms.get("_den", {}), geoms.get("_ham")
        for lid, do in traffic_lights or []:
            g = den.get(str(lid))
            if g is None or f is None:
                continue
            for part in getattr(g, "geoms", [g]):
                res.append((f(part.coords), bool(do)))
        return res


# --------------------------------------------------------------------------- camera
def project_to_image(pts_ego, cam, img_shape=None):
    """pts_ego [N, 3] (hệ ego của khung chụp ảnh) → điểm ảnh [N, 2], mask nằm trước camera và trong ảnh."""
    R = np.asarray(cam["sensor2lidar_rotation"], np.float64)
    t = np.asarray(cam["sensor2lidar_translation"], np.float64)
    K = np.asarray(cam["cam_intrinsic"], np.float64)
    pc = (np.asarray(pts_ego, np.float64) - t) @ R               # = Rᵀ (p − t), hệ camera (z hướng ra trước)
    ok = pc[:, 2] > 0.5
    try:
        import cv2
        D = np.asarray(cam.get("distortion", np.zeros(5)), np.float64)
        uv = cv2.projectPoints(pc[:, None], np.zeros(3), np.zeros(3), K, D)[0][:, 0]
        uv_lin = pc[:, :2] / np.maximum(pc[:, 2:3], 1e-3) * K[[0, 1], [0, 1]] + K[[0, 1], [2, 2]]
        ok &= np.linalg.norm(uv - uv_lin, axis=1) < 400           # mô hình méo ảnh vỡ ở rìa rất xa tâm
    except ImportError:
        uv = pc[:, :2] / np.maximum(pc[:, 2:3], 1e-3) * K[[0, 1], [0, 1]] + K[[0, 1], [2, 2]]
    if img_shape is not None:
        h, w = img_shape[:2]
        ok &= (uv[:, 0] > -w) & (uv[:, 0] < 2 * w) & (uv[:, 1] > -h) & (uv[:, 1] < 2 * h)
    return uv, ok


def ribbon(traj_xy, half_w=EGO_WIDTH / 2):
    """Dải rộng bằng xe dọc theo quỹ đạo (vẽ lên ảnh cho dễ nhìn): [n, 2] → hai mép [n, 2] mỗi bên."""
    p = np.asarray(traj_xy, np.float64)
    d = np.gradient(p, axis=0) if len(p) > 1 else np.array([[1.0, 0.0]])
    n = np.c_[-d[:, 1], d[:, 0]] / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
    return p + half_w * n, p - half_w * n


# --------------------------------------------------------------------------- dữ liệu một cảnh
def scene_frames(frames, token):
    """Danh sách khung của một log → 14 khung của cảnh có token (khung t ở chỉ số CUR)."""
    for i, f in enumerate(frames):
        if f["token"] == token:
            return frames[i - CUR:i - CUR + 14] if i >= CUR and i - CUR + 14 <= len(frames) else None
    return None


def interp_traj(traj, t):
    """Quỹ đạo [8, 3] (0.5 … 4 s), thêm điểm gốc lúc 0 s → nội suy (x, y, θ) tại thời điểm t (s)."""
    tt = np.r_[0.0, np.arange(1, 9) * 0.5]
    p = np.r_[np.zeros((1, 3)), np.asarray(traj, np.float64)]
    th = np.unwrap(p[:, 2])
    return np.array([np.interp(t, tt, p[:, 0]), np.interp(t, tt, p[:, 1]), np.interp(t, tt, th)])


def agents_track(fl, origin, k_max=8):
    """Vật thể ở khung t … t + 4 s (2 Hz) theo track → {track: (loại, [9, 5] (x, y, θ, dài, rộng) hoặc NaN)}."""
    out = {}
    for k in range(k_max + 1):
        f = fl[CUR + k]
        a = f.get("anns") or {}
        if len(a.get("gt_boxes", [])) == 0:
            continue
        b = np.asarray(a["gt_boxes"], np.float64).reshape(-1, 7)
        loc = to_local(origin, to_global(pose_se2(f), b[:, [0, 1, 6]]))
        for j, trk in enumerate(a["track_tokens"]):
            if abs(loc[j, 0]) > 90 or abs(loc[j, 1]) > 90:
                continue
            if trk not in out:
                out[trk] = (a["gt_names"][j], np.full((k_max + 1, 5), np.nan))
            out[trk][1][k] = [loc[j, 0], loc[j, 1], loc[j, 2], b[j, 3], b[j, 4]]
    return out


def agents_at(tracks, t):
    """Nội suy vị trí các vật thể tại thời điểm t (s) giữa hai khung 2 Hz. → [(loại, x, y, θ, dài, rộng)]."""
    k0 = int(np.clip(np.floor(t / 0.5), 0, 7))
    a = np.clip(t / 0.5 - k0, 0, 1)
    res = []
    for name, B in tracks.values():
        p0, p1 = B[k0], B[k0 + 1]
        if np.isnan(p0[0]) and np.isnan(p1[0]):
            continue
        if np.isnan(p0[0]):
            p = p1 if a > 0.5 else None
        elif np.isnan(p1[0]):
            p = p0 if a < 0.5 else None
        else:
            dth = (p1[2] - p0[2] + np.pi) % (2 * np.pi) - np.pi
            p = np.r_[p0[:2] + a * (p1[:2] - p0[:2]), p0[2] + a * dth, p0[3:]]
        if p is not None:
            res.append((name, *p))
    return res


# --------------------------------------------------------------------------- vẽ
def draw_bev(ax, geoms, tracks, trajs, t, view=(-20, 60, -32, 32), title=None, lights=()):
    """trajs: {nhãn: (traj [8, 3], màu, vẽ hộp xe?)}. t: thời điểm (s) để đặt hộp xe và các vật thể."""
    from matplotlib.patches import Polygon as MPoly
    ax.clear()
    ax.set_facecolor("#ffffff")
    rot = lambda a: np.c_[-a[:, 1], a[:, 0]]  # noqa: E731   x trước → hướng lên, y trái → trái
    for ten, mau, z in (("via_he", MAU["via_he"], 0), ("duong", MAU["duong"], 1), ("vach_qua_duong", MAU["vach_qua_duong"], 2)):
        for a in geoms.get(ten, []):
            ax.add_patch(MPoly(rot(a), closed=True, fc=mau, ec="none", zorder=z))
        for a in geoms.get(ten + "_lo", []):
            ax.add_patch(MPoly(rot(a), closed=True, fc="#ffffff", ec="none", zorder=z))
    for a in geoms.get("vach", []):
        r = rot(a)
        ax.plot(r[:, 0], r[:, 1], color=MAU["vach"], lw=0.6, ls=(0, (4, 4)), zorder=3)
    # đèn giao thông: ô vuông nhỏ ở đầu làn vào ngã tư (vạch dừng), KHÔNG vẽ cả làn để khỏi nhầm với quỹ đạo
    da_ghi = set()
    for a, do in lights:
        r = rot(a[:1])
        nhan = "đèn đỏ" if do else "đèn xanh"
        ax.plot(r[:, 0], r[:, 1], "s", ms=6, mfc="#e03131" if do else "#2f9e44", mec="k", mew=0.6, zorder=4,
                label=None if nhan in da_ghi else nhan)
        da_ghi.add(nhan)
    for name, x, y, th, l, w in agents_at(tracks, t):
        c = box_corners(np.array([x]), np.array([y]), np.array([th]), np.array([l]), np.array([w]))[0]
        loai = "nguoi" if name in ("pedestrian", "bicycle") else ("xe" if name == "vehicle" else "vat")
        ax.add_patch(MPoly(rot(c), closed=True, fc=MAU[loai], ec="k", lw=0.4, alpha=0.85, zorder=5))
    for nhan, (tr, mau, hop) in trajs.items():
        p = np.r_[np.zeros((1, 3)), tr]
        r = rot(p[:, :2])
        ax.plot(r[:, 0], r[:, 1], "-", color=mau, lw=2.2, zorder=6, label=nhan)
        ax.plot(r[1:, 0], r[1:, 1], "o", color=mau, ms=3, zorder=6)
        if hop:
            x, y, th = interp_traj(tr, t)
            c = box_corners(np.array([x]), np.array([y]), np.array([th]), np.array([EGO_LEN]), np.array([EGO_WIDTH]), EGO_CX)[0]
            ax.add_patch(MPoly(rot(c), closed=True, fc=mau if hop == "dac" else "none", ec=mau, lw=1.6,
                               alpha=0.9, zorder=7, ls="-" if hop == "dac" else "--"))
    x0, x1, y0, y1 = view
    ax.set_xlim(-y1, -y0); ax.set_ylim(x0, x1)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.legend(loc="lower left", fontsize=7, framealpha=0.85)
    if title:
        ax.set_title(title, fontsize=9)


def draw_camera(ax, img, cam, trajs_local, title=None):
    """img: ảnh camera của một khung; trajs_local: {nhãn: (điểm xy [n, 2] trong hệ ego của khung đó, màu)}."""
    from matplotlib.patches import Polygon as MPoly
    ax.clear()
    ax.imshow(img)
    h, w = img.shape[:2]
    for nhan, (xy, mau) in trajs_local.items():
        xy = np.asarray(xy, np.float64)
        if len(xy) < 2:
            continue
        # nội suy dày để dải quỹ đạo cong mượt trên ảnh
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        if s[-1] < 0.5:
            continue
        ss = np.linspace(0, s[-1], 60)
        xy = np.c_[np.interp(ss, s, xy[:, 0]), np.interp(ss, s, xy[:, 1])]
        xy = xy[xy[:, 0] > 2.0]
        if len(xy) < 2:
            continue
        xr = xy[xy[:, 0] > 4.5]
        if len(xr) >= 2:
            L, R = ribbon(xr)
            poly = np.r_[L, R[::-1]]
            uv, ok = project_to_image(np.c_[poly, np.zeros(len(poly))], cam)
            if ok.all():
                ax.add_patch(MPoly(uv, closed=True, fc=mau, ec=mau, alpha=0.22, lw=1.2))
        uv, ok = project_to_image(np.c_[xy, np.zeros(len(xy))], cam, img.shape)
        ax.plot(uv[ok, 0], uv[ok, 1], "-", color=mau, lw=2, label=nhan)
    ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.set_xticks([]); ax.set_yticks([])
    ax.legend(loc="lower right", fontsize=7, framealpha=0.85) if trajs_local else None
    if title:
        ax.set_title(title, fontsize=9)


def fig_to_rgb(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


class Mp4Writer:
    """Ghi mp4 từng khung một (H.264 qua ffmpeg nếu có, không thì mp4v của OpenCV)."""

    def __init__(self, path, fps=10):
        self.path, self.fps, self.p, self.cv = path, fps, None, None

    def add(self, f):
        import shutil
        import subprocess
        h, w = f.shape[:2]
        h2, w2 = h - h % 2, w - w % 2
        if self.p is None and self.cv is None:
            self.size = (w2, h2)
            if shutil.which("ffmpeg"):
                self.p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                           "-s", f"{w2}x{h2}", "-r", str(self.fps), "-i", "-", "-c:v", "libx264",
                                           "-pix_fmt", "yuv420p", "-crf", "23", self.path], stdin=subprocess.PIPE)
            else:
                import cv2
                self.cv = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w2, h2))
        f = np.ascontiguousarray(f[:self.size[1], :self.size[0]])
        if self.p is not None:
            self.p.stdin.write(f.tobytes())
        else:
            import cv2
            self.cv.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))

    def close(self):
        if self.p is not None:
            self.p.stdin.close(); self.p.wait()
        if self.cv is not None:
            self.cv.release()
        return self.path


def write_video(frames_rgb, path, fps=10):
    """Ghi mp4 (H.264 bằng ffmpeg nếu có, không thì mp4v của OpenCV). frames_rgb: list ảnh [H, W, 3] cùng kích thước."""
    import shutil
    import subprocess
    import tempfile
    h, w = frames_rgb[0].shape[:2]
    h2, w2 = h - h % 2, w - w % 2
    if shutil.which("ffmpeg"):
        p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w2}x{h2}",
                              "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", path],
                             stdin=subprocess.PIPE)
        for f in frames_rgb:
            p.stdin.write(np.ascontiguousarray(f[:h2, :w2]).tobytes())
        p.stdin.close()
        if p.wait() == 0:
            return path
    import cv2
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w2, h2))
    for f in frames_rgb:
        vw.write(cv2.cvtColor(np.ascontiguousarray(f[:h2, :w2]), cv2.COLOR_RGB2BGR))
    vw.release()
    return path


def render_scene(fl, token, trajs, scores, img_by_key=None, geoms=None, fps=10, hold=1.0, title=""):
    """Dựng các khung hình cho một cảnh.

    fl: 14 khung metadata của cảnh; trajs: {nhãn: (traj [8, 3], màu, hộp: "dac"/"vien"/None)};
    scores: {nhãn: chuỗi điểm} in dưới tiêu đề; img_by_key: {"log/stem": ảnh RGB} ảnh CAM_F0 (có thể thiếu).
    Video: giữ khung đầu `hold` giây → chạy 0 … 4 s ở 10 khung/s → giữ khung cuối.
    Ảnh camera là ảnh THẬT người lái đã ghi lại ở khung 2 Hz gần nhất; quỹ đạo được chiếu vào hệ ego của khung ảnh đó.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    origin = pose_se2(fl[CUR])
    tracks = agents_track(fl, origin)
    geoms = geoms or {}
    co_anh = bool(img_by_key)
    fig = plt.figure(figsize=(14.4, 6.8) if co_anh else (7.2, 7.6), dpi=100)
    if co_anh:
        ax_c = fig.add_axes([0.01, 0.03, 0.60, 0.72])
        ax_b = fig.add_axes([0.63, 0.02, 0.36, 0.74])
    else:
        ax_b = fig.add_axes([0.02, 0.02, 0.96, 0.66])
    fig.text(0.01, 0.985, title, fontsize=11.5, ha="left", va="top", weight="bold")
    if scores:
        fig.text(0.01, 0.87, "\n".join(f"{k}: {v}" for k, v in scores.items()), fontsize=9, ha="left", va="top")
    ts = np.r_[np.zeros(int(hold * fps)), np.arange(0, 4.0 + 1e-9, 1 / fps), np.full(int(hold * fps), 4.0)]
    out, img_cache = [], {}
    den = MapLayers.lights(geoms, fl[CUR].get("traffic_lights"))
    khoa = [f"{f['log_name']}/{os.path.basename(f['cams']['CAM_F0']['data_path'])[:-4]}" for f in fl[CUR:CUR + 9]]
    for t in ts:
        draw_bev(ax_b, geoms, tracks, trajs, t, title=f"nhìn từ trên xuống · t + {t:.1f} s", lights=den)
        if co_anh:
            k = int(np.clip(np.floor(t / 0.5 + 1e-6), 0, 8))
            while k > 0 and khoa[k] not in img_by_key:      # thiếu ảnh khung này → dùng ảnh gần nhất trước đó
                k -= 1
            f = fl[CUR + k]
            stem = khoa[k]
            if stem not in img_by_key:
                ax_c.clear(); ax_c.axis("off"); ax_c.text(0.5, 0.5, "không có ảnh camera", ha="center", transform=ax_c.transAxes)
            else:
                if k not in img_cache:
                    pk = pose_se2(f)
                    loc = {}
                    for nhan, (tr, mau, _) in trajs.items():
                        g = to_global(origin, np.r_[np.zeros((1, 3)), tr])
                        tt = np.r_[0.0, np.arange(1, 9) * 0.5]
                        g = g[tt >= k * 0.5 - 1e-6]
                        loc[nhan] = (to_local(pk, g)[:, :2], mau)
                    img_cache[k] = loc
                draw_camera(ax_c, img_by_key[stem], f["cams"]["CAM_F0"], img_cache[k],
                            title=f"camera trước (ảnh thật đã ghi, t + {k * 0.5:.1f} s) · dải màu = quỹ đạo còn lại")
        out.append(fig_to_rgb(fig))
    plt.close(fig)
    return out
