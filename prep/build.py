"""Ghép cảnh: metadata OpenScene + đặc trưng DINOv3 theo khung → thư mục dữ liệu train (định dạng ở README).

Các hàm ở đây không gọi rclone; notebook 01 lo phần tải/đẩy Drive rồi gọi vào đây.
"""
import json
import multiprocessing as mp
import os

import numpy as np

from .labels import bev_target, kmeans_vocab, pdm_labels, pdms, vocab3
from .meta import is_val, load_pickle, scene_record, split_scenes

ALL_CAMS = ("CAM_F0", "CAM_L0", "CAM_R0", "CAM_L1", "CAM_R1", "CAM_L2", "CAM_R2", "CAM_B0")
_G = {}                                   # biến dùng chung cho tiến trình con (fork)


# --------------------------------------------------------------------------- 1. cảnh từ metadata
def _scenes_of_log(path):
    try:
        frames = load_pickle(path)
        return [scene_record(fl, ALL_CAMS) for _, fl in split_scenes(frames, _G["tokens"])], None
    except Exception as e:  # noqa: BLE001
        return [], f"{os.path.basename(path)}: {e}"


def collect_scenes(pkl_paths, tokens, workers=4):
    _G["tokens"] = set(tokens) if tokens is not None else None
    recs, errs = [], []
    with mp.get_context("fork").Pool(workers) as pool:
        for i, (r, e) in enumerate(pool.imap_unordered(_scenes_of_log, pkl_paths, chunksize=4)):
            recs += r
            if e:
                errs.append(e)
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(pkl_paths)} log, {len(recs)} cảnh", flush=True)
    recs.sort(key=lambda r: (r["log"], r["token"]))
    return recs, errs


# --------------------------------------------------------------------------- 2. đặc trưng có sẵn
def read_avail(txt_by_archive):
    """{archive_id: đường dẫn CAM_xx.txt} → {khoá: (archive_id, hàng)}. Khoá trùng: giữ bản đầu tiên."""
    avail = {}
    for aid, p in sorted(txt_by_archive.items()):
        with open(p) as f:
            for row, k in enumerate(l.strip() for l in f):
                if k and k not in avail:
                    avail[k] = (aid, row)
    return avail


def diagnose(records, avail_f0):
    """Đếm cảnh theo khung nào có đặc trưng, để biết vì sao bị loại."""
    k = [r["keys"]["CAM_F0"] for r in records]
    return {"cảnh navtrain có metadata": len(records),
            "có khung t": sum(a[0] in avail_f0 for a in k),
            "có khung t − 0.5 s": sum(a[1] in avail_f0 for a in k),
            "có cả t và t − 0.5 s": sum(a[0] in avail_f0 and a[1] in avail_f0 for a in k),
            "có khung t + 2 s": sum(a[2] in avail_f0 for a in k)}


def select_scenes(records, avail_f0, max_scenes=None, seed=0, need_tm=True):
    """Giữ cảnh có đặc trưng F0 lúc t (và t − 0.5 s nếu need_tm). Lấy ngẫu nhiên tối đa max_scenes."""
    keep = [r for r in records if r["keys"]["CAM_F0"][0] in avail_f0
            and (not need_tm or r["keys"]["CAM_F0"][1] in avail_f0)]
    if max_scenes and len(keep) > max_scenes:
        rng = np.random.default_rng(seed)
        keep = [keep[i] for i in sorted(rng.choice(len(keep), max_scenes, replace=False))]
    return keep


def frame_table(records, avail_f0):
    """Mỗi khung (t, t − 0.5, t + 2 nếu có đặc trưng) một hàng, bỏ trùng theo khoá F0.
    Thiếu khung t − 0.5 s thì dùng tạm hàng của khung t (cảnh đứng yên 0.5 s).
    Ra: row_t, row_tm, row_fut [N] (row_fut −1 = thiếu), frame_keys {cam: [M khoá]}, số cảnh phải dùng tạm."""
    rows, keys = {}, {c: [] for c in ALL_CAMS}
    R = np.full((len(records), 3), -1, np.int64)
    n_thay = 0
    for i, r in enumerate(records):
        for j in range(3):
            k0 = r["keys"]["CAM_F0"][j]
            if j > 0 and k0 not in avail_f0:
                if j == 1:
                    R[i, 1] = R[i, 0]
                    n_thay += 1
                continue
            if k0 not in rows:
                rows[k0] = len(rows)
                for c in ALL_CAMS:
                    keys[c].append(r["keys"][c][j])
            R[i, j] = rows[k0]
    return R[:, 0], R[:, 1], R[:, 2], keys, n_thay


def plan_fill(frame_keys_cam, avail_cam):
    """→ {archive_id: (hàng nguồn [n], hàng đích [n])} để chép từ CAM_xx.npy của từng gói."""
    plan = {}
    for dst, k in enumerate(frame_keys_cam):
        a = avail_cam.get(k)
        if a is None:
            continue
        s, d = plan.setdefault(a[0], ([], []))
        s.append(a[1])
        d.append(dst)
    return {a: (np.array(s), np.array(d)) for a, (s, d) in plan.items()}


def fill_from_archive(out_mm, ok, npy_path, src, dst):
    arr = np.load(npy_path, mmap_mode="r")
    order = np.argsort(src)                          # đọc theo thứ tự hàng → nhanh hơn trên đĩa
    out_mm[dst[order]] = arr[src[order]]
    ok[dst] = 1


# --------------------------------------------------------------------------- 3. nhãn + BEV
def _label_one(i):
    r = _G["records"][i]
    maps = _G.get("maps")
    R = maps.raster(r["map"], r["origin"]) if maps is not None else None
    trajs = np.concatenate([_G["vocab3"], r["gt"][None].astype(np.float64)], 0)   # [257, 8, 3]
    lab = pdm_labels(trajs, r["gt"].astype(np.float64), r["agents"], r["ego"][:2], R)
    mask = np.array([1, R is not None, 1, 1, 1], np.uint8)
    bev = bev_target(r["agents"][0], R)
    bmask = np.array([1, 1, R is not None], np.uint8)
    return i, lab, mask, bev, bmask


def compute_labels(records, vocab4, maps=None, workers=4):
    _G["records"], _G["vocab3"], _G["maps"] = records, vocab3(vocab4).astype(np.float64), maps
    N = len(records)
    lab = np.zeros((N, 257, 5), np.float16)
    mask = np.zeros((N, 5), np.uint8)
    bev = np.zeros((N, 3, 64, 64), np.uint8)
    bmask = np.zeros((N, 3), np.uint8)
    with mp.get_context("fork").Pool(workers) as pool:
        for n, (i, a, m, b, bm) in enumerate(pool.imap_unordered(_label_one, range(N), chunksize=64)):
            lab[i], mask[i], bev[i], bmask[i] = a, m, b, bm
            if (n + 1) % 5000 == 0:
                print(f"  nhãn {n + 1}/{N}", flush=True)
    return lab, mask, bev, bmask


def label_report(lab, mask):
    """In nhanh: điểm trung bình mỗi loại, PDMS của quỹ đạo thật và của quỹ đạo vocab tốt nhất (oracle)."""
    names = ["NC", "DAC", "TTC", "EP", "C"]
    lab = lab.astype(np.float32)
    gt, voc = lab[:, 256], lab[:, :256]
    print("trung bình trên 256 vocab :", {n: round(float(voc[..., j].mean()), 3) for j, n in enumerate(names)})
    print("trung bình quỹ đạo thật   :", {n: round(float(gt[:, j].mean()), 3) for j, n in enumerate(names)})
    print(f"PDMS quỹ đạo thật (xấp xỉ): {pdms(gt).mean():.3f}   | vocab tốt nhất (oracle): {pdms(voc).max(1).mean():.3f}"
          f"   | cảnh có DAC: {mask[:, 1].mean():.1%}")


# --------------------------------------------------------------------------- 4. ghi
def save_index(out, records, row_t, row_tm, row_fut, frame_keys, extra_meta):
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "index.npz"),
             token=np.array([r["token"] for r in records]), log=np.array([r["log"] for r in records]),
             ego=np.stack([r["ego"] for r in records]).astype(np.float32),
             gt=np.stack([r["gt"] for r in records]).astype(np.float32),
             row_t=row_t, row_tm=row_tm, row_fut=row_fut,
             split=np.array([1 if is_val(r["log"]) else 0 for r in records], np.uint8))
    for c, ks in frame_keys.items():
        with open(os.path.join(out, f"frame_keys_{c}.txt"), "w") as f:
            f.write("\n".join(ks) + "\n")
    meta = {"n_scenes": len(records), "n_frames": len(frame_keys["CAM_F0"]),
            "has_fut": float((row_fut >= 0).mean()), "val_ratio": float(np.mean([is_val(r["log"]) for r in records])),
            "ego_20": "vx, vy, ax, ay, lệnh lái one-hot 4, 4 tư thế (x, y, θ) lúc t−1.5 … t trong hệ xe lúc t",
            "gt": "[8, 3] (x, y, θ) lúc t+0.5 … t+4 s, hệ xe lúc t (tâm trục sau, x trước, y trái)",
            "frames": "frames_CAM_xx.npy [M, 64, 384] fp16; hàng theo frame_keys_CAM_xx.txt; frames_ok_CAM_xx.npy = đã có đặc trưng",
            "labels": "labels.npy [N, 257, 5] = NC, DAC, TTC, EP, C của 256 vocab + quỹ đạo thật (hàng 256)",
            "bev": "bev.npy [N, 3, 64, 64] uint8 0/1: xe-vật cản / người / mặt đường; ô 1 m; hàng 0 = phía trước; cột 0 = bên trái"}
    meta.update(extra_meta)
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    return meta


def make_vocab(records, k=256):
    gt = np.stack([r["gt"] for r in records if not is_val(r["log"])])
    return kmeans_vocab(gt, k)


# --------------------------------------------------------------------------- ghép ảnh cho mô hình (dự đoán)
def pool_side(x, n_out):
    """Giống wmad.data.pool_side nhưng nhận cả lô: [..., 64, D] (lưới 8 × 8) → [..., 32, D] (trung bình cặp hàng)."""
    x = np.asarray(x)
    if n_out == 64:
        return x
    assert n_out == 32, n_out
    sh = x.shape[:-2]
    return x.astype(np.float32).reshape(*sh, 4, 2, 8, x.shape[-1]).mean(-3).reshape(*sh, 32, x.shape[-1])


def ghep_anh(frames, cams, tok_per_cam, rows_t, rows_tm, ok=None):
    """Đầu vào ảnh của mô hình cho một lô cảnh, đúng thứ tự lúc train (wmad.data.SceneData):
    [t: cam₁ … camₖ][t − 0.5 s: cam₁ … camₖ]; cam khác F0 gộp 64 → 32 token.

    frames: {cam: [M, 64, D]} (mảng hoặc memmap, hàng giống nhau giữa các cam); ok: {cam: [M]} khung có đặc trưng.
    rows_t, rows_tm [b]: số hàng (< 0 = thiếu → token 0, như lúc train).
    → [b, n_img, D] float16.
    """
    rows_t, rows_tm = np.asarray(rows_t), np.asarray(rows_tm)
    D = np.asarray(frames[cams[0]][:1]).shape[-1]
    parts = []
    for rows in (rows_t, rows_tm):
        for c in cams:
            n = tok_per_cam[c]
            co = rows >= 0
            if ok is not None and c in ok:
                co &= np.asarray(ok[c])[np.maximum(rows, 0)].astype(bool)
            x = np.zeros((len(rows), n, D), np.float16)
            if co.any():
                x[co] = pool_side(np.asarray(frames[c][rows[co]]), n).astype(np.float16)
            parts.append(x)
    return np.concatenate(parts, 1)
