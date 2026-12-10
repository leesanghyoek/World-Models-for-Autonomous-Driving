"""Kiểm tra phần chuẩn bị dữ liệu bằng metadata GIẢ có cùng cấu trúc OpenScene. Chỉ cần numpy + PIL.

Chạy:  python3 tests/test_prep.py
"""
import os
import pickle
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prep import build, labels, meta  # noqa: E402

CAMS = build.ALL_CAMS


def quat(yaw):
    return np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])


def fake_log(name, n=40, v=8.0, yaw=np.radians(30), x0=1000.0, y0=2000.0, stop_at=40.0):
    """Xe chạy thẳng 8 m/s theo hướng 30°; một xe đứng yên trên đường, cách điểm đầu stop_at m."""
    fr = []
    c, s = np.cos(yaw), np.sin(yaw)
    obj_g = np.array([x0 + stop_at * c, y0 + stop_at * s])
    for i in range(n):
        p = np.array([x0 + v * 0.5 * i * c, y0 + v * 0.5 * i * s, 0.0])
        rel = obj_g - p[:2]
        lx, ly = c * rel[0] + s * rel[1], -s * rel[0] + c * rel[1]
        fr.append({
            "token": f"{name}_{i:03d}", "log_name": name, "map_location": "us-nv-las-vegas-strip",
            "roadblock_ids": ["rb1"], "timestamp": i * 500000,
            "ego2global_translation": p, "ego2global_rotation": quat(yaw),
            "ego_dynamic_state": np.array([v, 0.0, 0.0, 0.0]), "driving_command": np.array([0, 1, 0, 0]),
            "cams": {cam: {"data_path": f"{cam}/{name[-3:]}{cam[-2:]}{i:04d}.jpg"} for cam in CAMS},
            "anns": {"gt_boxes": np.array([[lx, ly, 0.8, 4.8, 1.9, 1.6, 0.0], [lx - 300, ly, 0, 4, 2, 1.5, 0]]),
                     "gt_names": ["vehicle", "vehicle"], "track_tokens": ["carA", "far"],
                     "gt_velocity_3d": np.zeros((2, 3)), "instance_tokens": ["a", "b"]},
        })
    return fr


def check(cond, msg):
    print(("OK   " if cond else "LỖI ") + msg)
    if not cond:
        raise SystemExit(1)


def main():
    tmp = tempfile.mkdtemp()
    # 1. pickle an toàn
    paths = []
    for name in ("2021.01.01.00.00.00_veh-01_000", "2021.01.01.00.00.00_veh-01_001"):
        p = os.path.join(tmp, name + ".pkl")
        with open(p, "wb") as f:
            pickle.dump(fake_log(name), f)
        paths.append(p)
    fr = meta.load_pickle(paths[0])
    check(len(fr) == 40 and isinstance(fr[0]["ego2global_translation"], np.ndarray), "đọc pickle (chỉ numpy) an toàn")
    bad = pickle.dumps({"x": tempfile.TemporaryDirectory})
    try:
        meta.load_pickle(bad)
        check(False, "chặn pickle chứa class lạ")
    except pickle.UnpicklingError:
        check(True, "chặn pickle chứa class lạ")

    # 2. tách cảnh, trạng thái xe, quỹ đạo thật
    toks = {f"{os.path.basename(paths[0])[:-4]}_{i:03d}" for i in (3, 10, 20)}
    sc = list(meta.split_scenes(fr, toks))
    check([t for t, _ in sc] == sorted(toks), f"tách cảnh theo token: {len(sc)} cảnh")
    r = meta.scene_record(sc[0][1], CAMS)
    check(np.allclose(r["gt"][:, 0], 4.0 * np.arange(1, 9), atol=1e-6) and np.allclose(r["gt"][:, 1:], 0, atol=1e-6),
          f"quỹ đạo thật trong hệ xe: x = {r['gt'][:, 0].round(2).tolist()}")
    check(np.allclose(r["ego"][8:].reshape(4, 3)[:, 0], [-12, -8, -4, 0]), "4 tư thế quá khứ (x = −12, −8, −4, 0)")
    check(r["ego"][:4].tolist() == [8, 0, 0, 0] and r["ego"][4:8].tolist() == [0, 1, 0, 0], "vx vy ax ay + lệnh lái")
    b0 = r["agents"][0][0]
    check(len(b0) == 1 and abs(b0[0, 0] - (40 - 4.0 * 3)) < 1e-6, f"xe đứng yên lúc t ở x = {b0[0, 0]:.2f} m (bỏ vật quá xa)")
    check(r["keys"]["CAM_F0"][0].endswith("F00003") and r["keys"]["CAM_F0"][2].endswith("F00007"), "khoá khung t và t + 2 s")

    # 3. ghép cảnh từ nhiều log (đa tiến trình)
    recs, errs = build.collect_scenes(paths, None, workers=2)
    check(not errs and len(recs) == 2 * (40 - 13), f"collect_scenes: {len(recs)} cảnh, lỗi {len(errs)}")

    # 4. đặc trưng có sẵn → bảng khung
    keys_all = sorted({k for rr in recs for k in rr["keys"]["CAM_F0"][:2]})
    txt = os.path.join(tmp, "a0_CAM_F0.txt")
    with open(txt, "w") as f:
        f.write("\n".join(keys_all[::-1]) + "\n")
    avail = build.read_avail({0: txt})
    sel = build.select_scenes(recs, avail)
    rt, rtm, rfut, fkeys, n_thay = build.frame_table(sel, avail)
    check(n_thay == 0, "không cảnh nào phải dùng tạm khung t")
    # chỉ có khung t (gói history chưa mã hoá): need_tm=False giữ được cảnh, t − 0.5 s dùng tạm khung t
    only_t = {rr["keys"]["CAM_F0"][0]: (0, i) for i, rr in enumerate(recs[::3])}
    d = build.diagnose(recs, only_t)
    check(d["có cả t và t − 0.5 s"] == 0 and not build.select_scenes(recs, only_t), f"chẩn đoán: {d}")
    s2 = build.select_scenes(recs, only_t, need_tm=False)
    a2, b2, _, _, n2 = build.frame_table(s2, only_t)
    check(len(s2) == len(only_t) and n2 == len(s2) and (a2 == b2).all(), f"need_tm=False: {len(s2)} cảnh, t − 0.5 s = t")
    check(len(sel) == len(recs) and (rfut >= 0).mean() > 0.7, f"bảng khung: {len(fkeys['CAM_F0'])} khung, có t+2 s: {(rfut >= 0).mean():.0%}")
    check(all(fkeys["CAM_F0"][rt[i]] == sel[i]["keys"]["CAM_F0"][0] for i in range(len(sel))), "hàng khung khớp khoá")
    plan = build.plan_fill(fkeys["CAM_F0"], avail)
    src_arr = np.arange(len(keys_all))[::-1].astype(np.float16)[:, None, None] * np.ones((1, 64, 8), np.float16)
    npy = os.path.join(tmp, "a0_CAM_F0.npy")
    np.save(npy, src_arr)
    out = np.zeros((len(fkeys["CAM_F0"]), 64, 8), np.float16)
    ok = np.zeros(len(out), np.uint8)
    build.fill_from_archive(out, ok, npy, *plan[0])
    i0 = keys_all.index(sel[5]["keys"]["CAM_F0"][0])
    check(out[rt[5], 0, 0] == i0, "chép đặc trưng từ gói về đúng hàng")

    # 5. vocab
    voc = labels.kmeans_vocab(np.stack([rr["gt"] for rr in recs]), k=8, iters=10)
    check(voc.shape == (8, 8, 4) and np.allclose(np.linalg.norm(voc[..., 2:], axis=-1), 1, atol=1e-5), "k-means vocab [8, 8, 4]")

    # 6. nhãn PDM xấp xỉ
    road = [(np.array([[-40, -5.25], [120, -5.25], [120, 5.25], [-40, 5.25]]), [])]
    R = labels.rasterize(road)
    check(R[labels.RN // 2, 128] and not R[labels.RN // 2, 0], "lưới mặt đường (giữa có, mép trái không)")
    rr = sc[0][1]
    r = meta.scene_record(rr, CAMS)                     # xe đứng yên ở x = 28 lúc t
    t = np.arange(1, 9) * 0.5
    straight = np.stack([8 * t, 0 * t, 0 * t], -1)
    s = np.clip(t / 2.5, 0, 1)
    sm = 3 * s * s - 2 * s ** 3
    left = np.stack([8 * t, 3.5 * sm, np.r_[np.diff(3.5 * sm), 0] * 0.3], -1)
    brake = np.stack([np.minimum(8 * t - 1.6 * t * t, 10.0), 0 * t, 0 * t], -1)
    offroad = np.stack([8 * t, 2.0 * t * t, 0.3 * t], -1)
    trajs = np.stack([straight, left, brake, offroad, r["gt"]])
    L = labels.pdm_labels(trajs, r["gt"], r["agents"], r["ego"][:2], R)
    print("     nhãn [NC DAC TTC EP C]:\n", np.round(L, 2))
    check(L[0, 0] == 0 and L[1, 0] == 1 and L[2, 0] == 1, "NC: đi thẳng đâm xe đứng yên, đổi làn và phanh thì không")
    check(L[3, 1] == 0 and L[1, 1] == 1, "DAC: lao ra khỏi đường = 0")
    check(np.allclose(labels.fix_ep_v1(L[None])[0], L), "fix_ep_v1 không đổi nhãn đã theo cách tính mới")
    check(L[2, 3] < 0.6 and L[1, 3] > 0.9, "EP: phanh tiến ít hơn đổi làn")
    P = labels.pdms(L)
    check(P[1] > P[2] > P[0] == 0, f"PDMS xấp xỉ: đổi làn {P[1]:.2f} > phanh {P[2]:.2f} > đi thẳng {P[0]:.2f}")
    bev = labels.bev_target(r["agents"][0], R)
    check(bev[0, 32 - 28 - 2:32 - 28 + 3, 31:33].any() and bev[2, 32, 32] == 1 and bev[2, 32, 0] == 0,
          "BEV: xe ở 28 m phía trước nằm hàng 4, mặt đường ở giữa")

    # 7. ghi thư mục dữ liệu
    lab, msk, bv, bm = build.compute_labels(sel[:20], np.tile(voc, (32, 1, 1)), None, workers=2)
    check(lab.shape == (20, 257, 5) and msk[:, 1].sum() == 0, "compute_labels (không bản đồ → DAC bị che)")
    m = build.save_index(os.path.join(tmp, "out"), sel, rt, rtm, rfut, fkeys, {"thu": True})
    ix = np.load(os.path.join(tmp, "out", "index.npz"))
    check(ix["ego"].shape == (len(sel), 20) and m["n_scenes"] == len(sel), "index.npz + meta.json")
    print("Tất cả kiểm tra đều qua.")


if __name__ == "__main__":
    main()
