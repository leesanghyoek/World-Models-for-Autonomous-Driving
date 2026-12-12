"""Chấm EPDMS hai giai đoạn (NAVSIM v2.2) cho các quỹ đạo dự đoán, bằng đúng script chính thức của navsim.

Mỗi phương án (vd. lam1, van_toc_khong_doi):
  1. đóng gói thành file submission giống run_create_submission_pickle.py:
     {"first_stage_predictions": [{token: Trajectory}], "second_stage_predictions": [{token: Trajectory}]}
  2. gọi navsim/planning/script/run_pdm_score_from_submission.py (xe khác phản ứng theo IDM, gộp 2 giai đoạn,
     trọng số theo khoảng cách điểm xuất phát giai đoạn 2 tới điểm cuối quỹ đạo giai đoạn 1, êm giữa 2 lần quyết định)
  3. đọc CSV kết quả: 3 dòng cuối extended_pdm_score_stage_one / _stage_two / _combined.

Đầu vào --pred: .npz có "token" [N], "stage" [N] (1 = cảnh thật, 2 = cảnh tổng hợp) và mỗi phương án một mảng [N, 8, 3]
(x, y, θ lúc t + 0.5 … t + 4 s, hệ trục sau xe lúc t). Dòng có NaN được bỏ (vd. người lái ở cảnh tổng hợp không có tương lai).
Đầu ra (--out): <phương án>.csv (bản CSV của navsim) + tong_hop.json.

Chạy trong môi trường Python 3.9 có navsim v2.2 (notebook 06):
    python v2_score.py --navsim /tmp/navsim --split warmup_two_stage --cache /tmp/v2_exp/metric_cache \
        --pred du_doan_v2.npz --out /tmp/ket_qua_v2
"""
import argparse
import csv
import glob
import json
import os
import pickle
import subprocess
import sys
import time

import numpy as np

# tên cột của navsim → tên ngắn trong bài báo NAVSIM v2
SHORT = {"no_at_fault_collisions": "NC", "drivable_area_compliance": "DAC", "driving_direction_compliance": "DDC",
         "traffic_light_compliance": "TLC", "ego_progress": "EP", "time_to_collision_within_bound": "TTC",
         "lane_keeping": "LK", "history_comfort": "HC", "two_frame_extended_comfort": "EC"}


def lam_submission(pred, m, path):
    from navsim.common.dataclasses import Trajectory
    tok, stage, P = pred["token"], pred["stage"], pred[m]
    s1, s2, bo = {}, {}, 0
    for t, s, p in zip(tok, stage, P):
        if not np.isfinite(p).all():
            bo += 1
            continue
        (s1 if int(s) == 1 else s2)[str(t)] = Trajectory(np.asarray(p, np.float32))
    with open(path, "wb") as f:
        pickle.dump({"first_stage_predictions": [s1], "second_stage_predictions": [s2]}, f)
    return len(s1), len(s2), bo


def doc_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    fl = lambda v: float(v) if v not in ("", None, "nan", "NaN") else float("nan")  # noqa: E731
    tom = {r["token"]: r for r in rows if r["token"].startswith("extended_pdm_score_")}
    chi_tiet = [r for r in rows if not r["token"].startswith("extended_pdm_score_")]
    out = {"EPDMS": fl(tom["extended_pdm_score_combined"]["score"]),
           "stage_one": fl(tom["extended_pdm_score_stage_one"]["score"]),
           "stage_two": fl(tom["extended_pdm_score_stage_two"]["score"]),
           "so_canh": len(chi_tiet), "so_loi": sum(r["valid"] not in ("True", "true", "1") for r in chi_tiet)}
    for col, ten in SHORT.items():
        for g, k in (("stage_one", "extended_pdm_score_stage_one"), ("stage_two", "extended_pdm_score_stage_two")):
            v = tom[k].get(f"{col}_{g}")
            if v is not None:
                out[f"{ten}_{g}"] = fl(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--navsim", required=True, help="thư mục mã nguồn navsim (bản v2.2)")
    ap.add_argument("--split", default="warmup_two_stage")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", nargs="*", default=None, help="mặc định: mọi mảng [N, 8, 3] trong file")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    z = np.load(a.pred, allow_pickle=False)
    pred = {k: z[k] for k in z.files}
    methods = a.methods or [k for k, v in pred.items() if v.ndim == 3 and v.shape[1:] == (8, 3)]
    script = os.path.join(a.navsim, "navsim/planning/script/run_pdm_score_from_submission.py")
    tong = {}
    for m in methods:
        t = time.time()
        sub = os.path.join(a.out, f"submission_{m}.pkl")
        n1, n2, bo = lam_submission(pred, m, sub)
        thu_muc = os.path.join(a.out, f"navsim_{m}")
        cmd = [sys.executable, script, f"train_test_split={a.split}", f"metric_cache_path={a.cache}",
               f"submission_file_path={sub}", f"experiment_name=v2_{m}", f"output_dir={thu_muc}"]
        print(f"== {m}: giai đoạn 1 {n1} cảnh, giai đoạn 2 {n2} cảnh" + (f", bỏ {bo} dòng NaN" if bo else ""), flush=True)
        p = subprocess.run(cmd, text=True, capture_output=True)
        if p.returncode != 0:
            print(p.stdout[-3000:], p.stderr[-3000:])
            raise RuntimeError(f"navsim chấm {m} lỗi (mã {p.returncode})")
        for ln in (p.stdout + p.stderr).splitlines():
            if any(s in ln for s in ("Failed", "failed", "Missing", "WARNING", "Final extended pdm score")):
                print("   ", ln.strip()[:200])
        csvs = sorted(glob.glob(os.path.join(thu_muc, "*.csv")), key=os.path.getmtime)
        assert csvs, f"không thấy CSV kết quả trong {thu_muc}"
        os.replace(csvs[-1], os.path.join(a.out, f"{m}.csv"))
        tong[m] = doc_csv(os.path.join(a.out, f"{m}.csv"))
        tong[m]["giay"] = round(time.time() - t, 1)
        print(f"   EPDMS {tong[m]['EPDMS']:.4f} | giai đoạn 1 {tong[m]['stage_one']:.4f} | "
              f"giai đoạn 2 {tong[m]['stage_two']:.4f} | {tong[m]['giay']:.0f} s", flush=True)
    json.dump(tong, open(os.path.join(a.out, "tong_hop.json"), "w"), indent=1)
    print(json.dumps(tong, indent=1))


if __name__ == "__main__":
    main()
