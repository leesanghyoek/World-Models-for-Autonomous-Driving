"""Chấm PDM Score chính thức (navsim v1.1) cho các quỹ đạo dự đoán.

Giống navsim/planning/script/run_pdm_score_from_submission.py: với mỗi token trong metric cache, đổi quỹ đạo [8, 3]
thành navsim Trajectory (4 s, mỗi 0.5 s) rồi gọi navsim.evaluate.pdm_score.pdm_score với PDMSimulator + PDMScorer
cấu hình mặc định (40 bước × 0.1 s; trọng số EP 5, TTC 5, C 2). Khác: chạy song song, chấm nhiều phương án một lượt.

Đầu vào --pred: file .npz có mảng "token" [N] và mỗi phương án một mảng [N, 8, 3] (vd. lam1, nguoi_lai, van_toc_khong_doi).
Đầu ra (--out): <phương án>.csv đúng định dạng navsim (thêm dòng "average") + tong_hop.json.

Chạy trong môi trường Python 3.9 có navsim (notebook 04):
    python score.py --cache /tmp/navsim_exp/metric_cache --pred du_doan.npz --out /tmp/ket_qua
"""
import argparse
import json
import lzma
import os
import pickle
import time
from dataclasses import asdict
from multiprocessing import get_context

import numpy as np

COLS = ["no_at_fault_collisions", "drivable_area_compliance", "ego_progress", "time_to_collision_within_bound",
        "comfort", "driving_direction_compliance", "score"]
SHORT = {"no_at_fault_collisions": "NC", "drivable_area_compliance": "DAC", "time_to_collision_within_bound": "TTC",
         "comfort": "C", "ego_progress": "EP", "score": "PDMS"}
G = {}


def _init():
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer, PDMScorerConfig
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
    sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
    G["sim"] = PDMSimulator(sampling)
    G["scorer"] = PDMScorer(sampling, PDMScorerConfig())


def score_token(item):
    token, path = item
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    rows = {}
    try:
        with lzma.open(path, "rb") as f:
            mc = pickle.load(f)
    except Exception as e:  # noqa: BLE001
        return token, {m: {"valid": False, "loi": f"metric cache: {e!r}"[:200]} for m in G["methods"]}
    for m in G["methods"]:
        i = G["idx"].get(token)
        if i is None:
            rows[m] = {"valid": False, "loi": "không có dự đoán"}
            continue
        try:
            traj = Trajectory(np.asarray(G["pred"][m][i], np.float32))
            res = pdm_score(metric_cache=mc, model_trajectory=traj, future_sampling=G["sim"].proposal_sampling,
                            simulator=G["sim"], scorer=G["scorer"])
            rows[m] = {"valid": True, **asdict(res)}
        except Exception as e:  # noqa: BLE001
            rows[m] = {"valid": False, "loi": repr(e)[:200]}
    return token, rows


def cache_paths(cache):
    md = os.path.join(cache, "metadata")
    csv = [f for f in os.listdir(md) if f.endswith(".csv")]
    assert len(csv) == 1, f"metadata phải có đúng 1 file csv, đang có {csv}"
    with open(os.path.join(md, csv[0])) as f:
        lines = f.read().splitlines()[1:]
    return {p.split("/")[-2]: p for p in lines if p}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", nargs="*", default=None, help="mặc định: mọi mảng [N, 8, 3] trong file")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--max-tokens", type=int, default=0, help="chỉ chấm N token đầu (chạy thử)")
    a = ap.parse_args()

    d = np.load(a.pred, allow_pickle=False)
    tokens = [str(t) for t in d["token"]]
    methods = a.methods or [k for k in d.files if d[k].ndim == 3 and d[k].shape[1:] == (8, 3)]
    G.update(pred={m: d[m] for m in methods}, idx={t: i for i, t in enumerate(tokens)}, methods=methods)
    _init()
    paths = sorted(cache_paths(a.cache).items())
    if a.max_tokens:
        paths = paths[:a.max_tokens]
    print(f"{len(paths)} token trong metric cache, {len(tokens)} token có dự đoán, phương án: {methods}", flush=True)

    rows = {m: [] for m in methods}
    t0 = time.time()
    with get_context("fork").Pool(a.workers) as pool:
        for i, (tok, r) in enumerate(pool.imap_unordered(score_token, paths, chunksize=16)):
            for m in methods:
                rows[m].append({"token": tok, **r[m]})
            if (i + 1) % 1000 == 0 or i + 1 == len(paths):
                print(f"  {i + 1}/{len(paths)} token | {(time.time() - t0) / 60:.1f} phút", flush=True)

    import pandas as pd
    os.makedirs(a.out, exist_ok=True)
    summary = {}
    for m in methods:
        df = pd.DataFrame(rows[m])
        for c in COLS:
            if c not in df:
                df[c] = np.nan
        df = df[["token", "valid"] + COLS + (["loi"] if "loi" in df else [])]
        avg = df[COLS].mean(skipna=True)
        summary[m] = {SHORT.get(c, c): float(avg[c]) for c in COLS}
        summary[m].update(so_canh=int(df["valid"].sum()), so_loi=int((~df["valid"]).sum()))
        if "loi" in df and df["loi"].notna().any():
            summary[m]["loi_vi_du"] = str(df.loc[df["loi"].notna(), "loi"].iloc[0])
        df.loc[len(df)] = {"token": "average", "valid": bool(df["valid"].all()), **avg.to_dict()}
        df.to_csv(os.path.join(a.out, f"{m}.csv"), index=False)
    with open(os.path.join(a.out, "tong_hop.json"), "w") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
