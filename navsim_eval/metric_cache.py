"""Tạo metric cache cho navtest, giống hệt navsim v1.1 (navsim/planning/metric_caching/caching.py).

Khác bản gốc ở cách chia việc: dùng multiprocessing (mỗi tiến trình một log) thay cho ray, in tiến độ theo log,
và bắt lỗi từng cảnh để một cảnh hỏng không làm dừng cả lượt. Phần tính toán gọi đúng các lớp của navsim:
SceneLoader → Scene → NavSimScenario → MetricCacheProcessor.compute_metric_cache.

Chạy trong môi trường Python 3.9 đã cài navsim + nuplan-devkit (notebook 04):
    NUPLAN_MAPS_ROOT=/tmp/maps/nuplan-maps-v1.0 python metric_cache.py \
        --logs /tmp/openscene/navsim_logs/test --filter navtest.yaml --cache /tmp/navsim_exp/metric_cache
"""
import argparse
import gc
import glob
import os
import time
from multiprocessing import get_context
from pathlib import Path

import yaml

MAP_VERSION = "nuplan-maps-v1.0"
G = {}


def scene_filter_of(cfg, log_names=None, tokens=None):
    from navsim.common.dataclasses import SceneFilter
    return SceneFilter(num_history_frames=cfg["num_history_frames"], num_future_frames=cfg["num_future_frames"],
                       frame_interval=cfg["frame_interval"], has_route=cfg["has_route"], max_scenes=None,
                       log_names=log_names if log_names is not None else cfg["log_names"],
                       tokens=tokens if tokens is not None else cfg["tokens"])


def cache_log(item):
    log, tokens = item
    from navsim.common.dataclasses import Scene, SensorConfig
    from navsim.common.dataloader import SceneLoader
    from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
    from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario

    cfg = G["cfg"]
    loader = SceneLoader(data_path=Path(G["logs"]), sensor_blobs_path=None,
                         scene_filter=scene_filter_of(cfg, [log], tokens), sensor_config=SensorConfig.build_no_sensors())
    proc = MetricCacheProcessor(cache_path=G["cache"], force_feature_computation=False)
    ok, fail, errs = 0, 0, []
    for tok, scene_dict in loader.scene_frames_dicts.items():
        try:
            scene = Scene.from_scene_dict_list(scene_dict, None, num_history_frames=cfg["num_history_frames"],
                                               num_future_frames=cfg["num_future_frames"],
                                               sensor_config=SensorConfig.build_no_sensors())
            scenario = NavSimScenario(scene, map_root=os.environ["NUPLAN_MAPS_ROOT"], map_version=MAP_VERSION)
            entry = proc.compute_metric_cache(scenario)
        except Exception as e:  # noqa: BLE001
            entry = None
            errs.append(f"{tok}: {e!r}"[:300])
        ok += entry is not None
        fail += entry is None
        gc.collect()
    return log, ok, fail, errs[:2]


def write_metadata(cache):
    """Ghi lại metadata/*.csv theo mọi metric_cache.pkl đang có (MetricCacheLoader đọc file này: token = thư mục cha)."""
    files = sorted(glob.glob(os.path.join(cache, "*", "*", "*", "metric_cache.pkl")))
    md = os.path.join(cache, "metadata")
    os.makedirs(md, exist_ok=True)
    for old in glob.glob(os.path.join(md, "*.csv")):
        os.remove(old)
    with open(os.path.join(md, f"{os.path.basename(cache.rstrip('/'))}_metadata_node_0.csv"), "w") as f:
        f.write("file_name\n" + "".join(p + "\n" for p in files))
    return len(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True, help="thư mục navsim_logs/test (các file .pkl)")
    ap.add_argument("--filter", required=True, help="navtest.yaml của navsim v1.1")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--max-logs", type=int, default=0, help="chỉ làm N log đầu (chạy thử)")
    a = ap.parse_args()
    assert "NUPLAN_MAPS_ROOT" in os.environ, "thiếu biến môi trường NUPLAN_MAPS_ROOT"
    assert os.path.exists(os.path.join(os.environ["NUPLAN_MAPS_ROOT"], MAP_VERSION + ".json")), "NUPLAN_MAPS_ROOT sai"

    from navsim.common.dataclasses import SensorConfig
    from navsim.common.dataloader import SceneLoader

    cfg = yaml.safe_load(open(a.filter))
    t0 = time.time()
    loader = SceneLoader(data_path=Path(a.logs), sensor_blobs_path=None, scene_filter=scene_filter_of(cfg),
                         sensor_config=SensorConfig.build_no_sensors())
    per_log = sorted(loader.get_tokens_list_per_log().items())
    n_tok = sum(len(v) for _, v in per_log)
    del loader
    gc.collect()
    print(f"navtest: {n_tok} cảnh / {len(cfg['tokens'])} token trong yaml, {len(per_log)} log "
          f"(đọc metadata {time.time() - t0:.0f} s)", flush=True)
    if a.max_logs:
        per_log = per_log[:a.max_logs]
        print(f"chạy thử: {len(per_log)} log, {sum(len(v) for _, v in per_log)} cảnh", flush=True)

    G.update(cfg=cfg, logs=a.logs, cache=a.cache)
    os.makedirs(a.cache, exist_ok=True)
    tot_ok = tot_fail = 0
    t0 = time.time()
    with get_context("fork").Pool(a.workers, maxtasksperchild=8) as pool:
        for i, (log, ok, fail, errs) in enumerate(pool.imap_unordered(cache_log, per_log)):
            tot_ok += ok
            tot_fail += fail
            dt = time.time() - t0
            print(f"  {i + 1}/{len(per_log)} log | {tot_ok} cảnh xong, {tot_fail} lỗi | {dt / 60:.1f} phút"
                  + (f" | lỗi ví dụ: {errs[0]}" if errs else ""), flush=True)
    n = write_metadata(a.cache)
    print(f"xong: {tot_ok} cảnh, {tot_fail} lỗi, {(time.time() - t0) / 60:.1f} phút | metadata ghi {n} file", flush=True)


if __name__ == "__main__":
    main()
