"""Gom đầu vào cho mô hình từ một split hai giai đoạn của NAVSIM v2 (vd. warmup_two_stage, navhard_two_stage).

Dùng đúng SceneLoader của navsim (cùng cách navsim chọn cảnh khi chấm), không cần ảnh:
  - giai đoạn 1: scene_loader.tokens_stage_one (cảnh thật, metadata OpenScene)
  - giai đoạn 2: scene_loader.reactive_tokens_stage_two (cảnh tổng hợp 3DGS, file pickle của navsim)
Với mỗi cảnh ghi:
  ego [20]   = vx, vy, ax, ay, lệnh lái one-hot 4, 4 vị trí quá khứ (x, y, θ) trong hệ xe lúc t  (giống prep/meta.scene_record)
  anh_t, anh_tm = đường dẫn tương đối ảnh CAM_F0 lúc t và t − 0.5 s (<log>/CAM_F0/<mã>.jpg)
  anh_t_<CAM>, anh_tm_<CAM> = như trên cho từng cam trong CAMS (F0, L0, R0), dùng cho mô hình 3 cam
  nguoi_lai [8, 3] = quỹ đạo người lái 4 s (NaN nếu cảnh không có đủ tương lai, thường là cảnh tổng hợp)

Chạy trong môi trường Python 3.9 có navsim v2.2 (notebook 06):
    python v2_dump.py --filter .../scene_filter/warmup_two_stage.yaml --logs .../navsim_logs/test \
        --sensors .../warmup_two_stage/sensor_blobs --syn-scenes .../synthetic_scene_pickles --out dau_vao_v2.npz
"""
import argparse
import os
import pickle
import time
from pathlib import Path

import numpy as np
import yaml

CAM = "CAM_F0"
CAMS = ("CAM_F0", "CAM_L0", "CAM_R0")
NUM_HIST = 4


def ego_vector(agent_input):
    """AgentInput → [20]: vận tốc, gia tốc, lệnh lái của khung t + 4 vị trí (khung t − 1.5 … t) trong hệ xe lúc t."""
    cur = agent_input.ego_statuses[-1]
    poses = np.stack([np.asarray(s.ego_pose, np.float64) for s in agent_input.ego_statuses[-NUM_HIST:]])
    cmd = np.asarray(cur.driving_command, np.float32).reshape(-1)[:4]
    return np.concatenate([np.asarray(cur.ego_velocity, np.float32).reshape(-1)[:2],
                           np.asarray(cur.ego_acceleration, np.float32).reshape(-1)[:2],
                           cmd, poses.reshape(-1)]).astype(np.float32)


def cam_path(cam_dict, cam=CAM):
    for k in (cam, cam.lower()):
        if k in cam_dict and cam_dict[k].get("data_path"):
            return str(cam_dict[k]["data_path"])
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--filter", required=True, help="scene_filter/<split>.yaml của navsim")
    ap.add_argument("--logs", required=True, help="thư mục pickle log của tập test (navsim_logs/test)")
    ap.add_argument("--sensors", required=True, help="sensor_blobs của split (ảnh cảnh tổng hợp)")
    ap.add_argument("--syn-scenes", required=True, help="synthetic_scene_pickles")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from nuplan.common.actor_state.state_representation import StateSE2
    from navsim.common.dataclasses import AgentInput, EgoStatus, Scene, SceneFilter, SensorConfig
    from navsim.common.dataloader import SceneLoader
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_geometry_utils import (
        convert_absolute_to_relative_se2_array)

    cfg = {k: v for k, v in yaml.safe_load(open(a.filter)).items() if not k.startswith("_")}
    sf = SceneFilter(**cfg)
    no_sensor = SensorConfig.build_no_sensors()
    t0 = time.time()
    loader = SceneLoader(data_path=Path(a.logs), original_sensor_path=None, scene_filter=sf,
                         synthetic_sensor_path=Path(a.sensors), synthetic_scenes_path=Path(a.syn_scenes),
                         sensor_config=no_sensor)
    s1 = sorted(loader.tokens_stage_one)
    s2 = sorted(loader.reactive_tokens_stage_two or [])
    print(f"giai đoạn 1: {len(s1)} cảnh thật | giai đoạn 2: {len(s2)} cảnh tổng hợp | nạp {time.time() - t0:.0f} s", flush=True)

    rec = {k: [] for k in ("token", "stage", "log", "ego", "anh_t", "anh_tm", "nguoi_lai")}
    rec.update({f"anh_{w}_{c}": [] for c in CAMS for w in ("t", "tm")})
    loi = 0

    def them(token, stage, log, ai, cams_t, cams_tm, human):
        rec["token"].append(token); rec["stage"].append(stage); rec["log"].append(log)
        rec["ego"].append(ego_vector(ai))
        rec["anh_t"].append(cam_path(cams_t))          # đường dẫn tương đối: <log>/CAM_F0/<mã>.jpg
        rec["anh_tm"].append(cam_path(cams_tm) if cams_tm is not None else "")
        for c in CAMS:
            rec[f"anh_t_{c}"].append(cam_path(cams_t, c))
            rec[f"anh_tm_{c}"].append(cam_path(cams_tm, c) if cams_tm is not None else "")
        rec["nguoi_lai"].append(human)

    nan8 = np.full((8, 3), np.nan, np.float32)
    for tok in s1:
        fl = loader.scene_frames_dicts[tok]
        ai = AgentInput.from_scene_dict_list(fl, Path(a.sensors), num_history_frames=sf.num_history_frames,
                                             sensor_config=no_sensor)
        try:
            sc = Scene.from_scene_dict_list(fl, Path(a.sensors), num_history_frames=sf.num_history_frames,
                                            num_future_frames=sf.num_future_frames, sensor_config=no_sensor)
            human = np.asarray(sc.get_future_trajectory(8).poses, np.float32)
        except Exception as e:  # noqa: BLE001
            loi += 1
            print("  người lái lỗi", tok, repr(e)[:120])
            human = nan8
        cur = sf.num_history_frames - 1
        them(tok, 1, fl[cur]["log_name"], ai, fl[cur]["cams"], fl[cur - 1]["cams"], human)

    for tok in s2:
        path = loader.synthetic_scenes[tok][0]
        with open(path, "rb") as f:
            raw = pickle.load(f)          # file của navsim; navsim cũng đọc bằng pickle.load (Scene.load_from_disk)
        md, fr = raw["scene_metadata"], raw["frames"]
        nh = int(md["num_history_frames"])
        # giống Scene.get_agent_input (không nạp bản đồ): vị trí 4 khung lịch sử đổi về hệ xe của khung cuối
        g = np.array([np.asarray(f["ego_status"]["ego_pose"], np.float64) for f in fr[:nh]])
        loc = convert_absolute_to_relative_se2_array(StateSE2(*g[-1]), g)
        ai = AgentInput([EgoStatus(ego_pose=loc[i], ego_velocity=np.asarray(f["ego_status"]["ego_velocity"]),
                                   ego_acceleration=np.asarray(f["ego_status"]["ego_acceleration"]),
                                   driving_command=np.asarray(f["ego_status"]["driving_command"]))
                         for i, f in enumerate(fr[:nh])], [], [])
        # cảnh tổng hợp chỉ có 4 khung lịch sử (num_future_frames = 0) → không có quỹ đạo người lái
        them(tok, 2, md["log_name"], ai, fr[nh - 1]["camera_dict"], fr[nh - 2]["camera_dict"] if nh >= 2 else None, nan8)

    out = {k: np.asarray(v) for k, v in rec.items()}
    out["ego"] = out["ego"].astype(np.float32)
    out["nguoi_lai"] = out["nguoi_lai"].astype(np.float32)
    np.savez(a.out, **out)
    # ảnh cảnh tổng hợp nằm trong --sensors; ảnh cảnh thật (sensor_blobs/test) không tải, đặc trưng có sẵn trên Drive
    s2m = out["stage"] == 2
    thieu_t = int(sum(not p or not os.path.exists(os.path.join(a.sensors, p))
                      for c in CAMS for p in out[f"anh_t_{c}"][s2m]))
    thieu_tm = int(sum(not p or not os.path.exists(os.path.join(a.sensors, p))
                       for c in CAMS for p in out[f"anh_tm_{c}"][s2m]))
    co_nguoi = np.isfinite(out["nguoi_lai"]).all((1, 2))
    print(f"ghi {a.out}: {len(out['token'])} cảnh | ảnh tổng hợp thiếu ({', '.join(CAMS)}): t {thieu_t}, t − 0.5 {thieu_tm} | "
          f"có quỹ đạo người lái: giai đoạn 1 {int(co_nguoi[out['stage'] == 1].sum())}, "
          f"giai đoạn 2 {int(co_nguoi[out['stage'] == 2].sum())} | lỗi {loi} | {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
