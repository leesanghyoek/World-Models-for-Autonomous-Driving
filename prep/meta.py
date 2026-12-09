"""Đọc metadata OpenScene (pickle) an toàn và dựng cảnh NAVSIM giống navsim v1.1.

Một cảnh NAVSIM = 14 khung liên tiếp (2 Hz): 4 khung lịch sử (khung thứ 4 là "bây giờ" t) + 10 khung tương lai.
Token của cảnh = token của khung t (chỉ số 3). Lọc theo danh sách token của navtrain.yaml.
"""
import hashlib
import io
import os
import pickle

import numpy as np

NUM_HIST, NUM_FUT = 4, 10
NUM_FRAMES = NUM_HIST + NUM_FUT
CUR = NUM_HIST - 1                       # chỉ số khung t trong cảnh
FUT_IDX = 4                              # khung t + 2 s (4 khung × 0.5 s sau t) = chỉ số CUR + 4
TYPE_ID = {"vehicle": 0, "bicycle": 1, "pedestrian": 2, "traffic_cone": 3, "barrier": 4,
           "czone_sign": 5, "generic_object": 6}
AGENT_TYPES = (0, 1, 2)                  # va chạm với các loại này: NC = 0; vật đứng yên: NC = 0.5

# --------------------------------------------------------------------------- pickle an toàn
_ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer"),
    ("numpy", "ndarray"), ("numpy", "dtype"), ("collections", "OrderedDict"),
}


class _SafeUnpickler(pickle.Unpickler):
    """Chỉ cho phép dựng mảng numpy và kiểu cơ bản; mọi class khác bị chặn (pickle lạ không chạy được code)."""

    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"pickle chứa {module}.{name}: không cho phép")


def load_pickle(src):
    """src: đường dẫn hoặc bytes."""
    if isinstance(src, (bytes, bytearray)):
        return _SafeUnpickler(io.BytesIO(src)).load()
    with open(src, "rb") as f:
        return _SafeUnpickler(f).load()


# --------------------------------------------------------------------------- hình học SE2
def quat_yaw(q):
    """q = (w, x, y, z) → góc hướng (rad), giống pyquaternion.yaw_pitch_roll[0]."""
    w, x, y, z = [float(v) for v in q]
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def pose_se2(fr):
    t = fr["ego2global_translation"]
    return np.array([t[0], t[1], quat_yaw(fr["ego2global_rotation"])], dtype=np.float64)


def to_local(origin, poses):
    """poses [N, 3] toàn cục → hệ của origin (x trước, y trái)."""
    poses = np.asarray(poses, dtype=np.float64).reshape(-1, 3)
    c, s = np.cos(origin[2]), np.sin(origin[2])
    dx, dy = poses[:, 0] - origin[0], poses[:, 1] - origin[1]
    return np.stack([c * dx + s * dy, -s * dx + c * dy, wrap(poses[:, 2] - origin[2])], -1)


def to_global(origin, poses):
    poses = np.asarray(poses, dtype=np.float64).reshape(-1, 3)
    c, s = np.cos(origin[2]), np.sin(origin[2])
    x = origin[0] + c * poses[:, 0] - s * poses[:, 1]
    y = origin[1] + s * poses[:, 0] + c * poses[:, 1]
    return np.stack([x, y, wrap(poses[:, 2] + origin[2])], -1)


# --------------------------------------------------------------------------- cảnh
def frame_key(fr, cam):
    """Khoá khớp với file CAM_xx.txt của notebook mã hoá: log_name/mã_file."""
    return f"{fr['log_name']}/{os.path.basename(fr['cams'][cam]['data_path'])[:-4]}"


def split_scenes(frames, tokens=None):
    """Giống navsim.common.dataloader.filter_scenes với num_frames 14, frame_interval 1."""
    for i in range(len(frames)):
        fl = frames[i:i + NUM_FRAMES]
        if len(fl) < NUM_FRAMES:
            break
        tok = fl[CUR]["token"]
        if tokens is not None and tok not in tokens:
            continue
        if tokens is None and not fl[CUR].get("roadblock_ids"):
            continue
        yield tok, fl


def agents_local(fr, origin):
    """Hộp các vật thể của khung fr, đổi về hệ ego của khung t (origin).

    Ra: boxes [n, 5] = (x, y, hướng, dài, rộng); type [n] int8; track [n] (chuỗi).
    gt_boxes của OpenScene nằm trong hệ ego của chính khung đó (navsim coi như vậy).
    """
    anns = fr.get("anns")
    if not anns or len(anns.get("gt_boxes", [])) == 0:
        return np.zeros((0, 5), np.float32), np.zeros(0, np.int8), []
    b = np.asarray(anns["gt_boxes"], dtype=np.float64).reshape(-1, 7)
    glob = to_global(pose_se2(fr), b[:, [0, 1, 6]])
    loc = to_local(origin, glob)
    boxes = np.c_[loc, b[:, 3], b[:, 4]].astype(np.float32)
    typ = np.array([TYPE_ID.get(n, 6) for n in anns["gt_names"]], np.int8)
    return boxes, typ, list(anns["track_tokens"])


def scene_record(fl, cams):
    """Một cảnh → các thứ mô hình cần (trừ đặc trưng ảnh và nhãn)."""
    cur = fl[CUR]
    o = pose_se2(cur)
    hist = to_local(o, np.stack([pose_se2(f) for f in fl[:NUM_HIST]]))          # [4, 3], dòng cuối ≈ 0
    gt = to_local(o, np.stack([pose_se2(f) for f in fl[NUM_HIST:NUM_HIST + 8]]))  # [8, 3] t+0.5 … t+4 s
    dyn = np.asarray(cur["ego_dynamic_state"], np.float32).reshape(-1)[:4]       # vx, vy, ax, ay
    cmd = np.asarray(cur["driving_command"], np.float32).reshape(-1)[:4]         # one-hot trái/thẳng/phải/không rõ
    ego = np.concatenate([dyn, cmd, hist.reshape(-1)]).astype(np.float32)        # [20]
    keys = {c: (frame_key(cur, c), frame_key(fl[CUR - 1], c), frame_key(fl[CUR + FUT_IDX], c)) for c in cams}
    # vật thể ở khung t và 8 khung tương lai (cho nhãn PDM xấp xỉ và BEV)
    ag, ids = [], {}
    for k in range(0, 9):
        boxes, typ, trk = agents_local(fl[CUR + k], o)
        near = (np.abs(boxes[:, 0]) < 120) & (np.abs(boxes[:, 1]) < 80)      # bỏ vật quá xa cho nhẹ RAM
        tid = np.array([ids.setdefault(t, len(ids)) for t in trk], np.int32)  # chuỗi track → số (trong cảnh)
        ag.append((boxes[near], typ[near], tid[near] if len(tid) else tid))
    return {
        "token": cur["token"], "log": cur["log_name"], "map": cur.get("map_location"),
        "origin": o.astype(np.float64), "ego": ego, "gt": gt.astype(np.float32),
        "keys": keys, "agents": ag,
    }


def is_val(log_name, every=20):
    """Tách theo log (không tách theo cảnh, tránh cảnh gần trùng ở cả train và val): ~5 % log làm val."""
    return int(hashlib.md5(log_name.encode()).hexdigest(), 16) % every == 0


def parse_scene_filter(text):
    """Đọc navtrain.yaml (danh sách log_names, tokens) không cần thư viện yaml."""
    out, cur = {"log_names": [], "tokens": []}, None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("log_names:"):
            cur = "log_names"
        elif s.startswith("tokens:"):
            cur = "tokens"
        elif s.startswith("- ") and cur:
            out[cur].append(s[2:].strip().strip("'\""))
        elif s and not s.startswith("#") and ":" in s and not s.startswith("-"):
            cur = None
    return out
