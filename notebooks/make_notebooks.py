"""Sinh 13 notebook Kaggle: 01 chuẩn bị dữ liệu, 02 train, 03 dự đoán navtest, 04 chấm navsim v1, 05 video, 06 chấm navsim v2,
07 minh hoạ v1 + v2, 08 so sánh hai lần train (1 cam / 3 cam) bằng số liệu + video, 09 dò trọng số chọn quỹ đạo (không train lại),
10 video benchmark của mô hình cuối, 11 đo lỗi "bỏ rẽ" (lệnh rẽ mà mô hình đi thẳng), 12 thêm điều kiện khớp lệnh
vào công thức chọn (dò trên val, không train lại), 13 album nhiều cảnh chọn ngẫu nhiên (tốt / khá / tệ).

Chạy:  python3 notebooks/make_notebooks.py     (kiểm tra cú pháp từng ô code)
Sửa nội dung ô thì sửa ở đây rồi chạy lại, không sửa tay file .ipynb.
"""
import ast
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = "https://github.com/leesanghyoek/World-Models-for-Autonomous-Driving.git"
FEAT_VER = "dinov3_splus16_512x256_crop60_pool8x8_v1"   # notebook mã hoá đã chạy DINOv3 ViT-S+/16

# ----------------------------------------------------------------------------- ô dùng chung
RCLONE_CELL = r'''
def cai_rclone():
    if os.path.exists(RCLONE):
        return
    ok = subprocess.run(["curl", "-fsSL", "-o", "/tmp/rclone.zip",
                         "https://downloads.rclone.org/rclone-current-linux-amd64.zip"]).returncode == 0
    if not ok:  # dự phòng: bản mới nhất trên GitHub Releases
        api = subprocess.run(["curl", "-fsSL", "https://api.github.com/repos/rclone/rclone/releases/latest"],
                             text=True, capture_output=True).stdout
        url = next(a["browser_download_url"] for a in json.loads(api)["assets"] if a["name"].endswith("-linux-amd64.zip"))
        subprocess.run(["curl", "-fsSL", "-o", "/tmp/rclone.zip", url], check=True)
    with zipfile.ZipFile("/tmp/rclone.zip") as z:
        name = next(n for n in z.namelist() if n.endswith("/rclone"))
        with open(RCLONE, "wb") as f:
            f.write(z.read(name))
    os.chmod(RCLONE, 0o755)
    os.remove("/tmp/rclone.zip")

cai_rclone()
print(subprocess.run([RCLONE, "version"], text=True, capture_output=True).stdout.splitlines()[0])
'''

CONF_MD = """## Ô 3. Đọc secret, dựng file cấu hình rclone
Giống các notebook trước: chỉ lấy `scope`, `client_id`, `client_secret` và đoạn JSON `token`. **Không in token.**
Phải dùng đúng cấu hình đã tải dữ liệu lên (quyền `drive.file` chỉ thấy file do chính nó tạo)."""
CONF_CELL = r'''
from kaggle_secrets import UserSecretsClient
raw = UserSecretsClient().get_secret("RCLONE_CONF")
m = re.search(r"\{.*\}", raw, re.S)
if not m:
    raise ValueError("Không thấy đoạn JSON token {...} trong secret RCLONE_CONF. Hãy dán lại nguyên file rclone.conf.")
token = json.loads(m.group(0))
def lay(khoa, mac_dinh=""):
    r = re.search(khoa + r"\s*=\s*([\w.\-]+)", raw)
    return r.group(1) if r else mac_dinh
scope = lay("scope", "drive.file")
client_id, client_secret = lay("client_id"), lay("client_secret")
dong = ["[gdrive]", "type = drive", f"scope = {scope}"]
if client_id:
    dong += [f"client_id = {client_id}", f"client_secret = {client_secret}"]
dong.append(f"token = {json.dumps(token, separators=(',', ':'))}")
with open(CONF, "w") as f:
    f.write("\n".join(dong) + "\n")
os.chmod(CONF, 0o600)
del raw, token

def rclone(*args, capture=True):
    return subprocess.run([RCLONE, "--config", CONF, *args], text=True, capture_output=capture)

def co_tren_drive(path):
    return rclone("lsf", path).returncode == 0 and bool(rclone("lsf", path).stdout.strip())

print("scope:", scope, "| client_id riêng:", bool(client_id))
print("Drive đọc được:", rclone("lsf", "gdrive:", "--dirs-only").stdout.split())
'''

REPO_CELL = r'''
if os.path.exists(CODE):
    subprocess.run(["git", "-C", CODE, "pull", "--ff-only"], check=False)
else:
    subprocess.run(["git", "clone", "--depth", "1", REPO, CODE], check=True)
if CODE not in sys.path:
    sys.path.insert(0, CODE)
# chạy lại ô này sau khi code trên GitHub đổi: bỏ bản cũ đã nạp trong bộ nhớ để import lấy bản mới
for _m in [m for m in sys.modules if m.split(".")[0] in ("wmad", "prep", "smoke_model")]:
    del sys.modules[_m]
print(subprocess.run(["git", "-C", CODE, "log", "-1", "--format=%h %s (%cd)"], text=True, capture_output=True).stdout)
'''


class NB:
    def __init__(self):
        self.cells = []

    def md(self, s):
        self.cells.append(("markdown", s.strip("\n")))

    def code(self, s):
        s = s.strip("\n")
        ast.parse(s)
        self.cells.append(("code", s))

    def save(self, name, gpu):
        nb = {"cells": [], "nbformat": 4, "nbformat_minor": 5,
              "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                           "language_info": {"name": "python"},
                           "kaggle": {"accelerator": "nvidiaTeslaT4" if gpu else "none", "isInternetEnabled": True,
                                      "isGpuEnabled": gpu}}}
        for i, (kind, src) in enumerate(self.cells):
            c = {"cell_type": kind, "id": f"c{i:02d}", "metadata": {}, "source": src.splitlines(keepends=True)}
            if kind == "code":
                c.update(outputs=[], execution_count=None)
            nb["cells"].append(c)
        path = os.path.join(HERE, name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(nb, f, ensure_ascii=False, indent=1)
        print("ghi", path, len(self.cells), "ô")


# ============================================================================= 01
a = NB()
a.md(rf"""
# 01. Chuẩn bị dữ liệu train (Kaggle, CPU)

Ghép **metadata NAVSIM** + **đặc trưng DINOv3** (đã mã hoá ở notebook `ma_hoa_dinov3`) thành một thư mục dữ liệu train trên Drive:
`My Drive/navsim_scene/{FEAT_VER}/navtrain_<số cảnh>/`.

| Bước | Làm gì | Ra |
|---|---|---|
| Ô 5–7 | đọc danh sách cảnh navtrain, giải nén metadata, dựng cảnh 14 khung | trạng thái xe 20 số, quỹ đạo thật `[8, 3]`, hộp vật thể |
| Ô 8–10 | tra đặc trưng theo khoá `log/mã_file`, gom các khung cần (t, t − 0.5 s, t + 2 s) | `frames_CAM_F0.npy [M, 64, 384]` |
| Ô 11 | k-means 256 quỹ đạo | `vocab.npy [256, 8, 4]` |
| Ô 12–13 | bản đồ nuPlan + **nhãn PDM xấp xỉ** (NC, DAC, TTC, EP, C) cho 256 vocab + quỹ đạo thật, bản đồ BEV đáp án | `labels.npy [N, 257, 5]`, `bev.npy [N, 3, 64, 64]` |
| Ô 15 | đẩy lên Drive | |

**Nhãn PDM ở đây là bản xấp xỉ** (tính bằng numpy, bước 0.5 s, không có bộ điều khiển LQR và tuyến đường thật).
Đủ để train và so sánh; điểm chính thức vẫn phải chấm bằng navsim. Sau này có nhãn thật thì thay `labels.npy` cùng định dạng.

**Chuẩn bị:** Settings → Accelerator **None (CPU)**, Internet **On**. Add-ons → Secrets: bật `RCLONE_CONF`.
**Chạy:** lần đầu chạy từng ô để xem kết quả; ổn rồi thì *Save Version → Save & Run All (Commit)*.
**Mặc định 3 cam** (`CAMS_LUU = ["CAM_F0", "CAM_L0", "CAM_R0"]`). Nếu thư mục trên Drive đã có cảnh + nhãn (từ lần chạy 1 cam),
notebook dùng lại, chỉ gom thêm đặc trưng cam còn thiếu (L0, R0: ≈ 4.5 GB mỗi cam).
""")
a.md("## Ô 1. Cấu hình")
a.code(rf'''
import os, re, io, sys, json, time, glob, shutil, zipfile, tarfile, subprocess
import numpy as np

REPO = "{REPO}"
FEAT_VER = "{FEAT_VER}"          # thư mục đặc trưng do notebook mã hoá tạo
CAMS_LUU = ["CAM_F0", "CAM_L0", "CAM_R0"]   # 1 cam: ["CAM_F0"]
N_CANH = 50000                   # số cảnh lấy (None = tất cả cảnh có đặc trưng). Sổ tay: 50k là mức chính
# Khung t − 0.5 s nằm trong gói navtrain_history. Nếu nhóm này chưa mã hoá xong:
#   "bo"     = bỏ cảnh thiếu khung t − 0.5 s (đúng thiết kế, cần history)
#   "dung_t" = tạm dùng khung t thay cho t − 0.5 s để train ngay (ghi vào thư mục riêng, đuôi _chi_t)
THIEU_TM05 = "bo"
TEN_BO = f"navtrain_{{N_CANH or 'all'}}" + ("_chi_t" if THIEU_TM05 == "dung_t" else "")

SRC_RAW = "gdrive:navsim_raw"
SRC_FEAT = f"gdrive:navsim_feat/{{FEAT_VER}}"
DST = f"gdrive:navsim_scene/{{FEAT_VER}}/{{TEN_BO}}"
NAVTRAIN_YAML = ("https://raw.githubusercontent.com/autonomousvision/navsim/v1.1/navsim/planning/script/config/"
                 "common/train_test_split/scene_filter/navtrain.yaml")
RCLONE, CONF = "/tmp/rclone", "/tmp/rclone.conf"        # để ở /tmp, KHÔNG để trong /kaggle/working
CODE = "/tmp/code"
WORK = "/tmp/scene"
OUT = f"{{WORK}}/{{TEN_BO}}"
META_DIR = "/tmp/meta"
N_WORKER = os.cpu_count() or 4
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
print("CPU:", N_WORKER, "| ghi vào:", DST, "| cam:", CAMS_LUU)
''')
a.md("## Ô 2. Cài rclone")
a.code(RCLONE_CELL)
a.md(CONF_MD)
a.code(CONF_CELL)
a.md("## Ô 4. Lấy code từ GitHub")
a.code(REPO_CELL + r'''
from prep import build, labels, meta
from prep.drivable import DrivableMaps, check_alignment
''')
a.md("""## Ô 5. Đã làm tới đâu?
Nếu Drive đã có `index.npz` và `labels.npy` thì bỏ qua phần ghép cảnh và nhãn (Ô 6–7, 9, 11–13), chỉ gom đặc trưng cam còn thiếu.""")
a.code(r'''
if not co_tren_drive(SRC_FEAT):
    raise RuntimeError(f"Không thấy {SRC_FEAT}. Trong navsim_feat có: "
                       f"{rclone('lsf', 'gdrive:navsim_feat', '--dirs-only').stdout.split()} → sửa FEAT_VER ở Ô 1.")
print("đặc trưng:", SRC_FEAT, "| encoder:", json.loads(rclone("cat", f"{SRC_FEAT}/meta.json").stdout)["encoder"])
co = set(rclone("lsf", DST, "--files-only").stdout.split()) if co_tren_drive(DST) else set()
DA_CO_CANH = {"index.npz", "meta.json", "vocab.npy", "labels.npy", "label_mask.npy", "bev.npy", "bev_mask.npy"} <= co
CAM_THIEU = [c for c in CAMS_LUU if f"frames_{c}.npy" not in co]
print("Drive đã có:", sorted(co) or "chưa có gì")
print("ghép cảnh + nhãn:", "ĐÃ CÓ, bỏ qua" if DA_CO_CANH else "cần làm", "| cam cần gom:", CAM_THIEU)
if DA_CO_CANH:
    for f in ["index.npz", "meta.json", "vocab.npy"] + [f"frame_keys_{c}.txt" for c in build.ALL_CAMS]:
        rclone("copyto", f"{DST}/{f}", f"{OUT}/{f}")
''')
a.md("""## Ô 6. Danh sách cảnh navtrain + giải nén metadata
`navtrain.yaml` của navsim v1.1 ghi các log và ≈ 103k token cảnh. Metadata (`openscene_metadata_trainval.tgz`) được đọc thẳng từ Drive,
chỉ giữ file `.pkl` của các log navtrain. Kết quả mong đợi: vài nghìn token, khoảng 1 200 log.""")
a.code(r'''
if not DA_CO_CANH:
    txt = subprocess.run(["curl", "-fsSL", NAVTRAIN_YAML], text=True, capture_output=True, check=True).stdout
    sf = meta.parse_scene_filter(txt)
    TOKENS, LOGS = set(sf["tokens"]), set(sf["log_names"])
    print(f"navtrain: {len(TOKENS)} token, {len(LOGS)} log")
    os.makedirs(META_DIR, exist_ok=True)
    co_san = {os.path.basename(p)[:-4] for p in glob.glob(f"{META_DIR}/*.pkl")}
    if not LOGS <= co_san:
        unz = ["pigz", "-dc"] if shutil.which("pigz") else ["gzip", "-dc"]
        p1 = subprocess.Popen([RCLONE, "--config", CONF, "cat", f"{SRC_RAW}/logs/openscene_metadata_trainval.tgz",
                               "--buffer-size", "64M"], stdout=subprocess.PIPE)
        p2 = subprocess.Popen(unz, stdin=p1.stdout, stdout=subprocess.PIPE, bufsize=1 << 20)
        p1.stdout.close()
        n, t = 0, time.time()
        with tarfile.open(fileobj=p2.stdout, mode="r|") as tf:
            for m in tf:
                ten = os.path.basename(m.name)
                if m.isfile() and ten.endswith(".pkl") and ten[:-4] in LOGS:
                    with open(f"{META_DIR}/{ten}", "wb") as f:
                        shutil.copyfileobj(tf.extractfile(m), f)
                    n += 1
        p2.wait(); p1.wait()
        print(f"giải nén {n} log trong {time.time() - t:.0f} s")
    PKL = sorted(p for p in glob.glob(f"{META_DIR}/*.pkl") if os.path.basename(p)[:-4] in LOGS)
    print(f"có {len(PKL)}/{len(LOGS)} log, {sum(os.path.getsize(p) for p in PKL) / 1e9:.1f} GB")
''')
a.md("""## Ô 7. Dựng cảnh (14 khung: 4 quá khứ + 10 tương lai)
Mỗi cảnh: 20 số trạng thái xe, quỹ đạo thật `[8, 3]`, khoá ảnh 8 cam ở t, t − 0.5 s, t + 2 s, hộp vật thể ở 9 khung (t … t + 4 s).
Đọc pickle bằng bộ đọc an toàn (chỉ cho phép mảng numpy).""")
a.code(r'''
if not DA_CO_CANH:
    t = time.time()
    REC, ERR = build.collect_scenes(PKL, TOKENS, workers=N_WORKER)
    print(f"{len(REC)} cảnh trong {time.time() - t:.0f} s | log lỗi: {len(ERR)}", ERR[:3])
    r = REC[0]
    print("ví dụ:", r["token"], r["log"], r["map"])
    print("  ego 20 số:", np.round(r["ego"], 2).tolist())
    print("  quỹ đạo thật x:", np.round(r["gt"][:, 0], 1).tolist(), "y:", np.round(r["gt"][:, 1], 1).tolist())
    print("  số vật lúc t:", len(r["agents"][0][0]), "| khoá F0 lúc t:", r["keys"]["CAM_F0"][0])
''')
a.md("""## Ô 8. Đặc trưng nào đã có trên Drive
Chỉ dùng gói đã có `done.json`. Tải các file `CAM_xx.txt` (nhỏ) để biết khung nào nằm ở gói nào, hàng nào.""")
a.code(r'''
done = rclone("lsf", "-R", "--files-only", "--include", "done.json", SRC_FEAT).stdout.split()
GOI = sorted(p.rsplit("/", 1)[0] for p in done if p.startswith("navtrain_"))
for nhom in ("navtrain_current", "navtrain_history"):
    tho = [x for x in rclone("lsf", f"{SRC_RAW}/{nhom}", "--files-only").stdout.split() if x.endswith(".tgz")]
    ma = [g for g in GOI if g.startswith(nhom + "/")]
    print(f"{nhom:17s}: {len(tho):2d}/32 gói gốc trên Drive, {len(ma):2d} gói đã mã hoá")
CAN = sorted(set(CAMS_LUU) | {"CAM_F0"})
inc = sum([["--include", f"navtrain_*/*/{c}.txt"] for c in CAN], [])
rclone("copy", SRC_FEAT, "/tmp/feat_txt", *inc, "--transfers", "16")
AVAIL = {c: build.read_avail({g: f"/tmp/feat_txt/{g}/{c}.txt" for g in GOI if os.path.exists(f"/tmp/feat_txt/{g}/{c}.txt")})
         for c in CAN}
print({c: len(v) for c, v in AVAIL.items()}, "khung có đặc trưng")
''')
a.md("""## Ô 9. Chọn cảnh + bảng khung
Giữ cảnh có đặc trưng F0 lúc t và t − 0.5 s; lấy ngẫu nhiên `N_CANH` cảnh. Khung t + 2 s (đáp án của ⑥) có thì dùng, thiếu thì cảnh đó bỏ L_wm.
Tách val theo log (≈ 5 % log).""")
a.code(r'''
if not DA_CO_CANH:
    CD = build.diagnose(REC, AVAIL["CAM_F0"])
    print(json.dumps(CD, ensure_ascii=False, indent=1))
    if CD["có khung t"] == 0:
        raise RuntimeError("Không cảnh nào có đặc trưng khung t: kiểm tra Ô 8 (gói navtrain_current đã mã hoá chưa, FEAT_VER đúng chưa).")
    if CD["có cả t và t − 0.5 s"] == 0 and THIEU_TM05 == "bo":
        raise RuntimeError("Có khung t nhưng thiếu khung t − 0.5 s (gói navtrain_history chưa mã hoá). Chờ mã hoá history, "
                           "hoặc đặt THIEU_TM05 = \"dung_t\" ở Ô 1 để train tạm chỉ với khung t.")
    SEL = build.select_scenes(REC, AVAIL["CAM_F0"], N_CANH, need_tm=(THIEU_TM05 == "bo"))
    RT, RTM, RFUT, FKEYS, N_THAY = build.frame_table(SEL, AVAIL["CAM_F0"])
    META = build.save_index(OUT, SEL, RT, RTM, RFUT, FKEYS, {"feat_ver": FEAT_VER, "nhan": "pdm_xap_xi_v2",
                                                             "tm05_dung_tam_khung_t": N_THAY / max(len(SEL), 1)})
    print(json.dumps({k: META[k] for k in ("n_scenes", "n_frames", "has_fut", "val_ratio", "tm05_dung_tam_khung_t")}, indent=1))
FKEYS = {c: open(f"{OUT}/frame_keys_{c}.txt").read().split() for c in build.ALL_CAMS}
M = len(FKEYS["CAM_F0"])
print("số khung:", M)
''')
a.md("""## Ô 10. Gom đặc trưng các khung cần dùng
Với từng cam: tải `CAM_xx.npy` của từng gói (≈ 0.2–0.5 GB), chép các hàng cần vào `frames_CAM_xx.npy [M, 64, 384]` fp16, rồi xoá gói.""")
a.code(r'''
for c in CAM_THIEU:
    t = time.time()
    plan = build.plan_fill(FKEYS[c], AVAIL[c])
    out = np.lib.format.open_memmap(f"{OUT}/frames_{c}.npy", "w+", np.float16, (M, 64, 384))
    ok = np.zeros(M, np.uint8)
    for i, (g, (src, dst)) in enumerate(sorted(plan.items())):
        r = rclone("copyto", f"{SRC_FEAT}/{g}/{c}.npy", "/tmp/goi.npy")
        if r.returncode != 0:
            print("  lỗi tải", g, r.stderr[-300:]); continue
        build.fill_from_archive(out, ok, "/tmp/goi.npy", src, dst)
        os.remove("/tmp/goi.npy")
        print(f"  {c} {i + 1}/{len(plan)} {g}: {len(dst)} khung", flush=True)
    out.flush(); del out
    np.save(f"{OUT}/frames_ok_{c}.npy", ok)
    print(f"{c}: {ok.mean():.1%} khung có đặc trưng, {os.path.getsize(f'{OUT}/frames_{c}.npy') / 1e9:.1f} GB, {time.time() - t:.0f} s")
''')
a.md("## Ô 11. Vocab: k-means 256 quỹ đạo (chỉ trên tập train)")
a.code(r'''
if not DA_CO_CANH:
    t = time.time()
    VOCAB = build.make_vocab(SEL, 256)
    np.save(f"{OUT}/vocab.npy", VOCAB)
    print("vocab", VOCAB.shape, f"{time.time() - t:.0f} s | x cuối: min {VOCAB[:, -1, 0].min():.1f}, max {VOCAB[:, -1, 0].max():.1f} m")
''')
a.md("""## Ô 12. Bản đồ nuPlan → mặt đường được chạy
Giải nén `map.gpkg` từ `navsim_raw/maps/nuplan-maps-v1.1.zip`. Kiểm tra: tâm xe phải nằm trên mặt đường ở > 90 % cảnh.
Nếu kiểm tra hỏng thì bỏ bản đồ: DAC bị che khi train, kênh mặt đường của BEV cũng bỏ.""")
a.code(r'''
MAPS = None
if not DA_CO_CANH:
    try:
        if not glob.glob("/tmp/maps/**/map.gpkg", recursive=True):
            rclone("copyto", f"{SRC_RAW}/maps/nuplan-maps-v1.1.zip", "/tmp/maps.zip")
            with zipfile.ZipFile("/tmp/maps.zip") as z:
                for n in z.namelist():
                    if n.endswith(".gpkg"):
                        z.extract(n, "/tmp/maps")
            os.remove("/tmp/maps.zip")
        MAPS = DrivableMaps("/tmp/maps", {r["map"] for r in SEL})
        ty_le, n = check_alignment(MAPS, SEL)
        print(f"tâm xe nằm trên mặt đường: {ty_le:.1%} ({n} cảnh thử)")
        if ty_le < 0.8:
            print("⚠ bản đồ không khớp toạ độ → bỏ bản đồ"); MAPS = None
    except Exception as e:
        print("⚠ không dùng được bản đồ:", e); MAPS = None
''')
a.md("""## Ô 13. Nhãn PDM xấp xỉ + BEV đáp án
Với mỗi cảnh: 257 quỹ đạo (256 vocab + quỹ đạo thật) × 8 bước, so hộp xe mình với hộp vật thể (định lý trục tách).
Kết quả mong đợi: quỹ đạo thật có PDMS xấp xỉ cao (≈ 0.9), vocab tốt nhất (oracle) cao hơn nữa.""")
a.code(r'''
if not DA_CO_CANH:
    t = time.time()
    LAB, MSK, BEV, BM = build.compute_labels(SEL, VOCAB, MAPS, workers=N_WORKER)
    np.save(f"{OUT}/labels.npy", LAB); np.save(f"{OUT}/label_mask.npy", MSK)
    np.save(f"{OUT}/bev.npy", BEV); np.save(f"{OUT}/bev_mask.npy", BM)
    print(f"xong {len(SEL)} cảnh trong {(time.time() - t) / 60:.1f} phút")
    build.label_report(LAB, MSK)
''')
a.md("## Ô 14. Xem thử 4 cảnh: BEV đáp án, quỹ đạo thật (xanh), vocab tô màu theo PDMS xấp xỉ (đỏ = 0, xanh = 1)")
a.code(r'''
if not DA_CO_CANH:
    import matplotlib.pyplot as plt
    from wmad.viz import bev_rgb
    V3 = labels.vocab3(VOCAB)
    fig, axs = plt.subplots(1, 4, figsize=(18, 5))
    for ax, i in zip(axs, np.linspace(0, len(SEL) - 1, 4).astype(int)):
        ax.imshow(bev_rgb(BEV[i].astype(np.float32)), extent=(-32, 32, -32, 32))
        P = labels.pdms(LAB[i].astype(np.float32))
        for k in np.argsort(P[:256]):
            ax.plot(-V3[k, :, 1], V3[k, :, 0], color=plt.cm.RdYlGn(P[k]), lw=0.6, alpha=0.6)
        g = SEL[i]["gt"]
        ax.plot(-g[:, 1], g[:, 0], "o--", color="#1f8a5b", ms=3)
        ax.add_patch(plt.Rectangle((-1.15, -1.13), 2.3, 5.18, color="#14304f"))
        ax.set_xlim(-32, 32); ax.set_ylim(-20, 44); ax.set_title(f"{SEL[i]['token']}  PDMS người lái≈{P[256]:.2f}", fontsize=8)
    plt.show()
''')
a.md("## Ô 15. Đẩy lên Drive")
a.code(r'''
t = time.time()
r = rclone("copy", OUT, DST, "--transfers", "4", "--drive-chunk-size", "128M")
print(r.stderr[-500:] or "đã đẩy", f"({time.time() - t:.0f} s)")
print(rclone("size", DST).stdout)
print(rclone("lsf", DST).stdout)
''')
a.save("01_chuan_bi_du_lieu.ipynb", gpu=False)

# ============================================================================= 02
b = NB()
b.md(rf"""
# 02. Train mô hình World Model (Kaggle, GPU T4)

Mô hình đủ các khối của cấu hình B (② ③ ④ ⑤ ⑦ ⑥ ⑧ + khối chọn), đặc trưng ảnh ① đọc từ notebook 01.
Mặc định **3 cam (F0, L0, R0)**: (64 + 32 + 32) token × 2 thời điểm = 256 token ảnh, z_t `[B, 257, 384]` như sổ tay.
Khởi tạo từ mô hình 1 cam `f0_v1` (`INIT_FROM`): các khối giữ nguyên, chỉ phần nhúng camera / vị trí mở rộng thêm.

| Loss | Khối | Trọng số |
|---|---|---|
| L_im: CE với nhãn mềm softmax(−d²/τ) | ⑦ | 1 |
| L_sub: BCE 5 điểm phụ × 256 quỹ đạo | ⑦ | 1 |
| L_wm: smooth-L1 giữa ẑ(a_gt) và đặc trưng F0 thật lúc t + 2 s | ⑥ | 0.5 |
| L_rr: BCE 5 điểm × 4 ứng viên (thật + 2 âm top-16 + 1 âm ngẫu nhiên) | ⑥ | 0.5 |
| L_bev: BCE + Dice, 3 kênh 64 × 64 | ⑧ | 0.5 |

**Chuẩn bị:** Accelerator **GPU T4 x1** (P100 cũng được), Internet **On**, Secrets: bật `RCLONE_CONF`.
**Chạy:** lần đầu chạy từng ô (Ô 5 chạy thử trên dữ liệu giả ≈ 1–2 phút). Ổn rồi thì *Save & Run All (Commit)*.
Checkpoint được đẩy lên `My Drive/navsim_ckpt/<RUN>/` sau mỗi epoch. Hết 12 giờ thì Commit lại: tự train tiếp từ `last.pt`.

**Đọc kết quả:** PDMS ở đây là **PDMS xấp xỉ** của quỹ đạo vocab được chọn (tra từ nhãn), không phải điểm NAVSIM chính thức.
Dùng để so các lần chạy và chọn λ. Mốc quan trọng: phải cao hơn rõ khi bỏ camera (xem Ô 10).

**Trước khi chạy:** notebook 01 đã chạy với 3 cam (có `frames_CAM_L0.npy`, `frames_CAM_R0.npy` trên Drive).
Quay về 1 cam: `CAMS = ["CAM_F0"]`, `INIT_FROM = None`, `RUN` khác.

**Mặc định hiện tại: `f3_v3`** = f3_v2 nhưng **không** lấy thêm cảnh "khó đặt ngang" (`W_MAU_KHO = 1`).
f3_v2 (notebook 09 trên val): bỏ rẽ + rẽ ngược 25 → 16 cảnh, nhưng cảnh bị đâm 1.5 % → 2.2 %, tăng gần hết ở cảnh dừng / đi chậm
sau xe khác. Lý do nghi ngờ: cảnh khó đặt ngang chiếm 47.5 % số cảnh, cộng với rẽ gắt thì 77.5 % số lần lấy, cảnh bình thường chỉ
còn ≈ 22 %. f3_v3 đổi đúng một thứ đó (cảnh bình thường ≈ 60 % số lần lấy) để biết có phải nguyên nhân không.

f3_v2 train tiếp từ `f3_v1/best.pt` để sửa lỗi rẽ (notebook 11, 12: mô hình bỏ rẽ hoặc đặt quỹ đạo rẽ
lệch ngang; chọn lại quỹ đạo không sửa được). Bốn thay đổi, đều nằm trong `Cfg` (tắt hết = f3_v1):

| Thay đổi | Ô 1 | Vì sao |
|---|---|---|
| nhúng lệnh lái vào từng truy vấn quỹ đạo của ⑦ (`E_cmd`, khởi tạo 0 → lúc đầu giống hệt f3_v1) | `CMD_EMBED` | lệnh chỉ là 4 số trong token ego, ⑦ nghe lệnh yếu |
| lấy cảnh rẽ gắt (người lái lệch > 5 m) nhiều gấp 3 | `W_MAU_RE` | rẽ gắt hiếm (≈ 20 % cảnh) |
| lấy cảnh "khó đặt ngang" nhiều gấp 2 (≥ 25 % quỹ đạo vocab gần người lái có DAC = 0); **f3_v3: tắt** | `W_MAU_KHO` | lỗi "rẽ nhưng ra khỏi đường" |
| L_sub: DAC × 2; L_bev: 0.5 → 1 (kênh mặt đường của ⑧ từ bản đồ, chỉ dùng lúc train) | `SUB_LOSS_W`, `BEV_W` | ⑦ chưa biết chính xác lề đường khi rẽ |

Sau khi train: notebook 09 với `RUN = "f3_v3"` (dò lại trọng số, so với f3_v1 / f3_v2 trên val). Chỉ khi tốt hơn f3_v1 mới chạy
03 → 04 (Ô 12 so với f3_v1: đặt `SO_VOI = "f3_v1"`) → 11.
""")
b.md("## Ô 1. Cấu hình")
b.code(rf'''
import os, re, sys, json, time, shutil, zipfile, subprocess
import numpy as np

REPO = "{REPO}"
FEAT_VER = "{FEAT_VER}"
DATA = f"gdrive:navsim_scene/{{FEAT_VER}}/navtrain_50000"   # thư mục notebook 01 đã tạo (thêm đuôi _chi_t nếu 01 dùng THIEU_TM05 = "dung_t")
CAMS = ["CAM_F0", "CAM_L0", "CAM_R0"]   # 1 cam: ["CAM_F0"]
RUN = "f3_v3"                     # tên lần chạy; checkpoint ở gdrive:navsim_ckpt/<RUN>  (các lần trước: "f3_v1", "f3_v2")
INIT_FROM = "f3_v1/best.pt"       # train tiếp từ mô hình này (f3_v1 khởi tạo từ "f0_v1/best.pt"; None = train từ đầu)
EPOCHS, BATCH, LR = 8, 64, 1e-4   # f3_v1: 20, 64, 3e-4 (best ở epoch 7); f3_v2 chỉ tinh chỉnh nên ít epoch, LR nhỏ
# f3_v2 (đặt CMD_EMBED = False, W_MAU_RE = W_MAU_KHO = 1, SUB_LOSS_W = (1, 1, 1, 1, 1), BEV_W = 0.5 để quay về f3_v1)
CMD_EMBED = True                  # nhúng lệnh lái vào truy vấn quỹ đạo của ⑦
W_MAU_RE, W_MAU_KHO = 3.0, 1.0    # lấy cảnh rẽ gắt × 3; cảnh khó đặt ngang × 1 (f3_v2: × 2 → va chạm tăng)
SUB_LOSS_W = (1.0, 2.0, 1.0, 1.0, 1.0)   # L_sub: NC, DAC, TTC, EP, C
BEV_W = 1.0                       # trọng số L_bev (f3_v1: 0.5)
MAX_HOURS = 11.0                  # Kaggle cắt ở 12 giờ
WORKERS = 4
CHAY_THU = True                   # Ô 5: chạy thử trên dữ liệu giả trước

RCLONE, CONF = "/tmp/rclone", "/tmp/rclone.conf"
CODE, LOCAL, OUT_DIR = "/tmp/code", "/tmp/data", "/kaggle/working/ckpt"
CKPT_DST = f"gdrive:navsim_ckpt/{{RUN}}"
T0 = time.time()
os.makedirs(OUT_DIR, exist_ok=True)
''')
b.md("## Ô 2. Cài rclone")
b.code(RCLONE_CELL)
b.md(CONF_MD)
b.code(CONF_CELL)
b.md("## Ô 4. Lấy code từ GitHub, kiểm tra GPU")
b.code(REPO_CELL + r'''
import torch
from wmad.config import Cfg
from wmad.data import SceneData
from wmad.model import param_report
from wmad.train import build_model, evaluate, train
print("torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "KHÔNG CÓ GPU")
''')
b.md("""## Ô 5. Chạy thử trên dữ liệu giả
Kiểm tra shape từng khối, số tham số (⑤ ≈ 7.1M, ⑥ ≈ 16M), loss giảm, chọn quỹ đạo, nạp mô hình 1 cam vào mô hình 3 cam,
và các lựa chọn f3_v2 (nhúng lệnh lái, lấy mẫu có trọng số, nạp f3_v1 vào f3_v2).
Kết quả mong đợi: dòng cuối `Chạy thử thành công.`""")
b.code(r'''
if CHAY_THU:
    # nạp theo đường dẫn file: trên Kaggle tên "tests" có thể trùng một gói khác đã cài sẵn
    import importlib.util
    spec = importlib.util.spec_from_file_location("smoke_model", f"{CODE}/tests/smoke_model.py")
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)
    smoke.main("/tmp/smoke")
''')
b.md("""## Ô 6. Tải dữ liệu từ Drive về đĩa Kaggle
Chỉ tải file cần cho các cam đang dùng. 50k cảnh: 1 cam ≈ 5 GB, 3 cam ≈ 14 GB. In dung lượng trống trước khi tải.""")
b.code(r'''
t = time.time()
can = ["index.npz", "meta.json", "vocab.npy", "labels.npy", "label_mask.npy", "bev.npy", "bev_mask.npy"]
can += [f"frames_{c}.npy" for c in CAMS] + [f"frames_ok_{c}.npy" for c in CAMS]
inc = sum([["--include", f] for f in can], [])
os.makedirs(LOCAL, exist_ok=True)
ls = {x["Path"]: x["Size"] for x in json.loads(rclone("lsjson", DATA, "--files-only").stdout or "[]")}
can_tai = sum(ls.get(f, 0) for f in can if not os.path.exists(f"{LOCAL}/{f}"))
trong = shutil.disk_usage(LOCAL).free
print(f"cần tải {can_tai / 1e9:.1f} GB | đĩa còn trống {trong / 1e9:.1f} GB ({LOCAL})")
assert can_tai < trong - 2e9, "không đủ chỗ trên đĩa Kaggle: giảm số cam hoặc dọn /kaggle/working"
r = rclone("copy", DATA, LOCAL, *inc, "--transfers", "8", "--multi-thread-streams", "8")
print(r.stderr[-500:] or "ok", f"| {time.time() - t:.0f} s")
thieu = [f for f in can if not os.path.exists(f"{LOCAL}/{f}")]
assert not thieu, f"thiếu {thieu}: chạy notebook 01 (với đủ cam) trước"
print(json.dumps(json.load(open(f"{LOCAL}/meta.json")), ensure_ascii=False, indent=1)[:1500])
''')
b.md("""## Ô 7. Train tiếp nếu đã có checkpoint
Có `last.pt` trên Drive thì tải về và train tiếp từ epoch sau.""")
b.code(r'''
rclone("copy", CKPT_DST, OUT_DIR, "--include", "last.pt", "--include", "best.pt", "--include", "history.json")
print("checkpoint có sẵn:", os.listdir(OUT_DIR))
INIT = None
if INIT_FROM and not os.path.exists(f"{OUT_DIR}/last.pt"):
    rclone("copyto", f"gdrive:navsim_ckpt/{INIT_FROM}", "/tmp/init.pt")
    INIT = "/tmp/init.pt"
''')
b.md("""## Ô 8. Train
Mỗi 100 bước in loss từng phần; hết mỗi epoch in PDMS val (xấp xỉ), L2 4 s, và đẩy checkpoint lên Drive.""")
b.code(r'''
cfg = Cfg(cams=tuple(CAMS), cmd_embed=CMD_EMBED, w_mau_re=W_MAU_RE, w_mau_kho=W_MAU_KHO, sub_loss_w=tuple(SUB_LOSS_W),
          loss_w={**Cfg().loss_w, "bev": BEV_W})
print(cfg)
def day_len(ep, m):
    rclone("copy", OUT_DIR, CKPT_DST, "--include", "*.pt", "--include", "history.json")
model, hist = train(cfg, LOCAL, OUT_DIR, epochs=EPOCHS, batch_size=BATCH, lr=LR, workers=WORKERS,
                    max_hours=MAX_HOURS, on_epoch=day_len, init_from=INIT, t0=T0)
day_len(None, None)
''')
b.md("""## Ô 9. Kết quả theo epoch
`pdms_lam1`: mô hình đầy đủ (⑦ + ⑥, λ = 1). `pdms_chi_k7`: chỉ dùng ⑦. `pdms_lam0`: top-16 của ⑦ nhưng không cộng ⑥.
Nếu `pdms_lam1` > `pdms_lam0` thì world model ⑥ có ích. `pdms_oracle`: trần (vocab tốt nhất), `pdms_gt`: người lái.""")
b.code(r'''
import matplotlib.pyplot as plt
hist = json.load(open(f"{OUT_DIR}/history.json"))
cot = ["epoch", "train_total", "loss_total", "pdms_lam1", "pdms_lam0", "pdms_chi_k7", "pdms_gan_gt", "pdms_oracle", "pdms_gt", "l2_4s", "nc_lam1"]
print(" | ".join(f"{c:>11s}" for c in cot))
for h in hist:
    print(" | ".join(f"{h.get(c, float('nan')):11.4f}" for c in cot))
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
for k in ["train_im", "train_sub", "train_wm", "train_rr", "train_bev"]:
    ax[0].plot([h[k] for h in hist], label=k)
ax[0].legend(); ax[0].set_title("loss train")
for k in ["pdms_lam1", "pdms_lam0", "pdms_chi_k7", "pdms_oracle", "pdms_gt"]:
    ax[1].plot([h[k] for h in hist], label=k)
ax[1].legend(); ax[1].set_title("PDMS val (xap xi)")
ax[2].plot([h["l2_4s"] for h in hist], label="L2 4 s"); ax[2].plot([h["l2_2s"] for h in hist], label="L2 2 s")
ax[2].legend(); ax[2].set_title("L2 (m)")
plt.show()
''')
b.md("""## Ô 10. Đánh giá `best.pt` trên toàn bộ val + kiểm tra mô hình có dùng camera không
Chạy lại val với đặc trưng ảnh bị xoá về 0. Nếu PDMS gần như không đổi → mô hình "lười", chỉ dựa vào trạng thái xe.""")
b.code(r'''
from torch.utils.data import DataLoader
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ck = torch.load(f"{OUT_DIR}/best.pt", map_location=dev, weights_only=False)
model = build_model(cfg, LOCAL, dev); model.load_state_dict(ck["model"])
ds_va = SceneData(LOCAL, cfg, "val")
dl = DataLoader(ds_va, 128, num_workers=WORKERS, multiprocessing_context="fork")
m = evaluate(model, dl, dev)
print(f"best.pt (epoch {ck['epoch']}), {len(ds_va)} cảnh val")
for k in sorted(m):
    if k.startswith(("pdms", "l2", "nc")):
        print(f"  {k:14s} {m[k]:.4f}")

class KhongAnh(torch.utils.data.Dataset):
    def __init__(self, ds): self.ds = ds
    def __len__(self): return len(self.ds)
    def __getitem__(self, i):
        x = self.ds[i]; x["img"] = torch.zeros_like(x["img"]); return x
m0 = evaluate(model, DataLoader(KhongAnh(ds_va), 128, num_workers=WORKERS, multiprocessing_context="fork"), dev)
print(f"xoá ảnh: PDMS {m0['pdms_lam1']:.4f} (có ảnh {m['pdms_lam1']:.4f}) → camera đóng góp {m['pdms_lam1'] - m0['pdms_lam1']:+.4f}")
''')
b.md("## Ô 11. Xem 6 cảnh val: vocab (xám), top-16 (cam), mô hình chọn (đỏ), người lái (xanh); bên phải là BEV ⑧ đoán")
b.code(r'''
from wmad.viz import plot_scene
for i in np.linspace(0, len(ds_va) - 1, 6).astype(int):
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.4))
    print(i, plot_scene(model, ds_va, i, dev, ax=ax))
    plt.show()
''')
b.save("02_train.ipynb", gpu=True)


# ----------------------------------------------------------------------------- ô dùng chung cho 03 và 04
NAVSIM_GIT = "https://github.com/autonomousvision/navsim"
TRICH_META_FN = r'''
def trich_metadata(tgz_tren_drive, logs, thu_muc):
    """Đọc thẳng file .tgz metadata trên Drive, chỉ giữ file .pkl của các log cần."""
    os.makedirs(thu_muc, exist_ok=True)
    co_san = {os.path.basename(p)[:-4] for p in glob.glob(f"{thu_muc}/*.pkl")}
    if not set(logs) <= co_san:
        unz = ["pigz", "-dc"] if shutil.which("pigz") else ["gzip", "-dc"]
        p1 = subprocess.Popen([RCLONE, "--config", CONF, "cat", tgz_tren_drive, "--buffer-size", "64M"], stdout=subprocess.PIPE)
        p2 = subprocess.Popen(unz, stdin=p1.stdout, stdout=subprocess.PIPE, bufsize=1 << 20)
        p1.stdout.close()
        n, t = 0, time.time()
        with tarfile.open(fileobj=p2.stdout, mode="r|") as tf:
            for m in tf:
                ten = os.path.basename(m.name)
                if m.isfile() and ten.endswith(".pkl") and ten[:-4] in logs:
                    with open(f"{thu_muc}/{ten}", "wb") as f:
                        shutil.copyfileobj(tf.extractfile(m), f)
                    n += 1
        p2.wait(); p1.wait()
        print(f"giải nén {n} log trong {time.time() - t:.0f} s")
    pk = sorted(p for p in glob.glob(f"{thu_muc}/*.pkl") if os.path.basename(p)[:-4] in logs)
    print(f"có {len(pk)}/{len(logs)} log, {sum(os.path.getsize(p) for p in pk) / 1e9:.2f} GB")
    return pk
'''

# ============================================================================= 03
c = NB()
c.md(rf"""
# 03. Dự đoán quỹ đạo trên navtest (Kaggle, GPU)

Chạy mô hình đã train (`gdrive:navsim_ckpt/<RUN>/best.pt`) trên **toàn bộ navtest** (≈ 12 146 cảnh, tập test chính thức của NAVSIM v1),
rồi ghi quỹ đạo ra `gdrive:navsim_eval/navtest/<RUN>/du_doan.npz`. **Notebook 04 chấm điểm file này bằng bộ chấm navsim thật.**

| Bước | Làm gì | Ra |
|---|---|---|
| Ô 5–6 | đọc `navtest.yaml`, giải nén metadata test, dựng cảnh (dùng lại `prep/` như navtrain) | 20 số trạng thái xe, quỹ đạo người lái |
| Ô 7–8 | tra đặc trưng DINOv3 của tập test (`navsim_feat/…/test_camera`) cho **các cam mô hình dùng** (đọc từ checkpoint), gom khung t và t − 0.5 s | `frames_CAM_xx.npy` |
| Ô 9 | chạy `best.pt`, chọn quỹ đạo với λ = 0, 1, 2 | quỹ đạo `[8, 3]` mỗi cảnh |
| Ô 10 | ghi `du_doan.npz` lên Drive | |

Trong `du_doan.npz` có 5 phương án, mỗi cái `[N, 8, 3]`:
`mo_hinh_lam0` (chỉ ⑦), `mo_hinh_lam1`, `mo_hinh_lam2` (⑦ + ⑥), `nguoi_lai` (quỹ đạo thật, để **kiểm tra bộ chấm**: phải ra ≈ 94.8),
`van_toc_khong_doi` (mốc của navsim, phải ra ≈ 20.6). Nếu đã chạy notebook 09 và `TRONG_SO = True`: thêm `mo_hinh_ts`
(cùng mô hình, công thức chọn đã dò trên val: `gdrive:navsim_eval/chon_trong_so/<RUN>/trong_so_chon.json`).
Nếu đã chạy notebook 12 và `LENH = True`: thêm `mo_hinh_lenh` (công thức chọn có điều kiện khớp lệnh lái,
`…/chon_trong_so/<RUN>/quy_tac_lenh/quy_tac_lenh.json`). Thêm mảng `lenh` [N] (0 trái, 1 thẳng, 2 phải, 3 không rõ) để đếm bỏ rẽ.

**Chuẩn bị:** Accelerator **GPU T4** (CPU cũng chạy được, chậm hơn), Internet **On**, secret `RCLONE_CONF`. Khoảng 20–30 phút.
""")
c.md("## Ô 1. Cấu hình")
c.code(rf'''
import os, re, io, sys, json, time, glob, shutil, zipfile, tarfile, subprocess
import numpy as np

REPO = "{REPO}"
FEAT_VER = "{FEAT_VER}"
RUN = "f3_v1"                     # lần train cần đánh giá (gdrive:navsim_ckpt/<RUN>); kết quả chính. Đã chấm thêm: "f3_v3" (kém hơn), "f0_v1" (1 cam)
CKPT = "best.pt"
LAMS = [0.0, 1.0, 2.0]
KIEM_TRA_ANH = True               # thêm 2 phương án kiểm tra: ảnh của cảnh khác / ảnh bằng 0 (λ = 1) → mô hình có thật sự nhìn ảnh?
TRONG_SO = True                   # thêm phương án mo_hinh_ts: công thức chọn đã dò ở notebook 09 (bỏ qua nếu chưa chạy 09)
LENH = False                      # True: thêm mo_hinh_lenh (quy tắc khớp lệnh, notebook 12). f3_v1: 12 kết luận KHÔNG NÊN (w_cmd = 0)
NAVSIM_REF = "v1.1"
NAVTEST_YAML = (f"https://raw.githubusercontent.com/autonomousvision/navsim/{{NAVSIM_REF}}/navsim/planning/script/config/"
                "common/train_test_split/scene_filter/navtest.yaml")
SRC_RAW = "gdrive:navsim_raw"
SRC_FEAT = f"gdrive:navsim_feat/{{FEAT_VER}}"
DST = f"gdrive:navsim_eval/navtest/{{RUN}}"
RCLONE, CONF = "/tmp/rclone", "/tmp/rclone.conf"
CODE = "/tmp/code"
WORK = "/tmp/navtest"
META_DIR = f"{{WORK}}/meta"
N_WORKER = os.cpu_count() or 4
os.makedirs(WORK, exist_ok=True)
print("CPU:", N_WORKER, "| mô hình:", RUN, CKPT, "| ghi vào:", DST)
''')
c.md("## Ô 2. Cài rclone")
c.code(RCLONE_CELL)
c.md(CONF_MD)
c.code(CONF_CELL)
c.md("## Ô 4. Lấy code từ GitHub")
c.code(REPO_CELL + r'''
import torch
from prep import build, meta
from wmad.predict import load_checkpoint, predict, constant_velocity, l2_report
print("torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "không có (chạy CPU)")
''' + TRICH_META_FN)
c.md("""## Ô 5. Danh sách cảnh navtest + metadata tập test
`navtest.yaml` (navsim v1.1) ghi các log và token cảnh. Metadata lấy từ `navsim_raw/logs/openscene_metadata_test.tgz` (476 MB).""")
c.code(r'''
txt = subprocess.run(["curl", "-fsSL", NAVTEST_YAML], text=True, capture_output=True, check=True).stdout
sf = meta.parse_scene_filter(txt)
TOKENS, LOGS = set(sf["tokens"]), set(sf["log_names"])
print(f"navtest: {len(TOKENS)} token, {len(LOGS)} log")
PKL = trich_metadata(f"{SRC_RAW}/logs/openscene_metadata_test.tgz", LOGS, META_DIR)
''')
c.md("""## Ô 6. Dựng cảnh
Giống navtrain: 14 khung (4 quá khứ + 10 tương lai), token = khung thứ 4. Mong đợi: số cảnh = số token trong yaml.""")
c.code(r'''
t = time.time()
REC, ERR = build.collect_scenes(PKL, TOKENS, workers=N_WORKER)
print(f"{len(REC)} cảnh / {len(TOKENS)} token trong yaml, {time.time() - t:.0f} s | log lỗi: {len(ERR)}", ERR[:3])
thieu_meta = TOKENS - {r["token"] for r in REC}
print("token không dựng được cảnh:", len(thieu_meta))
r = REC[0]
print("ví dụ:", r["token"], r["log"], "| v =", np.round(r["ego"][:2], 2).tolist(), "| quỹ đạo thật x:", np.round(r["gt"][:, 0], 1).tolist())
''')
c.md("""## Ô 7. Checkpoint + đặc trưng tập test
Đọc từ checkpoint mô hình dùng cam nào (1 cam: F0; 3 cam: F0, L0, R0). Notebook mã hoá đã chạy cả 32 gói `test_camera`
cho đủ 8 cam: tải các file `CAM_xx.txt` (nhỏ) để biết khung nào ở gói nào.""")
c.code(r'''
assert rclone("copyto", f"gdrive:navsim_ckpt/{RUN}/{CKPT}", "/tmp/ckpt.pt").returncode == 0, "không tải được checkpoint"
CAMS = list(torch.load("/tmp/ckpt.pt", map_location="cpu", weights_only=False)["cfg"]["cams"])
print(f"{RUN}/{CKPT} dùng cam: {CAMS}")
done = rclone("lsf", "-R", "--files-only", "--include", "done.json", SRC_FEAT).stdout.split()
GOI = sorted(p.rsplit("/", 1)[0] for p in done if p.startswith("test_camera/"))
print(len(GOI), "gói test_camera đã mã hoá")
inc = sum([["--include", f"test_camera/*/{c}.txt"] for c in CAMS], [])
rclone("copy", SRC_FEAT, "/tmp/feat_txt", *inc, "--transfers", "16")
AVAIL = {c: build.read_avail({g: f"/tmp/feat_txt/{g}/{c}.txt" for g in GOI if os.path.exists(f"/tmp/feat_txt/{g}/{c}.txt")})
         for c in CAMS}
print({c: len(v) for c, v in AVAIL.items()}, "khung có đặc trưng")
print(json.dumps(build.diagnose(REC, AVAIL["CAM_F0"]), ensure_ascii=False, indent=1))
''')
c.md("""## Ô 8. Gom khung t và t − 0.5 s
Cảnh thiếu khung t − 0.5 s thì dùng tạm khung t. Cảnh thiếu cả khung t thì mô hình không chạy được: dùng quỹ đạo vận tốc không đổi
(và in ra số cảnh như vậy; mong đợi 0).""")
c.code(r'''
t = time.time()
SEL = build.select_scenes(REC, AVAIL["CAM_F0"], None, need_tm=False)
RT, RTM, _, FKEYS, N_THAY = build.frame_table(SEL, AVAIL["CAM_F0"])
M = len(FKEYS["CAM_F0"])
print(f"{len(SEL)}/{len(REC)} cảnh có khung t | {N_THAY} cảnh dùng tạm khung t cho t − 0.5 s | {M} khung cần gom")
FR, OK = {}, {}
for c in CAMS:                                         # hàng giống nhau giữa các cam: hàng k = cùng một thời điểm
    path = f"{WORK}/frames_{c}.npy"
    out = np.lib.format.open_memmap(path, "w+", np.float16, (M, 64, 384))
    ok = np.zeros(M, np.uint8)
    plan = build.plan_fill(FKEYS[c], AVAIL[c])
    for i, (g, (src, dst)) in enumerate(sorted(plan.items())):
        r = rclone("copyto", f"{SRC_FEAT}/{g}/{c}.npy", "/tmp/goi.npy")
        if r.returncode != 0:
            print("  lỗi tải", g, r.stderr[-300:]); continue
        build.fill_from_archive(out, ok, "/tmp/goi.npy", src, dst)
        os.remove("/tmp/goi.npy")
        print(f"  {c} {i + 1}/{len(plan)} {g}: {len(dst)} khung", flush=True)
    out.flush(); del out
    FR[c], OK[c] = np.load(path, mmap_mode="r"), ok
    print(f"{c}: {ok.mean():.1%} khung có đặc trưng (khung t: {ok[RT].mean():.1%}), {os.path.getsize(path) / 1e9:.1f} GB")
print(f"gom xong trong {time.time() - t:.0f} s")
assert OK["CAM_F0"][RT].all(), "có cảnh thiếu đặc trưng F0 khung t sau khi gom"
''')
c.md("""## Ô 9. Chạy mô hình
`best.pt` của lần train `RUN`. Với mỗi cảnh: ⑦ chấm 256 quỹ đạo → top-16 → ⑥ chấm lại → chọn theo `Final = Score₇ + λ·log ŝ`.
In thêm L2 so với người lái (chỉ để tham khảo; điểm chính là PDMS ở notebook 04).""")
c.code(r'''
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, cfg, EPOCH = load_checkpoint("/tmp/ckpt.pt", dev)
print(f"{RUN}/{CKPT}: epoch {EPOCH}, cam {cfg.cams}")
t = time.time()
P = predict(model, FR, RT, RTM, np.stack([r["ego"] for r in SEL]), LAMS, dev=dev, ok=OK)
print(f"xong {len(SEL)} cảnh trong {time.time() - t:.0f} s")

TOK = np.array([r["token"] for r in REC])
EGO = np.stack([r["ego"] for r in REC])
GT = np.stack([r["gt"] for r in REC]).astype(np.float32)
CV = constant_velocity(EGO)
vi_tri = {r["token"]: i for i, r in enumerate(SEL)}
co = np.array([t in vi_tri for t in TOK])
j = np.array([vi_tri[t] for t in TOK[co]])
KQ = {"token": TOK, "nguoi_lai": GT, "van_toc_khong_doi": CV, "lenh": EGO[:, 4:8].argmax(1).astype(np.int8)}
for l in LAMS:
    a = CV.copy()
    a[co] = P[f"lam{l:g}"][j]
    KQ[f"mo_hinh_lam{l:g}"] = a
if KIEM_TRA_ANH:
    # Giữ nguyên trạng thái xe (vận tốc, gia tốc, lệnh, quá khứ), chỉ thay ảnh:
    #  - anh_canh_khac: ảnh của một cảnh navtest khác chọn ngẫu nhiên (ảnh thật, nhưng sai bối cảnh)
    #  - anh_bang_0: không có ảnh
    # Mô hình nhìn ảnh thật sự thì PDMS phải tụt rõ so với mo_hinh_lam1.
    ego_sel = np.stack([r["ego"] for r in SEL])
    hv = np.random.default_rng(0).permutation(len(SEL))
    thu = {"kiem_tra_anh_canh_khac": (FR, RT[hv], RTM[hv], OK),
           "kiem_tra_anh_bang_0": ({c: np.zeros((1, 64, 384), np.float16) for c in CAMS}, np.zeros(len(SEL), int),
                                   np.zeros(len(SEL), int), None)}
    for ten, (fr, rt, rtm, okk) in thu.items():
        p = predict(model, fr, rt, rtm, ego_sel, (1.0,), dev=dev, log_every=0, ok=okk)["lam1"]
        a = CV.copy(); a[co] = p[j]; KQ[ten] = a
        print(f"{ten}: khác lựa chọn có ảnh đúng ở {(np.abs(a - KQ['mo_hinh_lam1']).max((1, 2)) > 1e-3).mean():.1%} cảnh")
TS = None
if TRONG_SO:
    from wmad.predict import dung_trong_so
    if rclone("copyto", f"gdrive:navsim_eval/chon_trong_so/{RUN}/trong_so_chon.json", "/tmp/trong_so_chon.json").returncode == 0:
        TS = json.load(open("/tmp/trong_so_chon.json"))
        print("trọng số của notebook 09:", TS["trong_so"], "|", TS["ket_luan"])
        if (TS["ckpt"], TS["epoch"]) != (CKPT, EPOCH):
            print(f"⚠ notebook 09 dò trên {TS['ckpt']} epoch {TS['epoch']}, ở đây là {CKPT} epoch {EPOCH}: nên chạy lại notebook 09")
        with dung_trong_so(model, TS["trong_so"]) as lam_ts:
            p = predict(model, FR, RT, RTM, np.stack([r["ego"] for r in SEL]), (lam_ts,), dev=dev, log_every=0, ok=OK)[f"lam{lam_ts:g}"]
        a = CV.copy(); a[co] = p[j]; KQ["mo_hinh_ts"] = a
        print(f"mo_hinh_ts: khác mo_hinh_lam1 ở {(np.abs(a - KQ['mo_hinh_lam1']).max((1, 2)) > 1e-3).mean():.1%} cảnh")
    else:
        print("chưa có trong_so_chon.json của", RUN, "→ bỏ mo_hinh_ts (chạy notebook 09 trước nếu muốn)")
QL = None
if LENH:
    from wmad.predict import dung_trong_so
    from wmad import lenh_lai as L
    if rclone("copyto", f"gdrive:navsim_eval/chon_trong_so/{RUN}/quy_tac_lenh/quy_tac_lenh.json", "/tmp/quy_tac_lenh.json").returncode == 0:
        QL = json.load(open("/tmp/quy_tac_lenh.json"))
        print("quy tắc khớp lệnh của notebook 12:", QL["ten"], QL["trong_so"], "| dự phòng mặc định:", QL["du_phong_mac_dinh"])
        print("   ", QL["ket_luan"])
        if (QL["ckpt"], QL["epoch"]) != (CKPT, EPOCH):
            print(f"⚠ notebook 12 dò trên {QL['ckpt']} epoch {QL['epoch']}, ở đây là {CKPT} epoch {EPOCH}: nên chạy lại 09 và 12")
        with dung_trong_so(model, QL["trong_so"]) as lam_l:
            p = predict(model, FR, RT, RTM, np.stack([r["ego"] for r in SEL]), (lam_l,), dev=dev, log_every=0, ok=OK)[f"lam{lam_l:g}"]
        a = CV.copy(); a[co] = p[j]
        if QL["du_phong_mac_dinh"]:      # R1: quỹ đạo không khớp lệnh mà quỹ đạo mặc định (λ = 1) khớp → dùng quỹ đạo mặc định
            m = L.du_phong_mac_dinh(KQ["lenh"], a[:, -1, 1], KQ["mo_hinh_lam1"][:, -1, 1], QL["thang"])
            a[m] = KQ["mo_hinh_lam1"][m]
            print(f"dự phòng mặc định: đổi {m.sum()} cảnh")
        KQ["mo_hinh_lenh"] = a
        if "mo_hinh_ts" in KQ:
            print(f"mo_hinh_lenh: khác mo_hinh_ts ở {(np.abs(a - KQ['mo_hinh_ts']).max((1, 2)) > 1e-3).mean():.1%} cảnh")
    else:
        print("chưa có quy_tac_lenh.json của", RUN, "→ bỏ mo_hinh_lenh (chạy notebook 12 trước nếu muốn)")
print(f"{(~co).sum()} cảnh không có đặc trưng → dùng vận tốc không đổi")
for k, v in KQ.items():
    if k != "token" and v.ndim == 3:
        print(f"  {k:18s}", {kk: round(vv, 2) for kk, vv in l2_report(v, GT).items()})
''')
c.md("## Ô 10. Ghi kết quả lên Drive")
c.code(r'''
os.makedirs(f"{WORK}/out", exist_ok=True)
np.savez_compressed(f"{WORK}/out/du_doan.npz", **KQ)
info = {"run": RUN, "ckpt": CKPT, "epoch": EPOCH, "cams": CAMS, "feat_ver": FEAT_VER, "navsim_ref": NAVSIM_REF, "so_canh": int(len(TOK)),
        "so_token_yaml": len(TOKENS), "canh_khong_dac_trung": int((~co).sum()), "tm05_dung_tam_khung_t": int(N_THAY),
        "phuong_an": [k for k, v in KQ.items() if v.ndim == 3], "trong_so_ts": TS["trong_so"] if TS else None,
        "quy_tac_lenh": {k: QL[k] for k in ("ten", "trong_so", "du_phong_mac_dinh", "thang")} if QL else None}
json.dump(info, open(f"{WORK}/out/thong_tin.json", "w"), ensure_ascii=False, indent=1)
r = rclone("copy", f"{WORK}/out", DST)
print("đã ghi" if r.returncode == 0 else r.stderr[-500:], DST, rclone("lsf", DST).stdout.split())
''')
c.md("## Ô 11. Xem 6 cảnh: người lái (xanh), mô hình λ = 1 (đỏ), vận tốc không đổi (xám)")
c.code(r'''
import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 6, figsize=(18, 4.2))
for ax, i in zip(axs, np.linspace(0, len(TOK) - 1, 6).astype(int)):
    for k, mau in (("van_toc_khong_doi", "#9aa3ad"), ("nguoi_lai", "#1f8a5b"), ("mo_hinh_lam1", "#c0392b")):
        ax.plot(-KQ[k][i, :, 1], KQ[k][i, :, 0], "o-", ms=3, color=mau, label=k)
    ax.set_aspect("equal"); ax.set_title(TOK[i][:8], fontsize=8); ax.grid(alpha=.3)
axs[0].legend(fontsize=7)
plt.show()
''')
c.save("03_du_doan_navtest.ipynb", gpu=True)


# ============================================================================= 04
d = NB()
d.md(rf"""
# 04. Chấm điểm chính thức NAVSIM v1.1 trên navtest (Kaggle, CPU)

Dùng **đúng bộ chấm của navsim** (`navsim.evaluate.pdm_score`: mô phỏng LQR + mô hình xe đạp 40 bước × 0.1 s, PDM Scorer)
để chấm các quỹ đạo do notebook 03 ghi ở `gdrive:navsim_eval/navtest/<RUN>/du_doan.npz`. Kết quả so được với bảng công bố
(TransFuser 84.0, WoTE 88.3, Human 94.8).

| Bước | Làm gì | Thời gian |
|---|---|---|
| Ô 5 | tạo môi trường **Python 3.9** riêng (navsim cần 3.9, Kaggle là 3.13), cài navsim v1.1 + nuplan-devkit v1.2 | 5–10 phút |
| Ô 6 | metadata tập test + bản đồ nuPlan từ Drive | ≈ 5 phút |
| Ô 7 | **chạy thử** trên 3 log: tạo metric cache, chấm thử. Người lái phải ≈ 0.9+, vận tốc không đổi ≈ 0.2 | ≈ 5 phút |
| Ô 8 | metric cache cho cả navtest (chỉ làm 1 lần, lưu lên Drive để lần sau dùng lại) | 1–3 giờ |
| Ô 9–10 | chấm mọi phương án, bảng so sánh với kết quả công bố | 15–30 phút |

Metric cache là phần "đề bài" của từng cảnh (quỹ đạo các xe khác, đường đi, mặt đường, quỹ đạo PDM-Closed để tính EP),
tính một lần rồi dùng lại cho mọi mô hình.

**Chuẩn bị:** Accelerator **None (CPU)**, Internet **On**, secret `RCLONE_CONF`. Chạy notebook 03 trước (có thể chạy song song:
Ô 1–8 ở đây không cần kết quả của 03).
""")
d.md("## Ô 1. Cấu hình")
d.code(rf'''
import os, re, io, sys, json, time, glob, shutil, zipfile, tarfile, subprocess
import numpy as np

REPO = "{REPO}"
RUNS = ["f3_v1"]                  # các lần train đã chạy notebook 03 (gdrive:navsim_eval/navtest/<RUN>/du_doan.npz); đã chấm: "f3_v3", "f0_v1"
SO_VOI = "f0_v1"                  # Ô 12: so từng cảnh với lần train này (đã chấm trước đó, đọc CSV trên Drive); None = bỏ. f3_v3 vs f3_v1: RUNS = ["f3_v3"], SO_VOI = "f3_v1"
NAVSIM_GIT = "{NAVSIM_GIT}"
NAVSIM_REF, NUPLAN_REF = "v1.1", "nuplan-devkit-v1.2"
CHAY_THU = True                   # Ô 7: thử trên 3 log trước khi chạy hết
SRC_RAW = "gdrive:navsim_raw"
EVAL = "gdrive:navsim_eval/navtest"
CACHE_DRIVE = f"{{EVAL}}/metric_cache_{{NAVSIM_REF}}.tar"
RCLONE, CONF = "/tmp/rclone", "/tmp/rclone.conf"
CODE = "/tmp/code"
VENV, NAVSIM_DIR, NUPLAN_DIR = "/tmp/nv39", "/tmp/navsim", "/tmp/nuplan-devkit"
EXP = "/tmp/navsim_exp"                       # metric cache ở {{EXP}}/metric_cache (đường dẫn tuyệt đối ghi trong metadata)
CACHE = f"{{EXP}}/metric_cache"
DATA_ROOT = "/tmp/openscene"
LOGS_DIR = f"{{DATA_ROOT}}/navsim_logs/test"
MAPS_ROOT = "/tmp/maps/nuplan-maps-v1.0"
N_WORKER = os.cpu_count() or 4
os.makedirs(EXP, exist_ok=True)
print("CPU:", N_WORKER, "| chấm:", RUNS)
''')
d.md("## Ô 2. Cài rclone")
d.code(RCLONE_CELL)
d.md(CONF_MD)
d.code(CONF_CELL)
d.md("## Ô 4. Lấy code từ GitHub")
d.code(REPO_CELL + r'''
from prep import meta

def chay(cmd, env=None, cwd=None):
    """Chạy lệnh, in đầu ra theo thời gian thực; lỗi thì dừng."""
    print("$", " ".join(map(str, cmd))[:300], flush=True)
    p = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    duoi = []
    for line in p.stdout:
        duoi = (duoi + [line])[-60:]
        if not line.startswith(("Downloading", "  Downloading", "Resolved", "Prepared", "Installed", "Audited")):
            print(line, end="", flush=True)
    if p.wait() != 0:
        print("".join(duoi))
        raise RuntimeError(f"lệnh lỗi (mã {p.returncode})")
''' + TRICH_META_FN)
d.md("""## Ô 5. Môi trường Python 3.9 cho navsim
navsim v1.1 và nuplan-devkit cần Python 3.9 và các gói bản cũ (numpy 1.23, SQLAlchemy 1.4…). Dùng `uv` tải Python 3.9 riêng
vào `/tmp/nv39`, không đụng tới Python của Kaggle. Bỏ các gói chỉ dùng để train/hiển thị (lightning, tensorboard, notebook…);
torch cài bản CPU. Mã nguồn navsim và nuplan-devkit lấy đúng tag, đưa vào `PYTHONPATH`.""")
d.code(r'''
t = time.time()
chay([sys.executable, "-m", "pip", "install", "-q", "uv"])
UV = shutil.which("uv") or os.path.join(os.path.dirname(sys.executable), "uv")
for url, ref, thu_muc in ((f"{NAVSIM_GIT}.git", NAVSIM_REF, NAVSIM_DIR),
                          ("https://github.com/motional/nuplan-devkit.git", NUPLAN_REF, NUPLAN_DIR)):
    if not os.path.exists(thu_muc):
        chay(["git", "clone", "-q", "--depth", "1", "--branch", ref, url, thu_muc])
chay([UV, "python", "install", "3.9"])
if not os.path.exists(f"{VENV}/bin/python"):
    chay([UV, "venv", "-q", "-p", "3.9", VENV])
PY = f"{VENV}/bin/python"
BO = {"nuplan-devkit", "torch", "torchvision", "pytorch-lightning", "tensorboard", "protobuf", "notebook", "timm",
      "positional-encodings", "guppy3", "selenium"}
req = []
for l in open(f"{NAVSIM_DIR}/requirements.txt").read().splitlines():
    l = l.split("#")[0].strip()
    ten = re.split(r"[=<>@ ;\[]", l)[0].lower() if l else ""
    if not l or ten in BO:
        continue
    req.append("opencv-python-headless==4.9.0.80" if ten == "opencv-python" else l)
req += ["torch==2.0.1+cpu", "pyyaml"]
open("/tmp/nv_req.txt", "w").write("\n".join(req) + "\n")
chay([UV, "pip", "install", "-q", "-p", PY, "-r", "/tmp/nv_req.txt", "--extra-index-url", "https://download.pytorch.org/whl/cpu",
      "--index-strategy", "unsafe-best-match"])
ENV = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "VIRTUAL_ENV", "CONDA"))}
ENV.update(PYTHONPATH=f"{NUPLAN_DIR}:{NAVSIM_DIR}", NUPLAN_MAPS_ROOT=MAPS_ROOT, NUPLAN_MAP_VERSION="nuplan-maps-v1.0",
           OPENSCENE_DATA_ROOT=DATA_ROOT, NAVSIM_EXP_ROOT=EXP, NAVSIM_DEVKIT_ROOT=NAVSIM_DIR, OMP_NUM_THREADS="1",
           MPLBACKEND="Agg")   # Jupyter đặt backend inline, Python 3.9 không có → dùng Agg
chay([PY, "-c", "import sys, numpy, shapely, geopandas; "
      "from navsim.evaluate.pdm_score import pdm_score; "
      "from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor; "
      "from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario; "
      "print('navsim OK | python', sys.version.split()[0], '| numpy', numpy.__version__, '| shapely', shapely.__version__)"], env=ENV)
print(f"môi trường xong trong {(time.time() - t) / 60:.1f} phút")
''')
d.md("""## Ô 6. Metadata tập test + bản đồ nuPlan
Metadata của các log navtest vào `navsim_logs/test/` (đúng cấu trúc navsim). Bản đồ: giải nén `nuplan-maps-v1.1.zip` (≈ 1 GB).""")
d.code(r'''
NAVTEST_YAML = f"{NAVSIM_DIR}/navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml"
sf = meta.parse_scene_filter(open(NAVTEST_YAML).read())
print(f"navtest: {len(sf['tokens'])} token, {len(sf['log_names'])} log")
trich_metadata(f"{SRC_RAW}/logs/openscene_metadata_test.tgz", set(sf["log_names"]), LOGS_DIR)
if not os.path.exists(f"{MAPS_ROOT}/nuplan-maps-v1.0.json"):
    t = time.time()
    assert rclone("copyto", f"{SRC_RAW}/maps/nuplan-maps-v1.1.zip", "/tmp/maps.zip").returncode == 0
    with zipfile.ZipFile("/tmp/maps.zip") as z:
        z.extractall("/tmp/maps")
    os.remove("/tmp/maps.zip")
    print(f"bản đồ: {time.time() - t:.0f} s")
print("bản đồ:", sorted(os.listdir(MAPS_ROOT)))
''')
d.md("""## Ô 7. Chạy thử trên 3 log
Tạo metric cache cho 3 log rồi chấm 2 phương án mốc (nếu đã có `du_doan.npz` của notebook 03).
**Người lái phải ra PDMS ≈ 0.9 trở lên, vận tốc không đổi thấp (≈ 0.2).** Nếu người lái thấp → toạ độ quỹ đạo sai, dừng lại kiểm tra.
Nếu Drive đã có metric cache đầy đủ (Ô 8 đã chạy lần trước) thì bỏ qua ô này.""")
d.code(r'''
SCRIPT = f"{CODE}/navsim_eval"
CO_CACHE_DRIVE = co_tren_drive(CACHE_DRIVE)
print("metric cache trên Drive:", "CÓ" if CO_CACHE_DRIVE else "chưa có")
if CHAY_THU and not CO_CACHE_DRIVE:
    chay([f"{VENV}/bin/python", f"{SCRIPT}/metric_cache.py", "--logs", LOGS_DIR, "--filter", NAVTEST_YAML,
          "--cache", CACHE, "--workers", str(N_WORKER), "--max-logs", "3"], env=ENV)
    r0 = RUNS[0]
    if rclone("copyto", f"{EVAL}/{r0}/du_doan.npz", f"/tmp/pred_{r0}.npz").returncode == 0:
        chay([f"{VENV}/bin/python", f"{SCRIPT}/score.py", "--cache", CACHE, "--pred", f"/tmp/pred_{r0}.npz",
              "--out", "/tmp/ket_qua_thu", "--workers", str(N_WORKER)], env=ENV)
    else:
        print("chưa có du_doan.npz của", r0, "→ chạy notebook 03 trước; vẫn có thể chạy tiếp Ô 8")
''')
d.md("""## Ô 8. Metric cache cho toàn bộ navtest
Có sẵn trên Drive thì tải về; chưa có thì tạo (1–3 giờ trên 4 CPU) rồi đẩy lên Drive để lần sau dùng lại.
Mong đợi: số cảnh xong ≈ 12 146, số lỗi ≈ 0.""")
d.code(r'''
t = time.time()
if CO_CACHE_DRIVE:
    assert rclone("copyto", CACHE_DRIVE, "/tmp/mc.tar").returncode == 0
    chay(["tar", "-xf", "/tmp/mc.tar", "-C", EXP])
    os.remove("/tmp/mc.tar")
else:
    chay([f"{VENV}/bin/python", f"{SCRIPT}/metric_cache.py", "--logs", LOGS_DIR, "--filter", NAVTEST_YAML,
          "--cache", CACHE, "--workers", str(N_WORKER)], env=ENV)
    chay(["tar", "-cf", "/tmp/mc.tar", "-C", EXP, "metric_cache"])
    print(f"tar {os.path.getsize('/tmp/mc.tar') / 1e9:.2f} GB → Drive")
    r = rclone("copyto", "/tmp/mc.tar", CACHE_DRIVE)
    print("đã lưu metric cache lên Drive" if r.returncode == 0 else r.stderr[-500:])
    os.remove("/tmp/mc.tar")
n = len(glob.glob(f"{CACHE}/*/*/*/metric_cache.pkl"))
print(f"metric cache: {n} cảnh, {(time.time() - t) / 60:.1f} phút")
''')
d.md("""## Ô 9. Chấm điểm
Mỗi `RUN`: tải `du_doan.npz`, chấm mọi phương án trong file, ghi CSV (đúng định dạng navsim, dòng cuối `average`) và `tong_hop.json`
lên `gdrive:navsim_eval/navtest/<RUN>/ket_qua/`.""")
d.code(r'''
TONG = {}
for run in RUNS:
    t = time.time()
    assert rclone("copyto", f"{EVAL}/{run}/du_doan.npz", f"/tmp/pred_{run}.npz").returncode == 0, f"chưa có du_doan.npz của {run}"
    out = f"/tmp/ket_qua/{run}"
    chay([f"{VENV}/bin/python", f"{SCRIPT}/score.py", "--cache", CACHE, "--pred", f"/tmp/pred_{run}.npz", "--out", out,
          "--workers", str(N_WORKER)], env=ENV)
    TONG[run] = json.load(open(f"{out}/tong_hop.json"))
    rclone("copy", out, f"{EVAL}/{run}/ket_qua")
    print(f"{run}: {(time.time() - t) / 60:.1f} phút, đã lưu lên Drive")
''')
d.md("""## Ô 10. So sánh với kết quả công bố (navtest, NAVSIM v1)
Số công bố lấy từ bài báo NAVSIM (Constant Velocity, Ego Status MLP, TransFuser, Human) và WoTE.""")
d.code(r'''
CONG_BO = {"Constant Velocity": (68.0, 57.8, 50.0, 100, 19.4, 20.6), "Ego Status MLP": (93.0, 77.3, 83.6, 100, 62.8, 65.6),
           "TransFuser": (97.7, 92.8, 92.8, 100, 79.2, 84.0), "WoTE": (98.5, 96.8, 94.9, 99.9, 81.9, 88.3),
           "Human": (100, 100, 100, 99.9, 87.5, 94.8)}
COT = ["NC", "DAC", "TTC", "C", "EP", "PDMS"]
print(f"{'':34s}" + "".join(f"{c:>7s}" for c in COT) + "   số cảnh  lỗi")
for ten, v in CONG_BO.items():
    print(f"{'[công bố] ' + ten:34s}" + "".join(f"{x:7.1f}" for x in v))
for run, tong in TONG.items():
    for pa, s in tong.items():
        print(f"{run + ' / ' + pa:34s}" + "".join(f"{100 * s[c]:7.1f}" for c in COT) + f"   {s['so_canh']:7d} {s['so_loi']:4d}")
''')
d.md("""## Ô 11. Mô hình có thật sự tốt? Kiểm tra theo 2 cách
**a. Có nhìn ảnh không.** `kiem_tra_anh_canh_khac` (ảnh của cảnh khác) và `kiem_tra_anh_bang_0` (không ảnh) giữ nguyên trạng thái xe,
chỉ thay ảnh. Nếu PDMS gần bằng `mo_hinh_lam1` thì mô hình chủ yếu đoán từ vận tốc/lệnh, không dùng camera.
**b. Theo từng tình huống.** Điểm trung bình cao có thể che một loại cảnh rất kém (vd. phải phanh khi xe trước dừng).""")
d.code(r'''
import csv
COT_CSV = ["no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound", "ego_progress", "score"]
def doc_csv(path, tok):
    r = {row["token"]: [float(row[c]) for c in COT_CSV] for row in csv.DictReader(open(path)) if row["token"] != "average"}
    return np.array([r[t] for t in tok])
def nhom_tinh_huong(pr):
    gt = pr["nguoi_lai"]; v = pr["van_toc_khong_doi"][:, 0, 0] / 0.5; x, y = gt[:, -1, 0], gt[:, -1, 1]
    return {"đang chạy rồi dừng (v > 3 m/s, đi < 8 m)": (v > 3) & (x < 8), "xuất phát (v < 0.5, đi > 4 m)": (v < .5) & (x > 4),
            "chậm (0.5–5 m/s)": (v >= .5) & (v < 5), "vừa (5–10 m/s)": (v >= 5) & (v < 10), "nhanh (> 10 m/s)": v >= 10,
            "đi thẳng (|y| < 1 m)": np.abs(y) < 1, "rẽ nhẹ (1–5 m)": (np.abs(y) >= 1) & (np.abs(y) < 5),
            "rẽ trái gắt (y > 5 m)": y > 5, "rẽ phải gắt (y < −5 m)": y < -5, "TẤT CẢ": np.ones(len(gt), bool)}
for run in RUNS:
    pr = np.load(f"/tmp/pred_{run}.npz", allow_pickle=False)
    tok = pr["token"].tolist()
    PA = {m[:-4]: doc_csv(m, tok) for m in sorted(glob.glob(f"/tmp/ket_qua/{run}/*.csv"))}
    PA = {os.path.basename(k): v for k, v in PA.items()}
    goc = PA["mo_hinh_lam1"][:, 4]
    print(f"== {run}  a. có nhìn ảnh không")
    for k in ("mo_hinh_lam1", "kiem_tra_anh_canh_khac", "kiem_tra_anh_bang_0", "van_toc_khong_doi"):
        if k in PA:
            print(f"   {k:24s} PDMS {PA[k][:, 4].mean() * 100:5.1f}   ({(PA[k][:, 4].mean() - goc.mean()) * 100:+5.1f} so với ảnh đúng)")
    NHOM = nhom_tinh_huong(pr)
    print(f"== {run}  b. theo tình huống (PDMS ×100; NC, DAC, TTC của λ = 1)")
    co_ts = "mo_hinh_ts" in PA
    print(f"   {'tình huống':40s} {'cảnh':>6s} {'người':>6s} {'λ0':>5s} {'λ1':>5s}    NC   DAC   TTC" + ("  dò(09)" if co_ts else ""))
    for ten, m in NHOM.items():
        A1 = PA["mo_hinh_lam1"][m]
        print(f"   {ten:40s} {m.sum():6d} {PA['nguoi_lai'][m, 4].mean() * 100:6.1f} {PA['mo_hinh_lam0'][m, 4].mean() * 100:5.1f} "
              f"{A1[:, 4].mean() * 100:5.1f}  {A1[:, 0].mean() * 100:5.1f} {A1[:, 1].mean() * 100:5.1f} {A1[:, 2].mean() * 100:5.1f}"
              + (f"  {PA['mo_hinh_ts'][m, 4].mean() * 100:6.1f}" if co_ts else ""))
''')
d.md("""## Ô 12. So với lần train trước (`SO_VOI`), từng cảnh một
Cùng 12 146 cảnh nên so **từng cặp**: chênh lệch PDMS và khoảng tin cậy 95 % (bootstrap 2 000 lần). Khoảng nằm hẳn trên 0
thì cải thiện là thật, chứa 0 thì chưa kết luận được. Xem thêm theo tình huống (rẽ phải gắt, nhanh: chỗ 3 cam được kỳ vọng giúp).""")
d.code(r'''
def ci(d, B=2000, seed=0):
    i = np.random.default_rng(seed).integers(0, len(d), (B, len(d)))
    return np.percentile(d[i].mean(1), [2.5, 97.5]) * 100
if SO_VOI:
    os.makedirs(f"/tmp/ket_qua/{SO_VOI}", exist_ok=True)
    for m in ("mo_hinh_lam0", "mo_hinh_lam1"):
        if not os.path.exists(f"/tmp/ket_qua/{SO_VOI}/{m}.csv"):
            assert rclone("copyto", f"{EVAL}/{SO_VOI}/ket_qua/{m}.csv", f"/tmp/ket_qua/{SO_VOI}/{m}.csv").returncode == 0, \
                f"chưa có điểm của {SO_VOI} trên Drive"
    for run in [r for r in RUNS if r != SO_VOI]:
        pr = np.load(f"/tmp/pred_{run}.npz", allow_pickle=False)
        tok = pr["token"].tolist()
        NHOM = nhom_tinh_huong(pr)
        for m in ("mo_hinh_lam1", "mo_hinh_lam0"):
            A = doc_csv(f"/tmp/ket_qua/{run}/{m}.csv", tok)
            B = doc_csv(f"/tmp/ket_qua/{SO_VOI}/{m}.csv", tok)
            d = A[:, 4] - B[:, 4]
            lo, hi = ci(d)
            print(f"== {run} − {SO_VOI}, {m}: PDMS {100 * A[:, 4].mean():.1f} − {100 * B[:, 4].mean():.1f} = {100 * d.mean():+.2f} "
                  f"(95 %: {lo:+.2f} … {hi:+.2f}) | NC {100 * (A[:, 0] - B[:, 0]).mean():+.2f}, DAC {100 * (A[:, 1] - B[:, 1]).mean():+.2f}, "
                  f"TTC {100 * (A[:, 2] - B[:, 2]).mean():+.2f}, EP {100 * (A[:, 3] - B[:, 3]).mean():+.2f}")
            if m == "mo_hinh_lam1":
                print(f"   {'tình huống':40s} {'cảnh':>6s} {SO_VOI:>7s} {run:>7s}   chênh   95 %          DAC chênh")
                for ten, mk in NHOM.items():
                    lo, hi = ci(d[mk])
                    print(f"   {ten:40s} {mk.sum():6d} {100 * B[mk, 4].mean():7.1f} {100 * A[mk, 4].mean():7.1f} "
                          f"{100 * d[mk].mean():+7.2f}  [{lo:+.1f}, {hi:+.1f}]  {100 * (A[mk, 1] - B[mk, 1]).mean():+6.2f}")
''')
d.md("""## Ô 13. Công thức chọn đã dò (notebook 09) có giúp trên navtest không
Chỉ chạy khi `du_doan.npz` có `mo_hinh_ts` (notebook 03 với `TRONG_SO = True`). Cùng mô hình, cùng cảnh, chỉ khác công thức chọn,
nên so **từng cảnh**: `mo_hinh_ts` − `mo_hinh_lam1`. Đây là lần **duy nhất** bộ trọng số gặp navtest (dò trên val của navtrain).
Khoảng tin cậy nằm hẳn trên 0 thì giữ bộ trọng số này làm kết quả chính.""")
d.code(r'''
for run in RUNS:
    if not os.path.exists(f"/tmp/ket_qua/{run}/mo_hinh_ts.csv"):
        print(f"{run}: chưa có mo_hinh_ts (chạy notebook 09, rồi notebook 03 với TRONG_SO = True)")
        continue
    pr = np.load(f"/tmp/pred_{run}.npz", allow_pickle=False)
    tok = pr["token"].tolist()
    A = doc_csv(f"/tmp/ket_qua/{run}/mo_hinh_ts.csv", tok)
    B = doc_csv(f"/tmp/ket_qua/{run}/mo_hinh_lam1.csv", tok)
    d = A[:, 4] - B[:, 4]
    lo, hi = ci(d)
    doi = np.abs(pr["mo_hinh_ts"] - pr["mo_hinh_lam1"]).max((1, 2)) > 1e-3
    print(f"== {run}: đã dò {100 * A[:, 4].mean():.1f} − mặc định {100 * B[:, 4].mean():.1f} = {100 * d.mean():+.2f} (95 %: {lo:+.2f} … {hi:+.2f})")
    print(f"   đổi lựa chọn ở {doi.mean():.1%} cảnh | NC {100 * (A[:, 0] - B[:, 0]).mean():+.2f}, DAC {100 * (A[:, 1] - B[:, 1]).mean():+.2f}, "
          f"TTC {100 * (A[:, 2] - B[:, 2]).mean():+.2f}, EP {100 * (A[:, 3] - B[:, 3]).mean():+.2f}")
    print(f"   cảnh đâm (NC < 1): {(B[:, 0] < 1).sum()} → {(A[:, 0] < 1).sum()} | trong các cảnh đổi: {(d[doi] > 0.01).sum()} tốt hơn, "
          f"{(d[doi] < -0.01).sum()} kém hơn")
    print(f"   {'tình huống':40s} {'cảnh':>6s} {'mặc định':>9s} {'đã dò':>6s}   chênh   95 %             NC chênh")
    for ten, mk in nhom_tinh_huong(pr).items():
        lo, hi = ci(d[mk])
        print(f"   {ten:40s} {mk.sum():6d} {100 * B[mk, 4].mean():9.1f} {100 * A[mk, 4].mean():6.1f} {100 * d[mk].mean():+7.2f}  "
              f"[{lo:+.1f}, {hi:+.1f}]  {100 * (A[mk, 0] - B[mk, 0]).mean():+6.2f}")
''')
d.md("""## Ô 14. Điều kiện khớp lệnh (notebook 12) có giúp trên navtest không
Chỉ chạy khi `du_doan.npz` có `mo_hinh_lenh` (notebook 03 với `LENH = True`). So **từng cảnh** `mo_hinh_lenh` − `mo_hinh_ts`
(cùng mô hình, chỉ khác điều kiện lệnh; với R3 khác cả bộ trọng số) và đếm lại lỗi khi rẽ như notebook 11
(cảnh rẽ gắt có lệnh: lệnh trái/phải và người lái lệch > 5 m về phía đó; bỏ rẽ = mô hình lệch < 2 m về phía lệnh).""")
d.code(r'''
GAT_, THANG_ = 5.0, 2.0
for run in RUNS:
    if not os.path.exists(f"/tmp/ket_qua/{run}/mo_hinh_lenh.csv"):
        print(f"{run}: chưa có mo_hinh_lenh (chạy notebook 12, rồi notebook 03 với LENH = True)")
        continue
    pr = np.load(f"/tmp/pred_{run}.npz", allow_pickle=False)
    tok = pr["token"].tolist()
    goc_ = "mo_hinh_ts" if os.path.exists(f"/tmp/ket_qua/{run}/mo_hinh_ts.csv") else "mo_hinh_lam1"
    A = doc_csv(f"/tmp/ket_qua/{run}/mo_hinh_lenh.csv", tok)
    for m in (goc_, "mo_hinh_lam1"):
        B = doc_csv(f"/tmp/ket_qua/{run}/{m}.csv", tok)
        d = A[:, 4] - B[:, 4]
        lo, hi = ci(d)
        doi = np.abs(pr["mo_hinh_lenh"] - pr[m]).max((1, 2)) > 1e-3
        print(f"== {run}: mo_hinh_lenh {100 * A[:, 4].mean():.2f} − {m} {100 * B[:, 4].mean():.2f} = {100 * d.mean():+.2f} "
              f"(95 %: {lo:+.2f} … {hi:+.2f}) | đổi lựa chọn {doi.mean():.1%} cảnh: {(d[doi] > 0.01).sum()} tốt hơn, "
              f"{(d[doi] < -0.01).sum()} kém hơn | NC {100 * (A[:, 0] - B[:, 0]).mean():+.2f}, DAC {100 * (A[:, 1] - B[:, 1]).mean():+.2f}, "
              f"EP {100 * (A[:, 3] - B[:, 3]).mean():+.2f}")
    if "lenh" in pr.files:
        s_ = np.select([pr["lenh"] == 0, pr["lenh"] == 2], [1.0, -1.0], 0.0)
        re_ = (s_ != 0) & (s_ * pr["nguoi_lai"][:, -1, 1] > GAT_)
        print(f"   {re_.sum()} cảnh rẽ gắt có lệnh:")
        for m in ("mo_hinh_lam1", goc_, "mo_hinh_lenh"):
            dd = s_ * pr[m][:, -1, 1]
            S = doc_csv(f"/tmp/ket_qua/{run}/{m}.csv", tok)
            print(f"   {m:14s} bỏ rẽ {(re_ & (np.abs(dd) < THANG_)).sum():4d} · rẽ ngược {(re_ & (dd <= -THANG_)).sum():4d} · "
                  f"rẽ nhưng ra khỏi đường {(re_ & (dd >= THANG_) & (S[:, 0] > 0) & (S[:, 1] == 0)).sum():4d} · "
                  f"PDMS ở cảnh rẽ gắt {100 * S[re_, 4].mean():5.1f}")
''')
d.save("04_cham_diem_navsim.ipynb", gpu=False)



# ============================================================================= 05
v = NB()
v.md(rf"""
# 05. Video minh hoạ: mô hình lái thế nào trên navtest (Kaggle, CPU)

Dựng video từ kết quả của notebook 03 (quỹ đạo) và 04 (điểm từng cảnh). Mỗi cảnh là một clip ≈ 6 s:
- **trái:** ảnh **thật** camera trước (người lái đã ghi lại, 2 khung/s), dải màu = phần quỹ đạo còn lại chiếu lên mặt đường;
- **phải:** bản đồ nhìn từ trên xuống: mặt đường, vạch qua đường, tim làn, đèn giao thông (đỏ/xanh), xe khác (xanh dương),
  người/xe đạp (hồng), vật cản (xám); **hộp đỏ** = xe theo quỹ đạo mô hình (λ = 1), **khung xanh lá nét đứt** = người lái,
  **khung cam** = mô hình λ = 0 (chỉ ⑦, không có world model ⑥).

Đây là **phát lại 4 s** của từng tình huống với bộ chấm chính thức, không phải mô phỏng vòng kín: xe khác đi đúng như dữ liệu ghi lại.

| Nhóm | Chọn cảnh |
|---|---|
| `tot` | mô hình PDMS ≥ 0.95, ưu tiên cảnh rẽ |
| `world_model_sua` | λ = 0 bị 0 điểm, λ = 1 (có ⑥) ≥ 0.8: ⑥ sửa lựa chọn sai của ⑦ |
| `dung_lai` | xe đang chạy > 3 m/s mà 4 s sau chỉ đi < 8 m (xe trước dừng, đèn đỏ) |
| `va_cham` | mô hình va chạm (NC = 0) trong khi người lái đạt ≥ 0.9 |
| `ra_khoi_duong` | mô hình ra khỏi mặt đường (DAC = 0) trong khi người lái đạt ≥ 0.9 |

Ảnh camera lấy từ các gói `test_camera` gốc trên Drive (≈ 4 GB/gói, đọc thẳng, chỉ giữ vài trăm ảnh F0 cần dùng).
**Chuẩn bị:** Accelerator **None (CPU)**, Internet **On**, secret `RCLONE_CONF`. Khoảng 30–45 phút.
Ra: `/kaggle/working/video/` (tải từ tab Output) và `gdrive:navsim_eval/navtest/<RUN>/video/`.
""")
v.md("## Ô 1. Cấu hình")
v.code(rf'''
import os, re, io, sys, json, time, glob, shutil, zipfile, tarfile, subprocess, csv
import numpy as np

REPO = "{REPO}"
FEAT_VER = "{FEAT_VER}"
RUN = "f0_v1"
SO_CANH_MOI_NHOM = 3
SO_GOI_ANH = 3                    # số gói test_camera (≈ 4 GB mỗi gói) đọc để lấy ảnh; nhiều hơn → chọn cảnh phong phú hơn
FPS = 10
SRC_RAW = "gdrive:navsim_raw"
SRC_FEAT = f"gdrive:navsim_feat/{{FEAT_VER}}"
EVAL = f"gdrive:navsim_eval/navtest/{{RUN}}"
NAVTEST_YAML = ("https://raw.githubusercontent.com/autonomousvision/navsim/v1.1/navsim/planning/script/config/"
                "common/train_test_split/scene_filter/navtest.yaml")
RCLONE, CONF = "/tmp/rclone", "/tmp/rclone.conf"
CODE = "/tmp/code"
WORK = "/tmp/video"
META_DIR = f"{{WORK}}/meta"
ANH = f"{{WORK}}/anh"
MAPS_ROOT = "/tmp/maps/nuplan-maps-v1.0"
OUT = "/kaggle/working/video" if os.path.isdir("/kaggle/working") else f"{{WORK}}/out"
N_WORKER = os.cpu_count() or 4
for d in (WORK, ANH, OUT):
    os.makedirs(d, exist_ok=True)
print("CPU:", N_WORKER, "| ffmpeg:", shutil.which("ffmpeg") or "không có (dùng OpenCV)", "| ra:", OUT)
''')
v.md("## Ô 2. Cài rclone")
v.code(RCLONE_CELL)
v.md(CONF_MD)
v.code(CONF_CELL)
v.md("## Ô 4. Lấy code từ GitHub")
v.code(REPO_CELL + r'''
from prep import build, meta
from prep import scene_viz as V
''' + TRICH_META_FN)
v.md("""## Ô 5. Kết quả của notebook 03, 04 + metadata navtest""")
v.code(r'''
for f in ("du_doan.npz", "ket_qua/nguoi_lai.csv", "ket_qua/mo_hinh_lam0.csv", "ket_qua/mo_hinh_lam1.csv"):
    assert rclone("copyto", f"{EVAL}/{f}", f"{WORK}/{f}").returncode == 0, f"thiếu {EVAL}/{f}: chạy notebook 03 và 04 trước"
PR = np.load(f"{WORK}/du_doan.npz", allow_pickle=False)
TOK = PR["token"].tolist()
COT = ["no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound", "ego_progress", "score"]
def doc_csv(path):
    r = {row["token"]: [float(row[c]) for c in COT] for row in csv.DictReader(open(path)) if row["token"] != "average"}
    return np.array([r[t] for t in TOK])
DIEM = {m: doc_csv(f"{WORK}/ket_qua/{m}.csv") for m in ("nguoi_lai", "mo_hinh_lam0", "mo_hinh_lam1")}
print(len(TOK), "cảnh | PDMS λ1 =", round(DIEM["mo_hinh_lam1"][:, 4].mean() * 100, 1))

txt = subprocess.run(["curl", "-fsSL", NAVTEST_YAML], text=True, capture_output=True, check=True).stdout
sf = meta.parse_scene_filter(txt)
PKL = trich_metadata(f"{SRC_RAW}/logs/openscene_metadata_test.tgz", set(sf["log_names"]), META_DIR)
REC, ERR = build.collect_scenes(PKL, set(TOK), workers=N_WORKER)
R = {r["token"]: r for r in REC}
print(len(REC), "cảnh có metadata")
''')
v.md("""## Ô 6. Chọn cảnh
Mỗi log nằm trọn trong một gói ảnh. Chọn `SO_GOI_ANH` gói có nhiều cảnh ứng viên nhất cho cả 5 nhóm, rồi chọn cảnh trong các gói đó.""")
v.code(r'''
done = rclone("lsf", "-R", "--files-only", "--include", "done.json", SRC_FEAT).stdout.split()
GOI = sorted(p.rsplit("/", 1)[0] for p in done if p.startswith("test_camera/"))
rclone("copy", SRC_FEAT, "/tmp/feat_txt", "--include", "test_camera/*/CAM_F0.txt", "--transfers", "16")
AVAIL = build.read_avail({g: f"/tmp/feat_txt/{g}/CAM_F0.txt" for g in GOI if os.path.exists(f"/tmp/feat_txt/{g}/CAM_F0.txt")})
goi_cua = np.array([AVAIL.get(R[t]["keys"]["CAM_F0"][0], ("",))[0] if t in R else "" for t in TOK])

H, M0, M1 = DIEM["nguoi_lai"], DIEM["mo_hinh_lam0"], DIEM["mo_hinh_lam1"]
gt = PR["nguoi_lai"]; v0 = PR["van_toc_khong_doi"][:, 0, 0] / 0.5
NHOM = {
    "tot": ((M1[:, 4] >= 0.95) & (np.abs(gt[:, -1, 1]) > 3), "Mô hình lái tốt (PDMS ≥ 0.95) trong cảnh rẽ"),
    "world_model_sua": ((M0[:, 4] == 0) & (M1[:, 4] >= 0.8), "World model ⑥ sửa lựa chọn sai của ⑦ (λ = 0: 0 điểm → λ = 1: tốt)"),
    "dung_lai": ((v0 > 3) & (gt[:, -1, 0] < 8), "Xe đang chạy phải dừng lại (xe phía trước dừng / đèn đỏ)"),
    "va_cham": ((M1[:, 0] == 0) & (H[:, 4] >= 0.9), "LỖI: mô hình va chạm (NC = 0), người lái thì không"),
    "ra_khoi_duong": ((M1[:, 1] == 0) & (H[:, 4] >= 0.9), "LỖI: mô hình ra khỏi mặt đường (DAC = 0)"),
}
for k, (m, _) in NHOM.items():
    print(f"  {k:16s} {m.sum():5d} cảnh ứng viên")
# chọn gói tham lam: mỗi gói thêm vào làm tăng nhiều nhất số cảnh dùng được (tối đa SO_CANH_MOI_NHOM mỗi nhóm)
chon = []
def gia_tri(gs):
    return sum(min(SO_CANH_MOI_NHOM, int((m & np.isin(goi_cua, gs)).sum())) for m, _ in NHOM.values())
for _ in range(SO_GOI_ANH):
    g = max((g for g in GOI if g not in chon), key=lambda g: gia_tri(chon + [g]))
    chon.append(g)
print("gói ảnh:", [g.split("_")[-1] for g in chon], "| dùng được", gia_tri(chon), "/", SO_CANH_MOI_NHOM * len(NHOM), "cảnh")
rng = np.random.default_rng(0)
CANH, da_chon = [], set()
for k, (m, mo_ta) in NHOM.items():
    idx = [i for i in np.flatnonzero(m & np.isin(goi_cua, chon)) if TOK[i] not in da_chon]
    for i in rng.permutation(idx)[:SO_CANH_MOI_NHOM]:
        CANH.append((k, mo_ta, int(i))); da_chon.add(TOK[i])
print(len(CANH), "cảnh:", [(k, TOK[i][:8]) for k, _, i in CANH])
''')
v.md("""## Ô 7. Lấy ảnh camera trước của các cảnh đã chọn
Đọc thẳng từng gói `.tgz` trên Drive, chỉ giữ ảnh CAM_F0 của khung t … t + 4 s (9 ảnh mỗi cảnh). Mỗi gói ≈ 4 GB, vài phút.""")
v.code(r'''
FR = {}
for log in sorted({R[TOK[i]]["log"] for _, _, i in CANH}):
    frames = meta.load_pickle(f"{META_DIR}/{log}.pkl")
    for _, _, i in CANH:
        if R[TOK[i]]["log"] == log:
            FR[TOK[i]] = V.scene_frames(frames, TOK[i])
can = {}
for t, fl in FR.items():
    if fl is None:
        continue
    for f in fl[meta.CUR:meta.CUR + 9]:
        can[f"{f['log_name']}/{os.path.basename(f['cams']['CAM_F0']['data_path'])[:-4]}"] = t
can_goi = {g: {k for k, t in can.items() if goi_cua[TOK.index(t)] == g} for g in chon}
for g in chon:
    can_g = can_goi[g]
    if not can_g:
        continue
    t0, n = time.time(), 0
    unz = ["pigz", "-dc"] if shutil.which("pigz") else ["gzip", "-dc"]
    p1 = subprocess.Popen([RCLONE, "--config", CONF, "cat", f"{SRC_RAW}/{g}.tgz", "--buffer-size", "64M"], stdout=subprocess.PIPE)
    p2 = subprocess.Popen(unz, stdin=p1.stdout, stdout=subprocess.PIPE, bufsize=1 << 20)
    p1.stdout.close()
    with tarfile.open(fileobj=p2.stdout, mode="r|") as tf:
        for m in tf:
            parts = m.name.split("/")
            if m.isfile() and len(parts) >= 3 and parts[-2] == "CAM_F0" and f"{parts[-3]}/{parts[-1][:-4]}" in can_g:
                os.makedirs(f"{ANH}/{parts[-3]}", exist_ok=True)
                with open(f"{ANH}/{parts[-3]}/{parts[-1]}", "wb") as f:
                    shutil.copyfileobj(tf.extractfile(m), f)
                n += 1
                if n == len(can_g):
                    break
    p2.kill(); p1.kill(); p2.wait(); p1.wait()
    print(f"{g.split('/')[-1]}: {n}/{len(can_g)} ảnh, {time.time() - t0:.0f} s", flush=True)
''')
v.md("""## Ô 8. Bản đồ nuPlan""")
v.code(r'''
if not os.path.exists(f"{MAPS_ROOT}/nuplan-maps-v1.0.json"):
    assert rclone("copyto", f"{SRC_RAW}/maps/nuplan-maps-v1.1.zip", "/tmp/maps.zip").returncode == 0
    with zipfile.ZipFile("/tmp/maps.zip") as z:
        z.extractall("/tmp/maps")
    os.remove("/tmp/maps.zip")
MAPS = V.MapLayers(MAPS_ROOT, {fl[meta.CUR]["map_location"] for fl in FR.values()})
''')
v.md("""## Ô 9. Dựng video
Mỗi cảnh: 1 s đứng yên ở t → 4 s chạy (10 khung/s) → 1 s đứng yên ở t + 4 s. Video tổng hợp có thẻ tiêu đề trước mỗi nhóm.""")
v.code(r'''
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

def diem(m, i):
    nc, dac, ttc, ep, s = DIEM[m][i]
    return f"PDMS {s:.2f} (NC {nc:g}, DAC {dac:g}, TTC {ttc:g}, EP {ep:.2f})"

def the_tieu_de(chu, size):
    fig = plt.figure(figsize=(size[1] / 100, size[0] / 100), dpi=100)
    fig.text(0.5, 0.5, chu, ha="center", va="center", fontsize=20, wrap=True)
    a = V.fig_to_rgb(fig); plt.close(fig)
    return a

LENH = ["rẽ trái", "đi thẳng", "rẽ phải", "không rõ"]
tong = V.Mp4Writer(f"{OUT}/tong_hop_{RUN}.mp4", FPS)
nhom_truoc, t0 = None, time.time()
for so, (k, mo_ta, i) in enumerate(CANH):
    tok, fl = TOK[i], FR[TOK[i]]
    if fl is None:
        print("bỏ", tok, "(không đủ 14 khung)"); continue
    anh = {}
    for f in fl[meta.CUR:meta.CUR + 9]:
        p = f"{ANH}/{f['log_name']}/{os.path.basename(f['cams']['CAM_F0']['data_path'])}"
        if os.path.exists(p):
            anh[f"{f['log_name']}/{os.path.basename(p)[:-4]}"] = np.asarray(Image.open(p).convert("RGB"))
    trajs = {"người lái": (PR["nguoi_lai"][i], V.MAU["nguoi_lai"], "vien")}
    if k == "world_model_sua":
        trajs["mô hình λ = 0 (chỉ ⑦)"] = (PR["mo_hinh_lam0"][i], V.MAU["lam0"], "vien")
    trajs["mô hình λ = 1 (⑦ + ⑥)"] = (PR["mo_hinh_lam1"][i], V.MAU["mo_hinh"], "dac")
    diem_hien = {"mô hình λ = 1": diem("mo_hinh_lam1", i), "người lái": diem("nguoi_lai", i)}
    if k == "world_model_sua":
        diem_hien["λ = 0"] = diem("mo_hinh_lam0", i)
    lenh = LENH[int(np.argmax(R[tok]["ego"][4:8]))]
    tieu_de = f"[{k}] {mo_ta}\ncảnh {tok} · {fl[meta.CUR]['map_location']} · v = {v0[i]:.1f} m/s · lệnh: {lenh}"
    geoms = MAPS.local(fl[meta.CUR]["map_location"], meta.pose_se2(fl[meta.CUR]))
    khung = V.render_scene(fl, tok, trajs, diem_hien, anh, geoms, fps=FPS, title=tieu_de)
    V.write_video(khung, f"{OUT}/{so:02d}_{k}_{tok}.mp4", FPS)
    Image.fromarray(khung[int(FPS * 1.0) + 15]).save(f"{OUT}/{so:02d}_{k}_{tok}.png")
    if k != nhom_truoc:
        the = the_tieu_de(mo_ta, khung[0].shape)
        for _ in range(int(FPS * 2)):
            tong.add(the)
        nhom_truoc = k
    for f in khung:
        tong.add(f)
    print(f"  {so + 1}/{len(CANH)} {k:16s} {tok} | ảnh {len(anh)}/9 | {time.time() - t0:.0f} s", flush=True)
tong.close()
print("xong:", sorted(os.listdir(OUT))[:5], "…", f"{sum(os.path.getsize(f'{OUT}/{f}') for f in os.listdir(OUT)) / 1e6:.1f} MB")
''')
v.md("## Ô 10. Xem và lưu lên Drive")
v.code(r'''
from IPython.display import Video, Image as IImage, display
r = rclone("copy", OUT, f"{EVAL}/video")
print("đã lưu lên Drive:" if r.returncode == 0 else r.stderr[-300:], f"{EVAL}/video")
for p in sorted(glob.glob(f"{OUT}/*.png"))[:: max(1, SO_CANH_MOI_NHOM)]:
    print(os.path.basename(p)); display(IImage(p, width=1100))
display(Video(f"{OUT}/tong_hop_{RUN}.mp4", embed=True, width=1100))
''')
v.save("05_video_minh_hoa.ipynb", gpu=False)

# ============================================================================= 06
NAVSIM_V2_COMMIT = "0a380a9063d7162ec93d0f51e9990ebac585f720"   # navsim main 2025-10-27 (v2.2)
CHAY_FN = r'''
def chay(cmd, env=None, cwd=None):
    """Chạy lệnh, in đầu ra theo thời gian thực; lỗi thì dừng."""
    print("$", " ".join(map(str, cmd))[:300], flush=True)
    p = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    duoi = []
    for line in p.stdout:
        duoi = (duoi + [line])[-60:]
        if not line.startswith(("Downloading", "  Downloading", "Resolved", "Prepared", "Installed", "Audited")):
            print(line, end="", flush=True)
    if p.wait() != 0:
        print("".join(duoi))
        raise RuntimeError(f"lệnh lỗi (mã {p.returncode})")
'''
e = NB()
e.md(rf"""
# 06. Chấm NAVSIM v2 (EPDMS hai giai đoạn): bộ warmup (Kaggle, GPU T4)

NAVSIM v1 (notebook 04) chỉ hỏi: từ **cảnh thật**, quỹ đạo 4 s mô hình chọn có an toàn không. NAVSIM v2 hỏi thêm:
**sau khi xe đã đi theo quỹ đạo đó, mô hình có lái tiếp được không?**

| | Cảnh | Ảnh camera | Quỹ đạo |
|---|---|---|---|
| **Giai đoạn 1** | cảnh thật của tập test | ảnh thật | mô hình chọn 1 quỹ đạo 4 s |
| **Giai đoạn 2** | các điểm xuất phát lệch quanh chỗ xe tới sau 4 s | **ảnh dựng nhân tạo** (3D Gaussian Splatting) | mô hình chọn tiếp |

Điểm giai đoạn 2 lấy trung bình có trọng số: điểm xuất phát càng gần chỗ quỹ đạo giai đoạn 1 thực sự tới thì càng nặng.
Xe khác **phản ứng** theo xe mình (mô hình IDM). Chỉ số EPDMS = NC · DAC · DDC · TLC · (5 TTC + 5 EP + 2 LK + 2 HC + 2 EC) / 16:

| Viết tắt | Nghĩa | | Viết tắt | Nghĩa |
|---|---|---|---|---|
| NC | không va chạm (lỗi của mình) | | EP | tiến độ |
| DAC | ở trong mặt đường | | TTC | đủ khoảng cách thời gian tới xe khác |
| DDC | đi đúng chiều | | LK | giữ làn |
| TLC | không vượt đèn đỏ | | HC | êm (gia tốc, giật) |
| | | | EC | êm giữa 2 lần quyết định (giai đoạn 1 → 2) |

Bộ **warmup_two_stage** (1.16 GB, HuggingFace OpenDriveLab/OpenScene) nhỏ: dùng để **kiểm tra quy trình chạy đúng**
trước khi chấm bộ lớn `navhard_two_stage` (≈ 38 GB ảnh). Kết quả để báo cáo là navhard.

Luồng: metadata + ảnh → `navsim_eval/v2_dump.py` (đầu vào mô hình, đúng SceneLoader của navsim)
→ đặc trưng DINOv3 (cảnh thật: lấy sẵn trên Drive; cảnh tổng hợp: mã hoá lại bằng `prep/dino.py`, giống hệt lúc train)
→ mô hình → `navsim_eval/v2_score.py` (gọi `run_pdm_score_from_submission.py` chính thức của navsim).

**Chuẩn bị:** Accelerator **GPU T4**, Internet **On**, secret `RCLONE_CONF` và `HF_TOKEN` (token đã dùng ở notebook mã hoá,
có quyền tải `facebook/dinov3-vits16plus-pretrain-lvd1689m`). Khoảng 25–40 phút.
Ra: `gdrive:navsim_eval/<SPLIT>/<RUN>/` (đầu vào, dự đoán, CSV điểm của navsim, `tong_hop.json`).
""")
e.md("## Ô 1. Cấu hình")
e.code(rf'''
import os, re, io, sys, json, time, glob, shutil, zipfile, tarfile, subprocess
import numpy as np

REPO = "{REPO}"
FEAT_VER = "{FEAT_VER}"
RUN = "f3_v1"                     # 1 cam: "f0_v1" (cam đọc từ checkpoint)
CKPT = "best.pt"
LAMS = [0.0, 1.0, 2.0]
TRONG_SO = True                   # thêm phương án mo_hinh_ts: công thức chọn đã dò ở notebook 09 (bỏ qua nếu chưa chạy 09)
SPLIT = "warmup_two_stage"        # sau này: "navhard_two_stage" (cần tải ≈ 38 GB ảnh, notebook riêng)
KIEM_TRA_MA_HOA = True            # mã hoá lại vài ảnh cảnh thật, so với đặc trưng đã lưu (phải gần như trùng)
NAVSIM_GIT = "{NAVSIM_GIT}"
NAVSIM_COMMIT = "{NAVSIM_V2_COMMIT}"   # navsim v2.2
NUPLAN_REF = "nuplan-devkit-v1.2"
HF_URL = f"https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/navsim-v2/navsim_v2.2_{{SPLIT}}.tar.gz"
SRC_RAW = "gdrive:navsim_raw"
SRC_FEAT = f"gdrive:navsim_feat/{{FEAT_VER}}"
DST = f"gdrive:navsim_eval/{{SPLIT}}/{{RUN}}"
RCLONE, CONF = "/tmp/rclone", "/tmp/rclone.conf"
CODE = "/tmp/code"
VENV, NAVSIM_DIR, NUPLAN_DIR = "/tmp/nv39_v2", "/tmp/navsim_v2", "/tmp/nuplan-devkit"
DATA_ROOT = "/tmp/openscene"                       # giống cấu trúc navsim: navsim_logs/test, <SPLIT>/...
SPLIT_DIR = f"{{DATA_ROOT}}/{{SPLIT}}"
LOGS_DIR = f"{{DATA_ROOT}}/navsim_logs/test"
EXP = "/tmp/navsim_exp_v2"
CACHE = f"{{EXP}}/metric_cache_{{SPLIT}}"
MAPS_ROOT = "/tmp/maps/nuplan-maps-v1.0"
WORK = "/tmp/v2"
N_WORKER = os.cpu_count() or 4
for p in (WORK, EXP, DATA_ROOT):
    os.makedirs(p, exist_ok=True)

# kiểm tra secret ngay từ đầu (chỉ xem có hay không, không in giá trị)
from kaggle_secrets import UserSecretsClient
_thieu = []
for _ten in ("RCLONE_CONF", "HF_TOKEN"):
    try:
        if not UserSecretsClient().get_secret(_ten):
            _thieu.append(_ten)
    except Exception:
        _thieu.append(_ten)
if _thieu:
    raise RuntimeError(f"chưa gắn secret {{_thieu}} vào notebook này: Add-ons → Secrets → bật (hoặc tạo) rồi chạy lại Ô 1")
print("CPU:", N_WORKER, "| split:", SPLIT, "| mô hình:", RUN, CKPT, "| ghi vào:", DST, "| secret: đủ")
''')
e.md("## Ô 2. Cài rclone")
e.code(RCLONE_CELL)
e.md(CONF_MD)
e.code(CONF_CELL)
e.md("## Ô 4. Lấy code từ GitHub")
e.code(REPO_CELL + r'''
import torch
from prep import build, meta, dino
from wmad.predict import load_checkpoint, predict, constant_velocity, l2_report
print("torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "KHÔNG CÓ")
assert torch.cuda.is_available(), "Chưa bật GPU: Settings → Accelerator → GPU T4"
''' + CHAY_FN + TRICH_META_FN)
e.md("""## Ô 5. Môi trường Python 3.9 cho navsim v2.2
Giống notebook 04 nhưng mã navsim lấy đúng commit v2.2 (có chấm hai giai đoạn, xe khác phản ứng, EPDMS).
Mong đợi dòng cuối: `navsim v2 OK`.""")
e.code(r'''
t = time.time()
chay([sys.executable, "-m", "pip", "install", "-q", "uv"])
UV = shutil.which("uv") or os.path.join(os.path.dirname(sys.executable), "uv")
if not os.path.exists(NAVSIM_DIR):
    chay(["git", "clone", "-q", "--filter=blob:none", f"{NAVSIM_GIT}.git", NAVSIM_DIR])
    chay(["git", "-C", NAVSIM_DIR, "checkout", "-q", NAVSIM_COMMIT])
if not os.path.exists(NUPLAN_DIR):
    chay(["git", "clone", "-q", "--depth", "1", "--branch", NUPLAN_REF, "https://github.com/motional/nuplan-devkit.git", NUPLAN_DIR])
chay([UV, "python", "install", "3.9"])
if not os.path.exists(f"{VENV}/bin/python"):
    chay([UV, "venv", "-q", "-p", "3.9", VENV])
PY = f"{VENV}/bin/python"
BO = {"nuplan-devkit", "torch", "torchvision", "pytorch-lightning", "tensorboard", "protobuf", "notebook", "timm",
      "positional-encodings", "guppy3", "selenium"}
req = []
for l in open(f"{NAVSIM_DIR}/requirements.txt").read().splitlines():
    l = l.split("#")[0].strip()
    ten = re.split(r"[=<>@ ;\[]", l)[0].lower() if l else ""
    if not l or ten in BO:
        continue
    req.append("opencv-python-headless==4.9.0.80" if ten == "opencv-python" else l)
req += ["torch==2.0.1+cpu", "pyyaml"]
open("/tmp/nv2_req.txt", "w").write("\n".join(req) + "\n")
chay([UV, "pip", "install", "-q", "-p", PY, "-r", "/tmp/nv2_req.txt", "--extra-index-url", "https://download.pytorch.org/whl/cpu",
      "--index-strategy", "unsafe-best-match"])
ENV = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "VIRTUAL_ENV", "CONDA"))}
ENV.update(PYTHONPATH=f"{NUPLAN_DIR}:{NAVSIM_DIR}", NUPLAN_MAPS_ROOT=MAPS_ROOT, NUPLAN_MAP_VERSION="nuplan-maps-v1.0",
           OPENSCENE_DATA_ROOT=DATA_ROOT, NAVSIM_EXP_ROOT=EXP, NAVSIM_DEVKIT_ROOT=NAVSIM_DIR, OMP_NUM_THREADS="1",
           MPLBACKEND="Agg", HYDRA_FULL_ERROR="1")
chay([PY, "-c", "import sys, numpy; "
      "from navsim.evaluate.pdm_score import pdm_score; "
      "from navsim.planning.simulation.planner.pdm_planner.scoring.scene_aggregator import SceneAggregator; "
      "from navsim.traffic_agents_policies.navsim_IDM_traffic_agents import NavsimIDMTrafficAgents; "
      "print('navsim v2 OK | python', sys.version.split()[0], '| numpy', numpy.__version__)"], env=ENV)
print(f"môi trường xong trong {(time.time() - t) / 60:.1f} phút")
''')
e.md("""## Ô 6. Dữ liệu: gói warmup (HuggingFace) + metadata tập test + bản đồ
- Gói `navsim_v2.2_<SPLIT>.tar.gz`: cảnh tổng hợp (`synthetic_scene_pickles`), ảnh dựng của chúng (`sensor_blobs`).
- Giai đoạn 1 dùng cảnh **thật** của tập test: metadata các log cần lấy từ `navsim_raw/logs/openscene_metadata_test.tgz`.
Mong đợi: vài trăm file pickle cảnh tổng hợp, đủ số log.""")
e.code(r'''
t = time.time()
if not os.path.exists(f"{SPLIT_DIR}/synthetic_scene_pickles"):
    chay(["curl", "-fL", "--retry", "5", "-sS", "-o", "/tmp/v2.tar.gz", HF_URL])
    print(f"tải {os.path.getsize('/tmp/v2.tar.gz') / 1e9:.2f} GB trong {time.time() - t:.0f} s")
    chay(["tar", "-xzf", "/tmp/v2.tar.gz", "-C", DATA_ROOT])
    os.remove("/tmp/v2.tar.gz")
print(sorted(os.listdir(SPLIT_DIR)))
print("cảnh tổng hợp:", len(os.listdir(f"{SPLIT_DIR}/synthetic_scene_pickles")),
      "| ảnh CAM_F0:", len(glob.glob(f"{SPLIT_DIR}/sensor_blobs/*/CAM_F0/*")))

FILTER = f"{NAVSIM_DIR}/navsim/planning/script/config/common/train_test_split/scene_filter/{SPLIT}.yaml"
sf = meta.parse_scene_filter(open(FILTER).read())
print(f"{SPLIT}: {len(sf['tokens'])} cảnh thật (giai đoạn 1), {len(sf['log_names'])} log")
trich_metadata(f"{SRC_RAW}/logs/openscene_metadata_test.tgz", set(sf["log_names"]), LOGS_DIR)
if not os.path.exists(f"{MAPS_ROOT}/nuplan-maps-v1.0.json"):
    assert rclone("copyto", f"{SRC_RAW}/maps/nuplan-maps-v1.1.zip", "/tmp/maps.zip").returncode == 0
    with zipfile.ZipFile("/tmp/maps.zip") as z:
        z.extractall("/tmp/maps")
    os.remove("/tmp/maps.zip")
print("bản đồ:", sorted(os.listdir(MAPS_ROOT)), f"| {time.time() - t:.0f} s")
''')
e.md("""## Ô 7. Đầu vào mô hình cho từng cảnh (đúng SceneLoader của navsim)
Mỗi cảnh: trạng thái xe [20] (vận tốc, gia tốc, lệnh lái, 4 vị trí quá khứ) + đường dẫn ảnh CAM_F0, L0, R0 lúc t và t − 0.5 s.
Cảnh tổng hợp chỉ có 4 khung quá khứ nên **không có quỹ đạo người lái**.
Mong đợi: `ảnh tổng hợp thiếu: t 0, t − 0.5 0`.""")
e.code(r'''
chay([PY, f"{CODE}/navsim_eval/v2_dump.py", "--filter", FILTER, "--logs", LOGS_DIR, "--sensors", f"{SPLIT_DIR}/sensor_blobs",
      "--syn-scenes", f"{SPLIT_DIR}/synthetic_scene_pickles", "--out", f"{WORK}/dau_vao.npz"], env=ENV)
DV = dict(np.load(f"{WORK}/dau_vao.npz"))
TOK, STAGE, EGO = DV["token"], DV["stage"], DV["ego"]
for s in (1, 2):
    m = STAGE == s
    v = np.hypot(EGO[m, 0], EGO[m, 1])
    print(f"giai đoạn {s}: {m.sum()} cảnh | tốc độ trung bình {v.mean():.1f} m/s | lệnh lái (trái/thẳng/phải/?) "
          f"{EGO[m, 4:8].sum(0).astype(int).tolist()}")
i = int(np.nonzero(STAGE == 2)[0][0])
print("ví dụ cảnh tổng hợp:", TOK[i], DV["anh_t"][i], "| vị trí quá khứ:", np.round(EGO[i, 8:].reshape(4, 3), 2).tolist())
''')
e.md("""## Ô 8. Metric cache (script chính thức của navsim)
Cho cả cảnh thật và cảnh tổng hợp: bản đồ quanh xe, xe khác, đèn… để bộ chấm dùng. Mong đợi: số file = số cảnh ở Ô 7.""")
e.code(r'''
t = time.time()
if not os.path.exists(f"{CACHE}/metadata"):
    chay([PY, f"{NAVSIM_DIR}/navsim/planning/script/run_metric_caching.py", f"train_test_split={SPLIT}",
          f"metric_cache_path={CACHE}", f"navsim_log_path={LOGS_DIR}",
          f"synthetic_scenes_path={SPLIT_DIR}/synthetic_scene_pickles", f"synthetic_sensor_path={SPLIT_DIR}/sensor_blobs",
          "worker=single_machine_thread_pool", "worker.use_process_pool=true", f"worker.max_workers={N_WORKER}"], env=ENV)
n = len(glob.glob(f"{CACHE}/**/metric_cache.pkl", recursive=True))
print(f"metric cache: {n} cảnh (cần {len(TOK)}), {(time.time() - t) / 60:.1f} phút")
''')
e.md("""## Ô 9. Đặc trưng cảnh thật (giai đoạn 1): lấy sẵn trên Drive
Đọc từ checkpoint mô hình dùng cam nào. Ảnh tập test đã được notebook mã hoá chạy DINOv3 cho đủ 8 cam
(`navsim_feat/…/test_camera`): chỉ tải các gói chứa khung cần.""")
e.code(r'''
t = time.time()
import torch
assert rclone("copyto", f"gdrive:navsim_ckpt/{RUN}/{CKPT}", "/tmp/ckpt.pt").returncode == 0, "không tải được checkpoint"
CAMS = list(torch.load("/tmp/ckpt.pt", map_location="cpu", weights_only=False)["cfg"]["cams"])
print(f"{RUN}/{CKPT} dùng cam: {CAMS}")
def khoa(p):            # "<log>/CAM_xx/<mã>.jpg" → "<log>/<mã>" (khoá của file CAM_xx.txt)
    return f"{p.split('/')[0]}/{os.path.basename(p).rsplit('.', 1)[0]}" if p else ""
def duong(c, w):        # cột đường dẫn ảnh của cam c, w = "t" hoặc "tm"
    return DV[f"anh_{w}_{c}"]
m1 = STAGE == 1
done = rclone("lsf", "-R", "--files-only", "--include", "done.json", SRC_FEAT).stdout.split()
GOI = sorted(p.rsplit("/", 1)[0] for p in done if p.startswith("test_camera/"))
inc = sum([["--include", f"test_camera/*/{c}.txt"] for c in CAMS], [])
rclone("copy", SRC_FEAT, "/tmp/feat_txt", *inc, "--transfers", "16")
AVAIL, K1, F1, OK1 = {}, {}, {}, {}
for c in CAMS:
    AVAIL[c] = build.read_avail({g: f"/tmp/feat_txt/{g}/{c}.txt" for g in GOI if os.path.exists(f"/tmp/feat_txt/{g}/{c}.txt")})
    K1[c] = sorted({khoa(p) for p in np.r_[duong(c, "t")[m1], duong(c, "tm")[m1]] if p})
    F1[c] = np.zeros((len(K1[c]), 64, 384), np.float16)
    OK1[c] = np.zeros(len(K1[c]), np.uint8)
    plan = build.plan_fill(K1[c], AVAIL[c])
    for g, (src, dst) in sorted(plan.items()):
        assert rclone("copyto", f"{SRC_FEAT}/{g}/{c}.npy", "/tmp/goi.npy").returncode == 0, g
        build.fill_from_archive(F1[c], OK1[c], "/tmp/goi.npy", src, dst)
        os.remove("/tmp/goi.npy")
    print(f"{c}: {int(OK1[c].sum())}/{len(K1[c])} khung cảnh thật có đặc trưng, từ {len(plan)} gói")
print(f"{time.time() - t:.0f} s")
assert OK1["CAM_F0"].all(), "thiếu đặc trưng F0 của một số khung cảnh thật"
''')
e.md("""## Ô 10. Mã hoá ảnh cảnh tổng hợp (giai đoạn 2) bằng DINOv3
`prep/dino.py` lặp lại đúng các bước của notebook mã hoá (giải mã 1/2, cắt 60 px trên/dưới, 512 × 256, ViT-S+/16, gộp 8 × 8).
`KIEM_TRA_MA_HOA`: mã hoá lại ≤ 16 ảnh **cảnh thật** (đọc thẳng gói `test_camera` gốc trên Drive, dừng khi đủ) và so với
đặc trưng đã lưu. **Mong đợi cosine ≥ 0.99**; thấp hơn nghĩa là cách mã hoá lệch với lúc train → dừng lại kiểm tra.""")
e.code(r'''
from kaggle_secrets import UserSecretsClient
import importlib.metadata as im_meta
from multiprocessing import Pool
v = tuple(int(x) for x in re.findall(r"\d+", im_meta.version("transformers"))[:2])
if v < (4, 56):  # DINOv3 có trong transformers từ 4.56
    chay([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.56"])
    print("đã nâng transformers; nếu ô này báo lỗi import thì Restart kernel rồi chạy lại từ Ô 1")
hf_tok = UserSecretsClient().get_secret("HF_TOKEN")
ENC = dino.DinoEncoder(hf_token=hf_tok)
del hf_tok

def doc_anh(p):
    with open(p, "rb") as f:
        return dino.giai_ma_anh(f.read())

def ma_hoa_files(paths, batch=64):
    out = np.zeros((len(paths), 64, 384), np.float16)
    with Pool(N_WORKER) as pool:
        for s in range(0, len(paths), batch):
            out[s:s + batch] = ENC(np.stack(pool.map(doc_anh, paths[s:s + batch])))
    return out

t = time.time()
m2 = STAGE == 2
P2, F2 = {}, {}
for c in CAMS:
    P2[c] = sorted({p for p in np.r_[duong(c, "t")[m2], duong(c, "tm")[m2]]
                    if p and os.path.exists(f"{SPLIT_DIR}/sensor_blobs/{p}")})
    F2[c] = ma_hoa_files([f"{SPLIT_DIR}/sensor_blobs/{p}" for p in P2[c]])
    print(f"{c}: mã hoá {len(P2[c])} ảnh tổng hợp | NaN: {bool(np.isnan(F2[c].astype(np.float32)).any())}")
print(f"{time.time() - t:.0f} s")

if KIEM_TRA_MA_HOA:
    t = time.time()
    g0 = AVAIL["CAM_F0"][K1["CAM_F0"][0]][0]
    can = {k for k in K1["CAM_F0"] if AVAIL["CAM_F0"][k][0] == g0}
    can = set(sorted(can)[:16])
    os.makedirs("/tmp/anh_that", exist_ok=True)
    unz = ["pigz", "-dc"] if shutil.which("pigz") else ["gzip", "-dc"]
    p1 = subprocess.Popen([RCLONE, "--config", CONF, "cat", f"{SRC_RAW}/{g0}.tgz", "--buffer-size", "64M"], stdout=subprocess.PIPE)
    p2 = subprocess.Popen(unz, stdin=p1.stdout, stdout=subprocess.PIPE, bufsize=1 << 20)
    p1.stdout.close()
    lay = {}
    with tarfile.open(fileobj=p2.stdout, mode="r|") as tf:
        for mm in tf:
            parts = mm.name.split("/")
            if mm.isfile() and len(parts) >= 3 and parts[-2] == "CAM_F0" and f"{parts[-3]}/{parts[-1][:-4]}" in can:
                k = f"{parts[-3]}/{parts[-1][:-4]}"
                lay[k] = f"/tmp/anh_that/{parts[-1]}"
                with open(lay[k], "wb") as f:
                    shutil.copyfileobj(tf.extractfile(mm), f)
                if len(lay) == len(can):
                    break
    p2.kill(); p1.kill(); p2.wait(); p1.wait()
    ks = sorted(lay)
    moi = ma_hoa_files([lay[k] for k in ks])
    cu = F1["CAM_F0"][[K1["CAM_F0"].index(k) for k in ks]]
    cos = dino.cosine_rows(moi, cu)
    print(f"kiểm tra mã hoá: {len(ks)} ảnh thật từ {g0.split('/')[-1]}, cosine với đặc trưng đã lưu = {cos:.4f} "
          f"({time.time() - t:.0f} s)")
    assert cos > 0.98, "mã hoá lại KHÔNG khớp đặc trưng lúc train: dừng lại kiểm tra prep/dino.py"
''')
e.md("""## Ô 11. Chạy mô hình cho mọi cảnh
Giống notebook 03: ⑦ chấm 256 quỹ đạo → top-16 → ⑥ chấm lại → `Final = Score₇ + λ·log ŝ`.
In L2 so với người lái cho giai đoạn 1 (chỉ để kiểm tra; giai đoạn 2 không có người lái).""")
e.code(r'''
# bảng khung chung cho mọi cam: hàng i = cảnh i lúc t, hàng N + i = cảnh i lúc t − 0.5 s (thiếu → dùng tạm lúc t)
N = len(TOK)
FR = {c: np.zeros((2 * N, 64, 384), np.float16) for c in CAMS}
OK = {c: np.zeros(2 * N, np.uint8) for c in CAMS}
for c in CAMS:
    h1 = {k: i for i, k in enumerate(K1[c])}
    h2 = {p: i for i, p in enumerate(P2[c])}
    for w, off in (("t", 0), ("tm", N)):
        for i, (p, s) in enumerate(zip(duong(c, w), STAGE)):
            if s == 1 and h1.get(khoa(p), -1) >= 0 and OK1[c][h1[khoa(p)]]:
                FR[c][off + i], OK[c][off + i] = F1[c][h1[khoa(p)]], 1
            elif s == 2 and p in h2:
                FR[c][off + i], OK[c][off + i] = F2[c][h2[p]], 1
    thieu_tm = OK[c][N:] == 0
    FR[c][N:][thieu_tm], OK[c][N:][thieu_tm] = FR[c][:N][thieu_tm], OK[c][:N][thieu_tm]
    print(f"{c}: thiếu ảnh t {int((OK[c][:N] == 0).sum())} cảnh, thiếu t − 0.5 s (đã dùng tạm ảnh t) {int(thieu_tm.sum())} cảnh")
assert OK["CAM_F0"][:N].all(), "có cảnh thiếu ảnh F0 lúc t"
RT, RTM = np.arange(N), N + np.arange(N)

dev = torch.device("cuda")
model, cfg, EPOCH = load_checkpoint("/tmp/ckpt.pt", dev)
print(f"{RUN}/{CKPT}: epoch {EPOCH}, cam {cfg.cams}")
P = predict(model, FR, RT, RTM, EGO, LAMS, dev=dev, log_every=0, ok=OK)
KQ = {"token": TOK, "stage": STAGE, "van_toc_khong_doi": constant_velocity(EGO)}
for l in LAMS:
    KQ[f"mo_hinh_lam{l:g}"] = P[f"lam{l:g}"]
if TRONG_SO:
    from wmad.predict import dung_trong_so
    if rclone("copyto", f"gdrive:navsim_eval/chon_trong_so/{RUN}/trong_so_chon.json", "/tmp/trong_so_chon.json").returncode == 0:
        TS = json.load(open("/tmp/trong_so_chon.json"))
        print("trọng số của notebook 09:", TS["trong_so"], "|", TS["ket_luan"])
        with dung_trong_so(model, TS["trong_so"]) as lam_ts:
            KQ["mo_hinh_ts"] = predict(model, FR, RT, RTM, EGO, (lam_ts,), dev=dev, log_every=0, ok=OK)[f"lam{lam_ts:g}"]
    else:
        print("chưa có trong_so_chon.json của", RUN, "→ bỏ mo_hinh_ts")
GT = DV["nguoi_lai"]
for k in [k for k in KQ if k not in ("token", "stage")]:
    print(f"  {k:18s} L2 giai đoạn 1:", {kk: round(vv, 2) for kk, vv in l2_report(KQ[k][m1], GT[m1]).items()})
d12 = np.abs(KQ["mo_hinh_lam1"] - KQ["mo_hinh_lam0"]).max((1, 2)) > 1e-3
print(f"world model ⑥ đổi lựa chọn ở {d12[m1].mean():.0%} cảnh thật, {d12[m2].mean():.0%} cảnh tổng hợp")
np.savez_compressed(f"{WORK}/du_doan_v2.npz", **KQ)
''')
e.md("""## Ô 12. Chấm EPDMS (script chính thức của navsim)
Mỗi phương án: đóng gói thành file submission rồi chạy `run_pdm_score_from_submission.py`. Vài phút mỗi phương án.
Mong đợi: không có `Failed to calculate pseudo closed-loop weights` và số cảnh lỗi = 0.""")
e.code(r'''
t = time.time()
OUT = f"{WORK}/ket_qua"
chay([PY, f"{CODE}/navsim_eval/v2_score.py", "--navsim", NAVSIM_DIR, "--split", SPLIT, "--cache", CACHE,
      "--pred", f"{WORK}/du_doan_v2.npz", "--out", OUT], env=ENV)
TONG = json.load(open(f"{OUT}/tong_hop.json"))
print(f"chấm xong trong {(time.time() - t) / 60:.1f} phút")
''')
e.md("""## Ô 13. Bảng kết quả + lưu lên Drive
Cách đọc:
- **EPDMS** là điểm chính (gộp 2 giai đoạn theo cách của navsim). Thang 0–1, ở đây nhân 100.
- So **giai đoạn 1 với giai đoạn 2**: tụt mạnh ở giai đoạn 2 nghĩa là mô hình kém khi bắt đầu từ vị trí lệch
  hoặc khi nhìn ảnh dựng nhân tạo.
- So **λ = 0 với λ = 1, 2**: phần đóng góp của world model ⑥.
- Warmup chỉ vài trăm cảnh nên dao động lớn: dùng để kiểm tra quy trình, chưa dùng để kết luận.""")
e.code(r'''
COT = ["NC", "DAC", "DDC", "TLC", "EP", "TTC", "LK", "HC", "EC"]
print(f"{'':20s}{'EPDMS':>7s}{'GĐ 1':>7s}{'GĐ 2':>7s}   cảnh  lỗi")
for m, r in TONG.items():
    print(f"{m:20s}{100 * r['EPDMS']:7.1f}{100 * r['stage_one']:7.1f}{100 * r['stage_two']:7.1f} {r['so_canh']:6d} {r['so_loi']:4d}")
for g, ten in (("stage_one", "giai đoạn 1 (cảnh thật)"), ("stage_two", "giai đoạn 2 (cảnh tổng hợp)")):
    print(f"\n{ten}")
    print(f"{'':20s}" + "".join(f"{c:>7s}" for c in COT))
    for m, r in TONG.items():
        print(f"{m:20s}" + "".join(f"{100 * r[f'{c}_{g}']:7.1f}" if f"{c}_{g}" in r else f"{'—':>7s}" for c in COT))

info = {"run": RUN, "ckpt": CKPT, "epoch": EPOCH, "cams": CAMS, "split": SPLIT, "navsim_commit": NAVSIM_COMMIT, "feat_ver": FEAT_VER,
        "so_canh_giai_doan_1": int(m1.sum()), "so_canh_giai_doan_2": int(m2.sum()),
        "cosine_kiem_tra_ma_hoa": float(cos) if KIEM_TRA_MA_HOA else None}
json.dump(info, open(f"{OUT}/thong_tin.json", "w"), ensure_ascii=False, indent=1)
for f in ("dau_vao.npz", "du_doan_v2.npz"):
    shutil.copy(f"{WORK}/{f}", f"{OUT}/{f}")
r = rclone("copy", OUT, DST, "--exclude", "navsim_*/**", "--exclude", "submission_*.pkl")
print("đã ghi" if r.returncode == 0 else r.stderr[-500:], DST, rclone("lsf", DST).stdout.split())
''')
e.save("06_navsim_v2_warmup.ipynb", gpu=True)

# ============================================================================= 07
g = NB()
g.md(rf"""
# 07. Minh hoạ v1 và v2: video + hình (Kaggle, CPU)

Câu cần minh hoạ: **mô hình lái tốt ở cảnh thật bình thường (NAVSIM v1, giai đoạn 1 của v2), nhưng tụt mạnh khi
navsim đặt xe ở vị trí lệch khỏi đường đi chuẩn (giai đoạn 2 của v2)**. Notebook này không chấm lại gì: chỉ đọc kết quả
đã có của notebook 04 (v1) và 06 (v2), rồi vẽ.

| Ra | Nội dung |
|---|---|
| `tong_quan.png` | điểm trung bình, tỉ lệ cảnh 0 điểm, từng tiêu chí: navtest v1 / v2 GĐ1 / v2 GĐ2 |
| `theo_lech_nguoi.png`, `theo_lech_lan.png` | điểm GĐ2 theo **độ lệch** của điểm xuất phát (so với người lái thật / tim làn) |
| `canh_goc/*.png` | từng cảnh gốc nhìn từ trên xuống: chỗ người lái tới sau 4 s, quỹ đạo GĐ1 của mô hình, các điểm xuất phát GĐ2 tô màu theo điểm |
| `v2_<cảnh>.mp4` | một cảnh gốc: GĐ1 (ảnh thật) → hình các điểm xuất phát → vài cảnh GĐ2 (ảnh dựng nhân tạo) |
| `tong_hop_v1_v2.mp4` | phần 1: clip "lái tốt" của notebook 05 (v1) · phần 2: các cảnh trên |
| `do_lech.csv` | mỗi cảnh GĐ2: độ lệch, vận tốc, điểm của mô hình λ = 1, λ = 0 và vận tốc không đổi |

**Đọc kết quả cho đúng:** GĐ2 khác GĐ1 ở 3 chỗ cùng lúc: (1) xe bị đặt lệch, (2) ảnh là **ảnh dựng nhân tạo**,
(3) tình huống là 4 s sau (thường sát giao lộ hơn). Hình theo độ lệch cho biết riêng phần (1) giải thích được bao nhiêu.
Xe khác trong hình GĐ2 đứng yên (cảnh tổng hợp không có tương lai ghi sẵn); khi chấm, navsim cho chúng phản ứng theo IDM.

**Chuẩn bị:** Accelerator **None (CPU)**, Internet **On**, secret `RCLONE_CONF`. Đã chạy notebook 04, 05, 06. Khoảng 30–40 phút
(tải lại gói warmup 1.16 GB từ HuggingFace, đọc 2 gói ảnh `test_camera` ≈ 4 GB mỗi gói trên Drive).
Ra: `/kaggle/working/minh_hoa/` và `gdrive:navsim_eval/<SPLIT>/<RUN>/minh_hoa/`.
""")
g.md("## Ô 1. Cấu hình")
g.code(rf'''
import os, re, io, sys, json, time, glob, shutil, zipfile, tarfile, subprocess, csv
import numpy as np

REPO = "{REPO}"
FEAT_VER = "{FEAT_VER}"
RUN = "f0_v1"
SPLIT = "warmup_two_stage"
SO_GOI_ANH = 2                    # số gói test_camera (≈ 4 GB) đọc để lấy ảnh thật của cảnh gốc
SO_CANH_GOC = 4                   # số cảnh gốc dựng video
SO_XP_MOI_CANH = 4                # số cảnh GĐ2 (điểm xuất phát lệch) mỗi cảnh gốc
NHOM_V1 = ["tot"]                 # clip của notebook 05 đưa vào phần 1 (thêm "world_model_sua" nếu muốn)
FPS = 10
SRC_RAW = "gdrive:navsim_raw"
SRC_FEAT = f"gdrive:navsim_feat/{{FEAT_VER}}"
EVAL_V1 = f"gdrive:navsim_eval/navtest/{{RUN}}"
EVAL_V2 = f"gdrive:navsim_eval/{{SPLIT}}/{{RUN}}"
HF_URL = f"https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/navsim-v2/navsim_v2.2_{{SPLIT}}.tar.gz"
RCLONE, CONF = "/tmp/rclone", "/tmp/rclone.conf"
CODE = "/tmp/code"
WORK = "/tmp/minh_hoa"
DATA_ROOT = "/tmp/openscene"
SPLIT_DIR = f"{{DATA_ROOT}}/{{SPLIT}}"
META_DIR = f"{{WORK}}/meta"
ANH = f"{{WORK}}/anh"
MAPS_ROOT = "/tmp/maps/nuplan-maps-v1.0"
OUT = "/kaggle/working/minh_hoa" if os.path.isdir("/kaggle/working") else f"{{WORK}}/out"
N_WORKER = os.cpu_count() or 4
for d in (WORK, ANH, OUT, f"{{OUT}}/canh_goc", DATA_ROOT):
    os.makedirs(d, exist_ok=True)
print("CPU:", N_WORKER, "| ffmpeg:", shutil.which("ffmpeg") or "không có (dùng OpenCV)", "| ra:", OUT)
''')
g.md("## Ô 2. Cài rclone")
g.code(RCLONE_CELL)
g.md(CONF_MD)
g.code(CONF_CELL)
g.md("## Ô 4. Lấy code từ GitHub")
g.code(REPO_CELL + r'''
from prep import build, meta
from prep import scene_viz as V
from prep import v2_viz as W
''' + TRICH_META_FN)
g.md("""## Ô 5. Kết quả đã có: v1 (notebook 04) và v2 (notebook 06)""")
g.code(r'''
os.makedirs(f"{WORK}/v1", exist_ok=True); os.makedirs(f"{WORK}/v2", exist_ok=True)
for m in ("mo_hinh_lam1", "van_toc_khong_doi"):
    assert rclone("copyto", f"{EVAL_V1}/ket_qua/{m}.csv", f"{WORK}/v1/{m}.csv").returncode == 0, \
        f"thiếu {EVAL_V1}/ket_qua/{m}.csv: chạy notebook 04 trước"
for f in ("mo_hinh_lam1.csv", "mo_hinh_lam0.csv", "van_toc_khong_doi.csv", "du_doan_v2.npz", "dau_vao.npz"):
    assert rclone("copyto", f"{EVAL_V2}/{f}", f"{WORK}/v2/{f}").returncode == 0, f"thiếu {EVAL_V2}/{f}: chạy notebook 06 trước"
V1 = {m: W.doc_v1(f"{WORK}/v1/{m}.csv") for m in ("mo_hinh_lam1", "van_toc_khong_doi")}
V2 = {m: W.doc_v2(f"{WORK}/v2/{m}.csv") for m in ("mo_hinh_lam1", "mo_hinh_lam0", "van_toc_khong_doi")}
G1, G2, TONG = V2["mo_hinh_lam1"]
PR = np.load(f"{WORK}/v2/du_doan_v2.npz", allow_pickle=False)
DV = np.load(f"{WORK}/v2/dau_vao.npz", allow_pickle=False)
IDX = {t: i for i, t in enumerate(PR["token"].tolist())}
IDX_DV = {t: i for i, t in enumerate(DV["token"].tolist())}
print(f"v1 navtest: {len(V1['mo_hinh_lam1'])} cảnh, PDMS λ1 = {100 * W.trung_binh(V1['mo_hinh_lam1']):.1f}")
print(f"v2 {SPLIT}: GĐ1 {len(G1)} cảnh, GĐ2 {len(G2)} cảnh | EPDMS λ1 = {100 * TONG['combined']:.1f} "
      f"(GĐ1 {100 * TONG['stage_one']:.1f}, GĐ2 có trọng số {100 * TONG['stage_two']:.1f}, GĐ2 trung bình đều {100 * W.trung_binh(G2):.1f})")
''')
g.md("""## Ô 6. Dữ liệu: cảnh tổng hợp + ảnh dựng (HuggingFace), metadata tập test, bản đồ
Chỉ giữ file cảnh tổng hợp và ảnh camera trước từ gói warmup.""")
g.code(r'''
t = time.time()
if not os.path.isdir(f"{SPLIT_DIR}/synthetic_scene_pickles"):
    p1 = subprocess.Popen(["curl", "-fL", "--retry", "5", "-sS", HF_URL], stdout=subprocess.PIPE)
    n = 0
    with tarfile.open(fileobj=p1.stdout, mode="r|gz") as tf:
        for m in tf:
            ten = m.name
            if not m.isfile() or ".." in ten or ten.startswith("/"):
                continue
            if "/synthetic_scene_pickles/" in ten or "/CAM_F0/" in ten:
                dich = os.path.join(DATA_ROOT, ten)
                os.makedirs(os.path.dirname(dich), exist_ok=True)
                with open(dich, "wb") as f:
                    shutil.copyfileobj(tf.extractfile(m), f)
                n += 1
    assert p1.wait() == 0, "tải gói warmup lỗi"
    print(f"giữ {n} file trong {time.time() - t:.0f} s")
C = {}
for p in sorted(glob.glob(f"{SPLIT_DIR}/synthetic_scene_pickles/*.pkl")):
    c = W.doc_canh_tong_hop(p)
    if c["token"] in G2:
        C[c["token"]] = c
LOGS = sorted({c["log"] for c in C.values()})
print(len(C), "cảnh GĐ2 có điểm |", len({c["goc"] for c in C.values()}), "cảnh gốc |", len(LOGS), "log")
PKL = trich_metadata(f"{SRC_RAW}/logs/openscene_metadata_test.tgz", set(LOGS), META_DIR)
LOG_FR = {}                       # token khung thật → (danh sách khung của log, chỉ số)
for p in PKL:
    fl = meta.load_pickle(p)
    for i, f in enumerate(fl):
        LOG_FR[f["token"]] = (fl, i)
assert all(c["goc"] in LOG_FR and c["song_sinh"] in LOG_FR for c in C.values()), "thiếu khung thật trong metadata"
if not os.path.exists(f"{MAPS_ROOT}/nuplan-maps-v1.0.json"):
    assert rclone("copyto", f"{SRC_RAW}/maps/nuplan-maps-v1.1.zip", "/tmp/maps.zip").returncode == 0
    with zipfile.ZipFile("/tmp/maps.zip") as z:
        z.extractall("/tmp/maps")
    os.remove("/tmp/maps.zip")
MAPS = V.MapLayers(MAPS_ROOT, {c["map"] for c in C.values()})
print(f"xong trong {time.time() - t:.0f} s")
''')
g.md("""## Ô 7. Độ lệch của từng điểm xuất phát GĐ2
- **lệch so với người lái**: đặt hệ toạ độ ở chỗ người lái thật tới lúc đó (cảnh gốc + 4 s): lệch dọc, lệch ngang, lệch góc.
- **lệch so với tim làn**: khoảng cách tới tim làn gần nhất cùng chiều (bản đồ nuPlan). Cảnh thật GĐ1 in ra để so.""")
g.code(r'''
G2_L0, G2_CV = V2["mo_hinh_lam0"][1], V2["van_toc_khong_doi"][1]
BANG = []
for t, c in C.items():
    fl, ih = LOG_FR[c["song_sinh"]]
    doc, ngang, goc = W.lech_so_voi(meta.pose_se2(fl[ih]), c["pose"])
    ll, gl = W.lech_lan(MAPS.local(c["map"], c["pose"]))
    BANG.append(dict(token=t, canh_goc=c["goc"], lech_doc=doc, lech_ngang=ngang, lech_goc=goc, lech_nguoi=abs(ngang),
                     lech_lan=ll, goc_lan=gl, v=c["v"], mo_hinh=G2[t], lam0=G2_L0[t], cv=G2_CV[t]))
ll1 = []
for o in G1:
    fl, i = LOG_FR[o]
    ll1.append(W.lech_lan(MAPS.local(fl[i]["map_location"], meta.pose_se2(fl[i])))[0])
np.set_printoptions(precision=2, suppress=True)
for k, ten in (("lech_nguoi", "lệch ngang so với người lái (m)"), ("lech_lan", "lệch so với tim làn (m)"),
               ("lech_goc", "lệch góc so với người lái (độ)")):
    x = np.abs([b[k] for b in BANG])
    print(f"{ten:34s} phân vị 25/50/75/95 %:", np.nanpercentile(x, [25, 50, 75, 95]))
print("cảnh thật GĐ1, lệch so với tim làn (m): trung vị", round(float(np.nanmedian(ll1)), 2))
with open(f"{OUT}/do_lech.csv", "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["token", "canh_goc", "lech_doc_m", "lech_ngang_m", "lech_goc_do", "lech_tim_lan_m", "v_m_s",
                 "epdms_lam1", "epdms_lam0", "epdms_van_toc_khong_doi", "NC", "DAC", "DDC", "LK", "TTC", "EP"])
    for b in BANG:
        m = b["mo_hinh"]
        wr.writerow([b["token"], b["canh_goc"], *[round(b[k], 3) for k in ("lech_doc", "lech_ngang", "lech_goc", "lech_lan", "v")],
                     m["score"], b["lam0"]["score"], b["cv"]["score"], *[m[k] for k in ("NC", "DAC", "DDC", "LK", "TTC", "EP")]])
print("đã ghi", f"{OUT}/do_lech.csv")
''')
g.md("""## Ô 8. Hình tổng quan và hình theo độ lệch
Nếu "bị đặt lệch" là nguyên nhân chính thì cột điểm phải **giảm dần** khi độ lệch tăng. Cột ngoài cùng bên trái
(lệch rất ít) cho biết GĐ2 còn kém bao nhiêu **khi gần như không lệch**: phần đó đến từ ảnh dựng nhân tạo và tình huống khó hơn.""")
g.code(r'''
from IPython.display import Image as IImage, display, Video
W.hinh_tong_quan(V1["mo_hinh_lam1"], G1, G2, V1["van_toc_khong_doi"], V2["van_toc_khong_doi"][0], G2_CV, f"{OUT}/tong_quan.png")
W.hinh_theo_do_lech(BANG, f"{OUT}/theo_lech_nguoi.png", "lech_nguoi",
                    "lệch ngang so với vị trí người lái thật lúc đó (m)", bins=(0, 0.3, 0.75, 1.5, 3, 50))
W.hinh_theo_do_lech(BANG, f"{OUT}/theo_lech_lan.png", "lech_lan", "khoảng cách tới tim làn cùng chiều (m)",
                    bins=(0, 0.3, 0.75, 1.5, 3, 50))
for k in ("lech_nguoi", "lech_lan"):
    x = np.array([b[k] for b in BANG]); s = np.array([b["mo_hinh"]["score"] for b in BANG]); ok = ~np.isnan(x)
    it, nhieu = ok & (x < 0.3), ok & (x >= 0.75)
    print(f"{k}: lệch < 0.3 m → EPDMS {100 * s[it].mean():.1f} (n={it.sum()}) | lệch ≥ 0.75 m → {100 * s[nhieu].mean():.1f} "
          f"(n={nhieu.sum()}) | GĐ1 (cảnh thật) {100 * W.trung_binh(G1):.1f}")
for f in ("tong_quan.png", "theo_lech_nguoi.png", "theo_lech_lan.png"):
    display(IImage(f"{OUT}/{f}", width=1100))
''')
g.md("""## Ô 9. Hình từng cảnh gốc (nhìn từ trên xuống lúc t + 4 s)""")
g.code(r'''
GOC = sorted({c["goc"] for c in C.values()})
XP = {o: [t for t, c in C.items() if c["goc"] == o] for o in GOC}
HINH_GOC = {}
for o in GOC:
    fl, i = LOG_FR[o]
    po, ph = meta.pose_se2(fl[i]), meta.pose_se2(fl[i + 8])
    a = fl[i + 8].get("anns") or {}
    hop = [(n, *np.asarray(b, float)[[0, 1, 6, 3, 4]]) for n, b in zip(a.get("gt_names", []), a.get("gt_boxes", []))]
    dn = np.array([meta.pose_se2(f) for f in fl[i:i + 9]])
    dm = meta.to_global(po, np.r_[np.zeros((1, 3)), PR["mo_hinh_lam1"][IDX[o]]])
    s2 = np.mean([G2[t]["score"] for t in XP[o]])
    HINH_GOC[o] = W.hinh_canh_goc(ph, MAPS.local(fl[i]["map_location"], ph), hop, dn, dm,
                                  [(C[t]["pose"], G2[t]["score"]) for t in XP[o]], f"{OUT}/canh_goc/{o}.png",
                                  title=f"cảnh gốc {o} · GĐ1 {G1[o]['score']:.2f} → GĐ2 trung bình {s2:.2f} ({len(XP[o])} điểm xuất phát)")
print(len(HINH_GOC), "hình trong", f"{OUT}/canh_goc/")
''')
g.md("""## Ô 10. Chọn cảnh gốc cho video + lấy ảnh camera thật
Ưu tiên cảnh gốc có **GĐ1 tốt mà GĐ2 kém** (đúng câu cần minh hoạ). Mỗi log nằm trọn trong một gói ảnh `test_camera`,
nên chọn `SO_GOI_ANH` gói có nhiều cảnh như vậy nhất, rồi đọc thẳng gói trên Drive, chỉ giữ ảnh CAM_F0 cần dùng.""")
g.code(r'''
done = rclone("lsf", "-R", "--files-only", "--include", "done.json", SRC_FEAT).stdout.split()
GOI = sorted(p.rsplit("/", 1)[0] for p in done if p.startswith("test_camera/"))
rclone("copy", SRC_FEAT, "/tmp/feat_txt", "--include", "test_camera/*/CAM_F0.txt", "--transfers", "16")
AVAIL = build.read_avail({g: f"/tmp/feat_txt/{g}/CAM_F0.txt" for g in GOI if os.path.exists(f"/tmp/feat_txt/{g}/CAM_F0.txt")})
def goi_cua(o):
    fl, i = LOG_FR[o]
    return AVAIL.get(meta.frame_key(fl[i], "CAM_F0"), ("",))[0]
TUONG_PHAN = {o: G1[o]["score"] - np.mean([G2[t]["score"] for t in XP[o]]) for o in GOC}
theo_goi = {}
for o in GOC:
    theo_goi.setdefault(goi_cua(o), []).append(o)
theo_goi.pop("", None)
chon_goi = sorted(theo_goi, key=lambda g: -sum(sorted((TUONG_PHAN[o] for o in theo_goi[g]), reverse=True)[:SO_CANH_GOC]))[:SO_GOI_ANH]
CHON = sorted((o for g in chon_goi for o in theo_goi[g]), key=lambda o: -TUONG_PHAN[o])[:SO_CANH_GOC]
for o in CHON:
    print(f"  {o} | GĐ1 {G1[o]['score']:.2f} | GĐ2 trung bình {G1[o]['score'] - TUONG_PHAN[o]:.2f} | {goi_cua(o).split('/')[-1]}")

FR14 = {o: V.scene_frames(LOG_FR[o][0], o) for o in CHON}
can = {}
for o, fl in FR14.items():
    for f in fl[meta.CUR:meta.CUR + 9]:
        can[meta.frame_key(f, "CAM_F0")] = goi_cua(o)
for g in chon_goi:
    can_g = {k for k, gg in can.items() if gg == g}
    t0, n = time.time(), 0
    unz = ["pigz", "-dc"] if shutil.which("pigz") else ["gzip", "-dc"]
    p1 = subprocess.Popen([RCLONE, "--config", CONF, "cat", f"{SRC_RAW}/{g}.tgz", "--buffer-size", "64M"], stdout=subprocess.PIPE)
    p2 = subprocess.Popen(unz, stdin=p1.stdout, stdout=subprocess.PIPE, bufsize=1 << 20)
    p1.stdout.close()
    with tarfile.open(fileobj=p2.stdout, mode="r|") as tf:
        for m in tf:
            parts = m.name.split("/")
            if m.isfile() and len(parts) >= 3 and parts[-2] == "CAM_F0" and f"{parts[-3]}/{parts[-1][:-4]}" in can_g:
                os.makedirs(f"{ANH}/{parts[-3]}", exist_ok=True)
                with open(f"{ANH}/{parts[-3]}/{parts[-1]}", "wb") as f:
                    shutil.copyfileobj(tf.extractfile(m), f)
                n += 1
                if n == len(can_g):
                    break
    p2.kill(); p1.kill(); p2.wait(); p1.wait()
    print(f"{g.split('/')[-1]}: {n}/{len(can_g)} ảnh, {time.time() - t0:.0f} s", flush=True)
''')
g.md("""## Ô 11. Dựng video
Mỗi cảnh gốc: thẻ tiêu đề → **GĐ1** (ảnh thật, 6 s) → hình các điểm xuất phát (3 s) → `SO_XP_MOI_CANH` cảnh **GĐ2**
(ảnh dựng nhân tạo, 6 s mỗi cảnh): 2 cảnh điểm thấp nhất, cảnh gần người lái nhất, cảnh lệch ngang nhiều nhất.
Video tổng hợp thêm phần 1 = clip "lái tốt" của notebook 05 (v1, navtest).""")
g.code(r'''
from PIL import Image
LENH = ["rẽ trái", "đi thẳng", "rẽ phải", "không rõ"]
HW = None
tong = V.Mp4Writer(f"{OUT}/tong_hop_v1_v2.mp4", FPS)

def them(writer_list, frames):
    for f in frames:
        if HW is not None and f.shape[:2] != HW:      # mọi khung cùng cỡ (thiếu ảnh camera → bố cục khác)
            f = W.dat_vao_khung(f, HW)
        for w in writer_list:
            w.add(f)

# ---- phần 1: v1 (clip của notebook 05)
v1_clip = [f for f in rclone("lsf", f"{EVAL_V1}/video", "--include", "*.mp4").stdout.split()
           if any(f"_{k}_" in f for k in NHOM_V1)]
if v1_clip:
    import cv2
    for f in v1_clip:
        rclone("copyto", f"{EVAL_V1}/video/{f}", f"{WORK}/v1/{f}")
    khung_v1 = []
    for f in v1_clip:
        cap = cv2.VideoCapture(f"{WORK}/v1/{f}")
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            khung_v1.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        cap.release()
    HW = khung_v1[0].shape[:2]
    them([tong], [W.the_chu("PHẦN 1 · NAVSIM v1 (navtest, cảnh thật)\nlái bình thường: mô hình lái tốt\n"
                            f"PDMS {100 * W.trung_binh(V1['mo_hinh_lam1']):.1f} (người lái 94.5, vận tốc không đổi "
                            f"{100 * W.trung_binh(V1['van_toc_khong_doi']):.1f})", HW)] * (FPS * 3))
    them([tong], khung_v1)
    print("phần 1:", len(v1_clip), "clip notebook 05")
else:
    print("không thấy clip notebook 05 trong", f"{EVAL_V1}/video: bỏ phần 1")

# ---- phần 2: v2
def chon_xp(o):
    ts = XP[o]
    b = {x["token"]: x for x in BANG if x["canh_goc"] == o}
    ds = sorted(ts, key=lambda t: G2[t]["score"])[:2]
    ds += [min(ts, key=lambda t: abs(b[t]["lech_ngang"]) + abs(b[t]["lech_doc"]) / 5)]
    ds += [max(ts, key=lambda t: abs(b[t]["lech_ngang"]))]
    out = []
    for t in ds + sorted(ts, key=lambda t: G2[t]["score"]):
        if t not in out:
            out.append(t)
    return out[:SO_XP_MOI_CANH], b

t0 = time.time()
for so, o in enumerate(CHON):
    fl14 = FR14[o]
    anh = {}
    for f in fl14[meta.CUR:meta.CUR + 9]:
        p = f"{ANH}/{f['log_name']}/{os.path.basename(f['cams']['CAM_F0']['data_path'])}"
        if os.path.exists(p):
            anh[meta.frame_key(f, "CAM_F0")] = np.asarray(Image.open(p).convert("RGB"))
    i = IDX[o]
    lenh = LENH[int(np.argmax(DV["ego"][IDX_DV[o]][4:8]))]
    geoms = MAPS.local(fl14[meta.CUR]["map_location"], meta.pose_se2(fl14[meta.CUR]))
    trajs = {"người lái": (DV["nguoi_lai"][IDX_DV[o]], V.MAU["nguoi_lai"], "vien"),
             "mô hình λ = 1": (PR["mo_hinh_lam1"][i], V.MAU["mo_hinh"], "dac")}
    k1 = V.render_scene(fl14, o, trajs, {"GĐ1 · mô hình λ = 1": W.mo_ta_diem(G1[o])}, anh, geoms, fps=FPS,
                        title=f"GĐ1 · cảnh THẬT {o} · {fl14[meta.CUR]['map_location']} · lệnh: {lenh}")
    HW = HW or k1[0].shape[:2]
    rieng = V.Mp4Writer(f"{OUT}/v2_{so:02d}_{o}.mp4", FPS)
    if so == 0:
        them([tong], [W.the_chu("PHẦN 2 · NAVSIM v2 (warmup)\nGĐ1: cảnh thật → tốt\n"
                                "GĐ2: navsim đặt xe LỆCH quanh chỗ xe tới sau 4 s, ảnh dựng nhân tạo → tụt mạnh\n"
                                f"EPDMS GĐ1 {100 * TONG['stage_one']:.1f} · GĐ2 {100 * TONG['stage_two']:.1f}", HW)] * (FPS * 4))
    them([tong, rieng], [W.the_chu(f"Cảnh gốc {so + 1}/{len(CHON)}: {o}\nGĐ1 {G1[o]['score']:.2f} → "
                                   f"GĐ2 trung bình {np.mean([G2[t]['score'] for t in XP[o]]):.2f} trên {len(XP[o])} điểm xuất phát", HW)] * (FPS * 2))
    them([tong, rieng], k1)
    them([tong, rieng], [W.dat_vao_khung(HINH_GOC[o], HW)] * (FPS * 3))
    Image.fromarray(k1[int(FPS * 1.0) + 15]).save(f"{OUT}/v2_{so:02d}_{o}_gd1.png")
    ds, b = chon_xp(o)
    for j, t in enumerate(ds):
        c = C[t]
        fl, ih = LOG_FR[c["song_sinh"]]
        dn = meta.to_local(c["pose"], np.array([meta.pose_se2(f) for f in fl[ih:ih + 9]]))
        p = f"{SPLIT_DIR}/sensor_blobs/{c['cam']['data_path']}"
        img = np.asarray(Image.open(p).convert("RGB")) if os.path.exists(p) else None
        tr = {"mô hình λ = 1": (PR["mo_hinh_lam1"][IDX[t]], V.MAU["mo_hinh"], "dac")}
        if np.abs(PR["mo_hinh_lam0"][IDX[t]] - PR["mo_hinh_lam1"][IDX[t]]).max() > 1e-3:
            tr["mô hình λ = 0"] = (PR["mo_hinh_lam0"][IDX[t]], V.MAU["lam0"], "vien")
        x = b[t]
        diem = {"GĐ2 · mô hình λ = 1": W.mo_ta_diem(G2[t]),
                "xuất phát lệch so với người lái thật": f"dọc {x['lech_doc']:+.1f} m, ngang {x['lech_ngang']:+.1f} m, "
                f"góc {x['lech_goc']:+.0f}° · cách tim làn {x['lech_lan']:.1f} m · v = {x['v']:.1f} m/s"}
        k2 = W.render_tong_hop(c, tr, diem, img, MAPS.local(c["map"], c["pose"]), dn, fps=FPS,
                               title=f"GĐ2 · cảnh DỰNG NHÂN TẠO {t} ({j + 1}/{len(ds)}) · từ cảnh gốc {o}")
        them([tong, rieng], k2)
        Image.fromarray(k2[int(FPS * 1.0) + 15]).save(f"{OUT}/v2_{so:02d}_{o}_gd2_{j}_{t}.png")
    rieng.close()
    print(f"  {so + 1}/{len(CHON)} {o} | ảnh thật {len(anh)}/9 | {len(ds)} cảnh GĐ2 | {time.time() - t0:.0f} s", flush=True)
tong.close()
print("xong:", f"{sum(os.path.getsize(p) for p in glob.glob(f'{OUT}/**', recursive=True) if os.path.isfile(p)) / 1e6:.1f} MB")
''')
g.md("## Ô 12. Xem và lưu lên Drive")
g.code(r'''
r = rclone("copy", OUT, f"{EVAL_V2}/minh_hoa")
print("đã lưu lên Drive:" if r.returncode == 0 else r.stderr[-300:], f"{EVAL_V2}/minh_hoa")
for p in sorted(glob.glob(f"{OUT}/v2_*_gd*.png"))[:6]:
    print(os.path.basename(p)); display(IImage(p, width=1100))
display(Video(f"{OUT}/tong_hop_v1_v2.mp4", embed=True, width=1100))
''')
g.save("07_minh_hoa_v1_v2.ipynb", gpu=False)


# ============================================================================= 08
h = NB()
h.md(rf"""
# 08. So sánh hai lần train trên cùng cảnh: 1 cam (`f0_v1`) và 3 cam (`f3_v1`) (Kaggle, CPU)

Notebook này **không chấm lại gì**: đọc kết quả đã có của notebook 03 + 04 (NAVSIM v1, navtest) và 06 (NAVSIM v2, warmup)
cho **cả hai** lần train, rồi trả lời 3 câu:

1. **3 cam có thật sự tốt hơn không, tốt hơn ở đâu?** So từng cảnh một (cùng cảnh, cùng bộ chấm), có khoảng tin cậy 95 %.
2. **Lỗi còn lại là loại gì?** Đếm nguyên nhân của các cảnh điểm thấp (va chạm, ra khỏi đường, quá gần, quá chậm,
   giữ làn, vượt đèn đỏ). Mỗi loại lỗi chỉ về một hướng sửa khác nhau (Ô 8).
3. **Nhìn tận mắt:** video dựng lại từng cảnh: **3 ảnh camera** (trái trước, trước, phải trước) có chiếu quỹ đạo,
   **bản đồ nhìn từ trên xuống** có hộp xe chạy theo quỹ đạo của từng mô hình, **bảng điểm** từng tiêu chí.

| Màu | Ý nghĩa |
|---|---|
| **hộp đỏ đặc** | 3 cam (`RUN_B`), λ = 1 |
| **khung tím nét đứt** | 1 cam (`RUN_A`), λ = 1 |
| **khung xanh lá nét đứt** | người lái thật |

| Video | Chọn cảnh |
|---|---|
| `v1_3cam_sua` | navtest: 1 cam ≤ 0.2 điểm, 3 cam ≥ 0.8 (camera bên sửa được lỗi) |
| `v1_3cam_hong` | navtest: 1 cam ≥ 0.8, 3 cam ≤ 0.2 (3 cam làm hỏng) |
| `v1_ca_hai_sai` | navtest: cả hai ≤ 0.2 trong khi người lái ≥ 0.9 (lỗi chưa sửa được) |
| `v2_tot_hon`, `v2_kem_hon` | v2 GĐ2 (xe bị đặt lệch, ảnh dựng nhân tạo): chênh EPDMS lớn nhất mỗi chiều |
| `v2_ca_hai_sai`, `v2_vuot_den_do` | v2 GĐ2: cả hai 0 điểm; 3 cam vượt đèn đỏ (TLC = 0) |

Trong mỗi nhóm v1, cảnh được chọn xoay vòng theo **nguyên nhân lỗi** để thấy đủ loại.
Đây là **phát lại 4 s** với bộ chấm chính thức, không phải mô phỏng vòng kín.

**Chuẩn bị:** Accelerator **None (CPU)**, Internet **On**, secret `RCLONE_CONF`. Đã chạy notebook 03, 04, 06 cho **cả hai** lần train.
Khoảng 40–60 phút (đọc `SO_GOI_ANH` gói ảnh `test_camera` ≈ 4 GB mỗi gói trên Drive, tải gói warmup 1.16 GB từ HuggingFace).
Ra: `/kaggle/working/so_sanh/` (tab Output) và `gdrive:navsim_eval/so_sanh/<RUN_A>_vs_<RUN_B>/`.
""")
h.md("## Ô 1. Cấu hình")
h.code(rf"""
import os, re, io, sys, json, time, glob, shutil, zipfile, tarfile, subprocess, csv
import numpy as np

REPO = "{REPO}"
FEAT_VER = "{FEAT_VER}"
RUN_A, TEN_A = "f0_v1", "1 cam"     # lần train so sánh (cũ)
RUN_B, TEN_B = "f3_v1", "3 cam"     # lần train mới
SPLIT = "warmup_two_stage"
SO_CANH_MOI_NHOM = 3              # v1: số cảnh mỗi nhóm (3 nhóm)
SO_CANH_V2_MOI_NHOM = 2           # v2 GĐ2: số cảnh mỗi nhóm (4 nhóm)
SO_GOI_ANH = 3                    # số gói test_camera (≈ 4 GB) đọc để lấy ảnh thật 3 cam cho v1
FPS = 10
SRC_RAW = "gdrive:navsim_raw"
SRC_FEAT = f"gdrive:navsim_feat/{{FEAT_VER}}"
EVAL_V1 = "gdrive:navsim_eval/navtest"
EVAL_V2 = f"gdrive:navsim_eval/{{SPLIT}}"
DST = f"gdrive:navsim_eval/so_sanh/{{RUN_A}}_vs_{{RUN_B}}"
NAVTEST_YAML = ("https://raw.githubusercontent.com/autonomousvision/navsim/v1.1/navsim/planning/script/config/"
                "common/train_test_split/scene_filter/navtest.yaml")
HF_URL = f"https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/navsim-v2/navsim_v2.2_{{SPLIT}}.tar.gz"
RCLONE, CONF = "/tmp/rclone", "/tmp/rclone.conf"
CODE = "/tmp/code"
WORK = "/tmp/so_sanh"
DATA_ROOT = "/tmp/openscene"
SPLIT_DIR = f"{{DATA_ROOT}}/{{SPLIT}}"
META_DIR = f"{{WORK}}/meta"
ANH = f"{{WORK}}/anh"
MAPS_ROOT = "/tmp/maps/nuplan-maps-v1.0"
OUT = "/kaggle/working/so_sanh" if os.path.isdir("/kaggle/working") else f"{{WORK}}/out"
N_WORKER = os.cpu_count() or 4
for d in (WORK, ANH, OUT, DATA_ROOT):
    os.makedirs(d, exist_ok=True)
print("CPU:", N_WORKER, "| so sánh:", RUN_A, "→", RUN_B, "| ffmpeg:", shutil.which("ffmpeg") or "không có (dùng OpenCV)", "| ra:", OUT)
""")
h.md("## Ô 2. Cài rclone")
h.code(RCLONE_CELL)
h.md(CONF_MD)
h.code(CONF_CELL)
h.md("## Ô 4. Lấy code từ GitHub")
h.code(REPO_CELL + r"""
from prep import build, meta
from prep import scene_viz as V
from prep import v2_viz as W
from prep import compare_viz as S
from IPython.display import Image as IImage, Video, display
""" + TRICH_META_FN)
h.md("""## Ô 5. Kết quả NAVSIM v1 (navtest) của hai lần train
Cần `du_doan.npz` (notebook 03) và `ket_qua/*.csv` (notebook 04) của cả `RUN_A` và `RUN_B`. Ghép theo token cảnh.""")
h.code(r"""
for run in (RUN_A, RUN_B):
    for f in ("du_doan.npz", "ket_qua/nguoi_lai.csv", "ket_qua/mo_hinh_lam1.csv"):
        assert rclone("copyto", f"{EVAL_V1}/{run}/{f}", f"{WORK}/v1/{run}/{f}").returncode == 0, \
            f"thiếu {EVAL_V1}/{run}/{f}: chạy notebook 03 rồi 04 cho {run}"
PA = np.load(f"{WORK}/v1/{RUN_A}/du_doan.npz", allow_pickle=False)
PB = np.load(f"{WORK}/v1/{RUN_B}/du_doan.npz", allow_pickle=False)
IA = {t: i for i, t in enumerate(PA["token"].tolist())}
IB = {t: i for i, t in enumerate(PB["token"].tolist())}
DA = W.doc_v1(f"{WORK}/v1/{RUN_A}/ket_qua/mo_hinh_lam1.csv")
DB = W.doc_v1(f"{WORK}/v1/{RUN_B}/ket_qua/mo_hinh_lam1.csv")
DH = W.doc_v1(f"{WORK}/v1/{RUN_B}/ket_qua/nguoi_lai.csv")
TOK = [t for t in PB["token"].tolist() if t in IA and t in DA and t in DB and t in DH]
COT = ["NC", "DAC", "TTC", "EP", "score"]
mang = lambda D: np.array([[D[t].get(c, np.nan) for c in COT] for t in TOK])
A, B, H = mang(DA), mang(DB), mang(DH)
ia, ib = [IA[t] for t in TOK], [IB[t] for t in TOK]
TRAJ_A, TRAJ_B = PA["mo_hinh_lam1"][ia], PB["mo_hinh_lam1"][ib]
GT = PB["nguoi_lai"][ib]
V0 = PB["van_toc_khong_doi"][ib][:, 0, 0] / 0.5
print(f"{len(TOK)} cảnh chung | PDMS λ1: {TEN_A} {100 * A[:, 4].mean():.1f} · {TEN_B} {100 * B[:, 4].mean():.1f} · "
      f"người lái {100 * H[:, 4].mean():.1f}")
""")
h.md("""## Ô 6. v1: 3 cam tốt hơn ở đâu, lỗi nào được sửa
- **Chênh từng cảnh** theo tình huống, khoảng tin cậy 95 % (bootstrap 2 000 lần). Khoảng nằm hẳn trên 0 → cải thiện thật.
- **Chuyển trạng thái:** số cảnh 1 cam xấu (≤ 0.2) → 3 cam tốt (≥ 0.8) và ngược lại.
- **Nguyên nhân** của các cảnh điểm thấp (< 0.5), xếp theo ưu tiên: va chạm → ra khỏi đường → quá gần → quá chậm.""")
h.code(r"""
X, Y = GT[:, -1, 0], GT[:, -1, 1]
NHOM = {"đang chạy rồi dừng (v > 3 m/s, đi < 8 m)": (V0 > 3) & (X < 8), "xuất phát (v < 0.5, đi > 4 m)": (V0 < .5) & (X > 4),
        "chậm (0.5–5 m/s)": (V0 >= .5) & (V0 < 5), "vừa (5–10 m/s)": (V0 >= 5) & (V0 < 10), "nhanh (> 10 m/s)": V0 >= 10,
        "đi thẳng (|y| < 1 m)": np.abs(Y) < 1, "rẽ nhẹ (1–5 m)": (np.abs(Y) >= 1) & (np.abs(Y) < 5),
        "rẽ trái gắt (y > 5 m)": Y > 5, "rẽ phải gắt (y < −5 m)": Y < -5, "TẤT CẢ": np.ones(len(TOK), bool)}
D = B[:, 4] - A[:, 4]
print(f"{'tình huống':40s} {'cảnh':>6s} {TEN_A:>7s} {TEN_B:>7s}   chênh   95 %            NC     DAC     TTC      EP")
for ten, m in NHOM.items():
    lo, hi = S.ci(D[m])
    dd = (B[m] - A[m]).mean(0) * 100
    print(f"{ten:40s} {m.sum():6d} {100 * A[m, 4].mean():7.1f} {100 * B[m, 4].mean():7.1f} {100 * D[m].mean():+7.2f}  "
          f"[{100 * lo:+.1f}, {100 * hi:+.1f}]  {dd[0]:+6.2f}  {dd[1]:+6.2f}  {dd[2]:+6.2f}  {dd[3]:+6.2f}")
xau = lambda M: M[:, 4] <= 0.2
tot = lambda M: M[:, 4] >= 0.8
print(f"\n{TEN_A} xấu → {TEN_B} tốt: {(xau(A) & tot(B)).sum()} cảnh | {TEN_A} tốt → {TEN_B} xấu: {(tot(A) & xau(B)).sum()} cảnh | "
      f"cả hai xấu (người lái ≥ 0.9): {(xau(A) & xau(B) & (H[:, 4] >= 0.9)).sum()} cảnh")
NN_A, NN_B = S.nguyen_nhan_v1(A), S.nguyen_nhan_v1(B)
print(f"\nnguyên nhân các cảnh PDMS < 0.5:   {TEN_A:>8s} {TEN_B:>8s}")
for i, ten in enumerate(S.NGUYEN_NHAN_V1):
    a, b = ((A[:, 4] < .5) & (NN_A == i)).sum(), ((B[:, 4] < .5) & (NN_B == i)).sum()
    print(f"   {ten:30s} {a:8d} {b:8d}  ({b - a:+d})")
S.hinh_so_sanh_v1(NHOM, D, A, B, TEN_A, TEN_B, f"{OUT}/so_sanh_v1.png")
display(IImage(f"{OUT}/so_sanh_v1.png", width=1200))
""")
h.md("""## Ô 7. v2 (warmup): GĐ1 cảnh thật và GĐ2 xe bị đặt lệch
GĐ1 chỉ có vài chục cảnh nên dao động lớn; GĐ2 (vài trăm cảnh tổng hợp) đáng tin hơn. So từng cảnh GĐ2 (trung bình đều,
không trọng số) với khoảng tin cậy, và tỉ lệ cảnh bị 0 ở từng tiêu chí.""")
h.code(r"""
for run in (RUN_A, RUN_B):
    for f in ("mo_hinh_lam1.csv", "du_doan_v2.npz") + (("dau_vao.npz",) if run == RUN_B else ()):
        assert rclone("copyto", f"{EVAL_V2}/{run}/{f}", f"{WORK}/v2/{run}/{f}").returncode == 0, \
            f"thiếu {EVAL_V2}/{run}/{f}: chạy notebook 06 cho {run}"
G1A, G2A, TA = W.doc_v2(f"{WORK}/v2/{RUN_A}/mo_hinh_lam1.csv")
G1B, G2B, TB = W.doc_v2(f"{WORK}/v2/{RUN_B}/mo_hinh_lam1.csv")
P2A = np.load(f"{WORK}/v2/{RUN_A}/du_doan_v2.npz", allow_pickle=False)
P2B = np.load(f"{WORK}/v2/{RUN_B}/du_doan_v2.npz", allow_pickle=False)
I2A = {t: i for i, t in enumerate(P2A["token"].tolist())}
I2B = {t: i for i, t in enumerate(P2B["token"].tolist())}
print(f"{'':12s} {'EPDMS':>7s} {'GĐ1':>7s} {'GĐ2':>7s}")
for ten, T in ((TEN_A, TA), (TEN_B, TB)):
    print(f"{ten:12s} {100 * T['combined']:7.1f} {100 * T['stage_one']:7.1f} {100 * T['stage_two']:7.1f}")
COT2 = ["NC", "DAC", "DDC", "TLC", "LK", "TTC", "EP", "score"]
for g, GA, GB in (("GĐ1", G1A, G1B), ("GĐ2", G2A, G2B)):
    tk = sorted(set(GA) & set(GB))
    d = np.array([GB[t]["score"] - GA[t]["score"] for t in tk])
    lo, hi = S.ci(d)
    print(f"\n{g}: {len(tk)} cảnh | EPDMS trung bình đều {TEN_A} {100 * np.mean([GA[t]['score'] for t in tk]):.1f} → "
          f"{TEN_B} {100 * np.mean([GB[t]['score'] for t in tk]):.1f} | chênh {100 * d.mean():+.1f} (95 %: {100 * lo:+.1f} … {100 * hi:+.1f})")
    print("   tiêu chí   " + "".join(f"{k:>7s}" for k in COT2[:-1]))
    for ten, G in ((TEN_A, GA), (TEN_B, GB)):
        print(f"   % bị 0 {ten:5s}" + "".join(f"{100 * np.mean([G[t].get(k, 1) == 0 for t in tk]):7.1f}" for k in COT2[:-1]))
T2 = sorted(set(G2A) & set(G2B))
for ten, G in ((TEN_B, G2B), (TEN_A, G2A)):
    ds = [t for t in T2 if G[t].get("TLC", 1) == 0]
    print(f"GĐ2 {ten} vượt đèn đỏ (TLC = 0): {len(ds)} cảnh", ds[:12], "…" if len(ds) > 12 else "")
S.hinh_so_sanh_v2(G2A, G2B, TEN_A, TEN_B, f"{OUT}/so_sanh_v2.png")
display(IImage(f"{OUT}/so_sanh_v2.png", width=1200))
""")
h.md("""## Ô 8. Chẩn đoán: lỗi còn lại của `RUN_B` chỉ về hướng sửa nào
Mỗi loại lỗi có cách sửa riêng. Bảng xếp theo **số cảnh bị ảnh hưởng**, nên dòng trên cùng là chỗ đáng làm trước.
(Cột "đổi so với RUN_A" cho biết loại lỗi nào thêm cam đã giúp được; loại nào không đổi thì thêm cam nữa cũng khó giúp.)""")
h.code(r"""
HUONG_V1 = {
    "va chạm (NC = 0)": "chọn quỹ đạo: tăng trọng số NC, TTC trong Score; ⑥ dự đoán xe khác tốt hơn; nhãn NC đúng hơn",
    "ra khỏi đường (DAC = 0)": "nhìn đường: camera bên / độ phân giải cao hơn / đầu BEV; nhãn DAC; vocab có quỹ đạo rẽ gắt",
    "quá gần xe khác (TTC = 0)": "phanh sớm hơn: trọng số TTC; nhóm 'đang chạy rồi dừng'; đặc trưng vận tốc xe trước",
    "đi quá chậm (EP < 0.5)": "quá thận trọng: giảm trọng số an toàn hoặc tăng EP trong Score",
    "điểm thấp khác": "xem video từng cảnh",
}
HUONG_V2 = {
    "NC": "như v1: trọng số NC/TTC, ⑥", "DAC": "nhìn mép đường khi bị lệch: camera bên (đã giúp), tăng cường dữ liệu lệch",
    "DDC": "đi ngược chiều: nhãn hướng làn, dữ liệu lệch", "TLC": "đèn đỏ: nhãn PDM v1 KHÔNG có tiêu chí đèn → thêm đầu/nhãn TLC",
    "LK": "giữ làn: train chưa từng thấy xe lệch rồi lái về → tăng cường dữ liệu (dịch ngang xe + nhãn lái về tim làn)",
    "TTC": "như v1: phanh sớm, trọng số TTC",
}
thap_a, thap_b = A[:, 4] < .5, B[:, 4] < .5
hang = []
for i, ten in enumerate(S.NGUYEN_NHAN_V1):
    a, b = (thap_a & (NN_A == i)).sum(), (thap_b & (NN_B == i)).sum()
    mat = (thap_b & (NN_B == i))
    mat_diem = (1 - B[mat, 4]).sum() / len(TOK) * 100       # PDMS trung bình (×100) mất vì nhóm lỗi này
    hang.append((mat_diem, f"v1 · {ten}", b, b - a, HUONG_V1[ten]))
for k, y in S.V2_LOI:
    a = np.sum([G2A[t].get(k, 1) == 0 for t in T2]); b = np.sum([G2B[t].get(k, 1) == 0 for t in T2])
    hang.append((np.nan, f"v2 GĐ2 · {k} ({y})", b, b - a, HUONG_V2[k]))
print(f"{'loại lỗi':42s} {'số cảnh':>8s} {'đổi so với ' + RUN_A:>18s} {'PDMS mất':>9s}   hướng sửa")
for mat_diem, ten, b, dd, huong in sorted(hang, key=lambda z: (z[1][:2] != "v1", -(z[0] if z[1][:2] == "v1" else z[2]))):
    print(f"{ten:42s} {b:8d} {dd:+18d} {'' if np.isnan(mat_diem) else f'{mat_diem:9.2f}':>9s}   {huong}")
m = NHOM["đang chạy rồi dừng (v > 3 m/s, đi < 8 m)"] & thap_b
print(f"\nnhóm 'đang chạy rồi dừng': {m.sum()} cảnh điểm thấp, nguyên nhân:",
      {S.NGUYEN_NHAN_V1[i]: int((NN_B[m] == i).sum()) for i in range(len(S.NGUYEN_NHAN_V1)) if (NN_B[m] == i).any()})
""")
h.md("""## Ô 9. Chọn cảnh v1 cho video
Mỗi log nằm trọn trong một gói ảnh `test_camera`. Chọn `SO_GOI_ANH` gói có nhiều cảnh ứng viên nhất, rồi trong mỗi nhóm
chọn xoay vòng theo nguyên nhân lỗi.""")
h.code(r"""
txt = subprocess.run(["curl", "-fsSL", NAVTEST_YAML], text=True, capture_output=True, check=True).stdout
sf = meta.parse_scene_filter(txt)
PKL = trich_metadata(f"{SRC_RAW}/logs/openscene_metadata_test.tgz", set(sf["log_names"]), META_DIR)
REC, ERR = build.collect_scenes(PKL, set(TOK), workers=N_WORKER)
R = {r["token"]: r for r in REC}
done = rclone("lsf", "-R", "--files-only", "--include", "done.json", SRC_FEAT).stdout.split()
GOI = sorted(p.rsplit("/", 1)[0] for p in done if p.startswith("test_camera/"))
rclone("copy", SRC_FEAT, "/tmp/feat_txt", "--include", "test_camera/*/CAM_F0.txt", "--transfers", "16")
AVAIL = build.read_avail({g: f"/tmp/feat_txt/{g}/CAM_F0.txt" for g in GOI if os.path.exists(f"/tmp/feat_txt/{g}/CAM_F0.txt")})
goi_cua = np.array([AVAIL.get(R[t]["keys"]["CAM_F0"][0], ("",))[0] if t in R else "" for t in TOK])
NHOM_V = {
    "3cam_sua": (xau(A) & tot(B) & (H[:, 4] >= 0.9), NN_A, f"{TEN_B} SỬA được lỗi của {TEN_A}"),
    "3cam_hong": (tot(A) & xau(B) & (H[:, 4] >= 0.9), NN_B, f"{TEN_B} làm HỎNG cảnh {TEN_A} lái tốt"),
    "ca_hai_sai": (xau(A) & xau(B) & (H[:, 4] >= 0.9), NN_B, "Cả hai cùng sai: lỗi chưa sửa được"),
}
for k, (m, _, _) in NHOM_V.items():
    print(f"  {k:12s} {m.sum():5d} cảnh ứng viên")
def gia_tri(gs):
    return sum(min(SO_CANH_MOI_NHOM, int((m & np.isin(goi_cua, gs)).sum())) for m, _, _ in NHOM_V.values())
chon_goi = []
for _ in range(SO_GOI_ANH):
    chon_goi.append(max((g for g in GOI if g not in chon_goi), key=lambda g: gia_tri(chon_goi + [g])))
print("gói ảnh:", [g.split("_")[-1] for g in chon_goi], "| dùng được", gia_tri(chon_goi), "/", SO_CANH_MOI_NHOM * len(NHOM_V))
rng = np.random.default_rng(0)
CANH_V1, da = [], set()
for k, (m, nn, mo_ta) in NHOM_V.items():
    theo = {}
    for i in rng.permutation(np.flatnonzero(m & np.isin(goi_cua, chon_goi))):
        if TOK[i] not in da:
            theo.setdefault(int(nn[i]), []).append(int(i))
    lay = []
    while len(lay) < SO_CANH_MOI_NHOM and any(theo.values()):
        for q in sorted(theo):
            if theo[q] and len(lay) < SO_CANH_MOI_NHOM:
                lay.append(theo[q].pop(0))
    for i in lay:
        CANH_V1.append((k, mo_ta, i)); da.add(TOK[i])
print(len(CANH_V1), "cảnh:", [(k, TOK[i][:8], S.NGUYEN_NHAN_V1[(NN_A if k == '3cam_sua' else NN_B)[i]]) for k, _, i in CANH_V1])
""")
h.md("""## Ô 10. Lấy ảnh thật 3 cam (L0, F0, R0) của các cảnh v1 đã chọn
Đọc thẳng từng gói `.tgz` trên Drive, chỉ giữ ảnh 3 cam của khung t … t + 4 s (27 ảnh mỗi cảnh). Mỗi gói ≈ 4 GB, vài phút.""")
h.code(r"""
FR = {}
for log in sorted({R[TOK[i]]["log"] for _, _, i in CANH_V1}):
    frames = meta.load_pickle(f"{META_DIR}/{log}.pkl")
    for _, _, i in CANH_V1:
        if R[TOK[i]]["log"] == log:
            FR[TOK[i]] = V.scene_frames(frames, TOK[i])
can = {}
for _, _, i in CANH_V1:
    fl = FR[TOK[i]]
    if fl is None:
        continue
    for f in fl[meta.CUR:meta.CUR + 9]:
        for c in S.CAMS:
            if c in f["cams"]:
                can[(c, meta.frame_key(f, c))] = goi_cua[i]
for g in chon_goi:
    can_g = {k for k, gg in can.items() if gg == g}
    if not can_g:
        continue
    t0, n = time.time(), 0
    unz = ["pigz", "-dc"] if shutil.which("pigz") else ["gzip", "-dc"]
    p1 = subprocess.Popen([RCLONE, "--config", CONF, "cat", f"{SRC_RAW}/{g}.tgz", "--buffer-size", "64M"], stdout=subprocess.PIPE)
    p2 = subprocess.Popen(unz, stdin=p1.stdout, stdout=subprocess.PIPE, bufsize=1 << 20)
    p1.stdout.close()
    with tarfile.open(fileobj=p2.stdout, mode="r|") as tf:
        for m in tf:
            parts = m.name.split("/")
            if not (m.isfile() and len(parts) >= 3 and parts[-2] in S.CAMS):
                continue
            k = (parts[-2], f"{parts[-3]}/{parts[-1].rsplit('.', 1)[0]}")
            if k in can_g:
                os.makedirs(f"{ANH}/{parts[-2]}/{parts[-3]}", exist_ok=True)
                with open(f"{ANH}/{parts[-2]}/{parts[-3]}/{parts[-1]}", "wb") as f:
                    shutil.copyfileobj(tf.extractfile(m), f)
                n += 1
                if n == len(can_g):
                    break
    p2.kill(); p1.kill(); p2.wait(); p1.wait()
    print(f"{g.split('/')[-1]}: {n}/{len(can_g)} ảnh, {time.time() - t0:.0f} s", flush=True)
""")
h.md("""## Ô 11. Dữ liệu v2: cảnh tổng hợp + ảnh dựng 3 cam (HuggingFace), metadata, chọn cảnh GĐ2""")
h.code(r"""
t = time.time()
if not os.path.isdir(f"{SPLIT_DIR}/synthetic_scene_pickles"):
    p1 = subprocess.Popen(["curl", "-fL", "--retry", "5", "-sS", HF_URL], stdout=subprocess.PIPE)
    n = 0
    with tarfile.open(fileobj=p1.stdout, mode="r|gz") as tf:
        for m in tf:
            ten = m.name
            if not m.isfile() or ".." in ten or ten.startswith("/"):
                continue
            if "/synthetic_scene_pickles/" in ten or any(f"/{c}/" in ten for c in S.CAMS):
                dich = os.path.join(DATA_ROOT, ten)
                os.makedirs(os.path.dirname(dich), exist_ok=True)
                with open(dich, "wb") as f:
                    shutil.copyfileobj(tf.extractfile(m), f)
                n += 1
    assert p1.wait() == 0, "tải gói warmup lỗi"
    print(f"giữ {n} file trong {time.time() - t:.0f} s")
C = {}
for p in sorted(glob.glob(f"{SPLIT_DIR}/synthetic_scene_pickles/*.pkl")):
    c = W.doc_canh_tong_hop(p)
    if c["token"] in G2A and c["token"] in G2B and c["token"] in I2A and c["token"] in I2B:
        C[c["token"]] = c
PKL2 = trich_metadata(f"{SRC_RAW}/logs/openscene_metadata_test.tgz", {c["log"] for c in C.values()}, META_DIR)
LOG_FR = {}
for p in PKL2:
    fl = meta.load_pickle(p)
    for i, f in enumerate(fl):
        LOG_FR[f["token"]] = (fl, i)
d2 = {t: G2B[t]["score"] - G2A[t]["score"] for t in C}
NHOM_V2 = {
    "v2_tot_hon": ([t for t in sorted(C, key=lambda t: -d2[t]) if d2[t] > 0.3], f"GĐ2: {TEN_B} tốt hơn {TEN_A} nhiều nhất"),
    "v2_kem_hon": ([t for t in sorted(C, key=lambda t: d2[t]) if d2[t] < -0.3], f"GĐ2: {TEN_B} kém hơn {TEN_A} nhiều nhất"),
    "v2_ca_hai_sai": ([t for t in sorted(C) if G2A[t]["score"] == 0 and G2B[t]["score"] == 0], "GĐ2: cả hai đều 0 điểm"),
    "v2_vuot_den_do": ([t for t in sorted(C) if G2B[t].get("TLC", 1) == 0], f"GĐ2: {TEN_B} vượt đèn đỏ (TLC = 0)"),
}
CANH_V2, da = [], set()
for k, (ds, mo_ta) in NHOM_V2.items():
    lay = [t for t in ds if t not in da][:SO_CANH_V2_MOI_NHOM]
    CANH_V2 += [(k, mo_ta, t) for t in lay]; da |= set(lay)
    print(f"  {k:16s} {len(ds):4d} ứng viên → {len(lay)}")
print(len(C), "cảnh GĐ2 |", len(CANH_V2), f"cảnh dựng video | {time.time() - t:.0f} s")
""")
h.md("## Ô 12. Bản đồ nuPlan")
h.code(r"""
if not os.path.exists(f"{MAPS_ROOT}/nuplan-maps-v1.0.json"):
    assert rclone("copyto", f"{SRC_RAW}/maps/nuplan-maps-v1.1.zip", "/tmp/maps.zip").returncode == 0
    with zipfile.ZipFile("/tmp/maps.zip") as z:
        z.extractall("/tmp/maps")
    os.remove("/tmp/maps.zip")
MAPS = V.MapLayers(MAPS_ROOT, {fl[meta.CUR]["map_location"] for fl in FR.values() if fl is not None} | {c["map"] for c in C.values()})
""")
h.md("""## Ô 13. Video v1 (navtest, ảnh thật)
Mỗi cảnh ≈ 6 s: 1 s đứng ở t → 4 s chạy → 1 s đứng ở t + 4 s. Camera đổi ảnh mỗi 0.5 s (ảnh thật 2 Hz).""")
h.code(r"""
from PIL import Image
LENH = ["rẽ trái", "đi thẳng", "rẽ phải", "không rõ"]
COT_HIEN = ["NC", "DAC", "TTC", "EP", "PDMS"]
bang = lambda M, i: dict(zip(COT_HIEN, M[i]))
tong = V.Mp4Writer(f"{OUT}/so_sanh_{RUN_A}_{RUN_B}.mp4", FPS)
HW, nhom_truoc, t0 = None, None, time.time()
def them(ws, frames):
    for f in frames:
        if HW is not None and f.shape[:2] != HW:
            f = W.dat_vao_khung(f, HW)
        for w in ws:
            w.add(f)
for so, (k, mo_ta, i) in enumerate(CANH_V1):
    tok, fl = TOK[i], FR[TOK[i]]
    if fl is None:
        print("bỏ", tok, "(không đủ 14 khung)"); continue
    imgs = {c: {} for c in S.CAMS}
    for f in fl[meta.CUR:meta.CUR + 9]:
        for c in S.CAMS:
            if c in f["cams"]:
                p = f"{ANH}/{c}/{f['log_name']}/{os.path.basename(f['cams'][c]['data_path'])}"
                if os.path.exists(p):
                    imgs[c][meta.frame_key(f, c)] = np.asarray(Image.open(p).convert("RGB"))
    trajs = {"người lái": (GT[i], S.MAU["nguoi_lai"], "vien"), f"{TEN_A} ({RUN_A})": (TRAJ_A[i], S.MAU["a"], "vien"),
             f"{TEN_B} ({RUN_B})": (TRAJ_B[i], S.MAU["b"], "dac")}
    hang = [("người lái", S.MAU["nguoi_lai"], bang(H, i)), (f"{TEN_A} ({RUN_A})", S.MAU["a"], bang(A, i)),
            (f"{TEN_B} ({RUN_B})", S.MAU["b"], bang(B, i))]
    lenh = LENH[int(np.argmax(R[tok]["ego"][4:8]))]
    ghi = [f"cảnh {tok} · {fl[meta.CUR]['map_location']} · v = {V0[i]:.1f} m/s · lệnh lái: {lenh}",
           f"lỗi chính: {TEN_A}: {S.NGUYEN_NHAN_V1[NN_A[i]] if A[i, 4] < .5 else 'không'} · "
           f"{TEN_B}: {S.NGUYEN_NHAN_V1[NN_B[i]] if B[i, 4] < .5 else 'không'}",
           f"hộp đỏ đặc = {TEN_B}, khung tím nét đứt = {TEN_A}, khung xanh lá = người lái (cả hai mô hình λ = 1)",
           "phát lại 4 s: xe khác đi đúng như dữ liệu đã ghi (không phản ứng theo xe mình)"]
    geoms = MAPS.local(fl[meta.CUR]["map_location"], meta.pose_se2(fl[meta.CUR]))
    khung = S.render_v1(fl, trajs, COT_HIEN, hang, imgs, geoms, fps=FPS, title=f"[{k}] {mo_ta}", ghi_chu=ghi,
                        tieu_de_bang="Điểm NAVSIM v1 của cảnh này (1 = đạt, 0 = trượt)")
    HW = HW or khung[0].shape[:2]
    V.write_video(khung, f"{OUT}/v1_{so:02d}_{k}_{tok}.mp4", FPS)
    Image.fromarray(khung[int(FPS * 1.0) + 15]).save(f"{OUT}/v1_{so:02d}_{k}_{tok}.png")
    if k != nhom_truoc:
        them([tong], [W.the_chu(f"NAVSIM v1 · navtest (ảnh thật)\n{mo_ta}\n{NHOM_V[k][0].sum()} cảnh như vậy trên {len(TOK)}", HW)] * (FPS * 2))
        nhom_truoc = k
    them([tong], khung)
    print(f"  {so + 1}/{len(CANH_V1)} {k:12s} {tok} | ảnh {sum(len(v) for v in imgs.values())}/27 | {time.time() - t0:.0f} s", flush=True)
""")
h.md("""## Ô 14. Video v2 GĐ2 (ảnh dựng nhân tạo 3 cam)
Đường xanh lá = người lái thật của cảnh gốc, vẽ trong hệ toạ độ của cảnh tổng hợp: thấy ngay xe bị đặt lệch bao nhiêu.""")
h.code(r"""
COT2_HIEN = ["NC", "DAC", "DDC", "TLC", "LK", "TTC", "EP", "EPDMS"]
bang2 = lambda d: {**{k: d.get(k) for k in COT2_HIEN[:-1]}, "EPDMS": d["score"]}
for so, (k, mo_ta, t) in enumerate(CANH_V2):
    c = C[t]
    dn = None
    if c["song_sinh"] in LOG_FR:
        fl, ih = LOG_FR[c["song_sinh"]]
        dn = meta.to_local(c["pose"], np.array([meta.pose_se2(f) for f in fl[ih:ih + 9]]))
    imgs = {}
    for cam in S.CAMS:
        p = f"{SPLIT_DIR}/sensor_blobs/{c['cams'][cam]['data_path']}" if cam in c["cams"] else ""
        imgs[cam] = np.asarray(Image.open(p).convert("RGB")) if p and os.path.exists(p) else None
    trajs = {f"{TEN_A} ({RUN_A})": (P2A["mo_hinh_lam1"][I2A[t]], S.MAU["a"], "vien"),
             f"{TEN_B} ({RUN_B})": (P2B["mo_hinh_lam1"][I2B[t]], S.MAU["b"], "dac")}
    hang = [(f"{TEN_A} ({RUN_A})", S.MAU["a"], bang2(G2A[t])), (f"{TEN_B} ({RUN_B})", S.MAU["b"], bang2(G2B[t]))]
    geoms = MAPS.local(c["map"], c["pose"])
    ll, _ = W.lech_lan(geoms)
    lech = ""
    if dn is not None:
        doc, ngang, goc = W.lech_so_voi(meta.pose_se2(LOG_FR[c["song_sinh"]][0][LOG_FR[c["song_sinh"]][1]]), c["pose"])
        lech = f"xuất phát lệch so với người lái thật: dọc {doc:+.1f} m, ngang {ngang:+.1f} m, góc {goc:+.0f}° · "
    ghi = [f"cảnh tổng hợp {t} · từ cảnh gốc {c['goc']} · v = {c['v']:.1f} m/s",
           lech + f"cách tim làn {ll:.1f} m",
           f"{TEN_A}: {W.mo_ta_diem(G2A[t])}", f"{TEN_B}: {W.mo_ta_diem(G2B[t])}",
           "xe khác đứng yên trong hình; khi chấm, navsim cho chúng phản ứng theo IDM"]
    khung = S.render_v2(c, trajs, COT2_HIEN, hang, imgs, geoms, dn, fps=FPS, title=f"[{k}] {mo_ta}", ghi_chu=ghi,
                        tieu_de_bang="Điểm NAVSIM v2 GĐ2 của cảnh này")
    V.write_video(khung, f"{OUT}/v2_{so:02d}_{k}_{t}.mp4", FPS)
    Image.fromarray(khung[int(FPS * 1.0) + 15]).save(f"{OUT}/v2_{so:02d}_{k}_{t}.png")
    if k != nhom_truoc:
        them([tong], [W.the_chu(f"NAVSIM v2 · GĐ2 (xe bị đặt lệch, ảnh dựng nhân tạo)\n{mo_ta}\n"
                                f"{len(NHOM_V2[k][0])} cảnh như vậy trên {len(C)}", HW)] * (FPS * 2))
        nhom_truoc = k
    them([tong], khung)
    print(f"  {so + 1}/{len(CANH_V2)} {k:16s} {t} | ảnh {sum(v is not None for v in imgs.values())}/3 | {time.time() - t0:.0f} s", flush=True)
tong.close()
print("xong:", f"{sum(os.path.getsize(p) for p in glob.glob(f'{OUT}/*') if os.path.isfile(p)) / 1e6:.1f} MB")
""")
h.md("## Ô 15. Xem và lưu lên Drive")
h.code(r"""
r = rclone("copy", OUT, DST)
print("đã lưu lên Drive:" if r.returncode == 0 else r.stderr[-300:], DST)
for p in sorted(glob.glob(f"{OUT}/v1_*.png"))[::SO_CANH_MOI_NHOM] + sorted(glob.glob(f"{OUT}/v2_*.png"))[::SO_CANH_V2_MOI_NHOM]:
    print(os.path.basename(p)); display(IImage(p, width=1200))
display(Video(f"{OUT}/so_sanh_{RUN_A}_{RUN_B}.mp4", embed=True, width=1200))
""")
h.save("08_so_sanh_1cam_3cam.ipynb", gpu=False)


# ============================================================================= 09
k = NB()
k.md(rf"""
# 09. Dò trọng số chọn quỹ đạo (Kaggle, GPU T4), không train lại

Mô hình chọn 1 trong 256 quỹ đạo vocab theo công thức (`wmad/model.py`, mục 7.4 của sổ tay):

```
Score = w_im·log p_im + w_NC·log NC + w_DAC·log DAC + w_TTC·log TTC + w_EP·log EP + w_C·log C     (⑦ chấm 256 quỹ đạo)
top-k theo Score  →  Final = Score + λ·log ŝ  (⑥ chấm lại)  →  argmax
```

Hiện **mọi trọng số = 1, λ = 1, k = 16**: giá trị mặc định, chưa từng dò. Notebook 08 cho thấy va chạm là lỗi lớn thứ hai
(407 cảnh navtest, mất 3.4 điểm) và 3 cam không đổi được nó. Câu hỏi ở đây: mô hình đã **biết** quỹ đạo nguy hiểm
(NC đoán thấp) nhưng công thức chọn chưa coi trọng, hay mô hình **không biết**?

| Bước | Làm gì | Ra |
|---|---|---|
| Ô 7 | chạy `best.pt` **một lần** trên tập val của navtrain (≈ 2 700 cảnh, mô hình chưa thấy khi train); ⑥ chấm **cả 256** quỹ đạo, không chỉ top-16 | điểm của mọi quỹ đạo + nhãn PDM xấp xỉ của mọi quỹ đạo |
| Ô 8 | chẩn đoán: ⑦/⑥ phân biệt quỹ đạo an toàn tốt đến đâu, cảnh đâm là do đoán sai hay do công thức | AUC, trần PDMS khi chọn lại trong top-16 |
| Ô 9 | dò từng trọng số trên lưới (numpy, vài giây), **kiểm định chéo theo log** để biết mức tăng thật | bộ trọng số + mức tăng ngoài mẫu, khoảng tin cậy 95 % |
| Ô 10–12 | độ nhạy từng trọng số, theo tình huống, vài cảnh đổi lựa chọn | hình |
| Ô 13 | ghi `trong_so_chon.json` lên Drive | dùng ở notebook 03 / 06 |

**Vì sao dò trên val chứ không dò trên navtest:** chọn trọng số theo chính tập test thì điểm test đẹp giả (xem đề trước khi thi).
Dò trên val của navtrain, rồi chấm navtest **một lần** với bộ đã chọn (notebook 03 → 04).

**Vì sao cần kiểm định chéo:** dò trên 2 700 cảnh rồi báo điểm trên chính 2 700 cảnh đó luôn lạc quan.
Chia val thành `SO_PHAN` phần **theo log**; mỗi lần dò trên các phần còn lại và chọn trên phần để riêng. Mức tăng ngoài mẫu
mới là mức tăng đáng tin. Khoảng tin cậy nằm hẳn trên 0 thì mới nên dùng.

**Lưu ý:** PDMS ở đây là PDMS **xấp xỉ** (nhãn tự tính ở notebook 01, không có đèn đỏ, xe khác không phản ứng),
không phải bộ chấm chính thức. Con số cuối cùng là navtest ở notebook 04.

**Chuẩn bị:** Accelerator **GPU T4**, Internet **On**, secret `RCLONE_CONF`. Khoảng 20–30 phút
(tải ≈ 14 GB dữ liệu navtrain 3 cam giống notebook 02, chạy mô hình ≈ 5 phút, dò ≈ 1 phút).
Ra: `/kaggle/working/chon_trong_so/` và `gdrive:navsim_eval/chon_trong_so/<RUN>/`.
""")
k.md("## Ô 1. Cấu hình")
k.code(rf'''
import os, re, sys, json, time, shutil, zipfile, subprocess
import numpy as np

REPO = "{REPO}"
FEAT_VER = "{FEAT_VER}"
RUN = "f3_v1"                     # lần train cần dò (gdrive:navsim_ckpt/<RUN>); đã dò thêm: "f3_v2", "f3_v3"; 1 cam: "f0_v1"
CKPT = "best.pt"
DATA = f"gdrive:navsim_scene/{{FEAT_VER}}/navtrain_50000"   # thư mục dữ liệu notebook 01 (giống notebook 02)
SO_PHAN = 4                       # kiểm định chéo: chia val thành 4 phần theo log
VONG = 3                          # số vòng dò từng trọng số
LUOI_THEM = {{}}                    # mở rộng lưới nếu Ô 9 báo "chạm biên", vd. {{"lam": [0, 1, 2, 4, 8, 12, 16]}}
BATCH, WORKERS = 32, 4
CHAY_THU = True                   # Ô 5: chạy thử trên dữ liệu giả trước

RCLONE, CONF = "/tmp/rclone", "/tmp/rclone.conf"
CODE, LOCAL = "/tmp/code", "/tmp/data"
OUT = "/kaggle/working/chon_trong_so"
DST = f"gdrive:navsim_eval/chon_trong_so/{{RUN}}"
os.makedirs(OUT, exist_ok=True)
''')
k.md("## Ô 2. Cài rclone")
k.code(RCLONE_CELL)
k.md(CONF_MD)
k.code(CONF_CELL)
k.md("## Ô 4. Lấy code từ GitHub")
k.code(REPO_CELL + r'''
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from wmad.config import Cfg
from wmad.data import SceneData
from wmad.predict import load_checkpoint, dung_trong_so
from wmad import chon_trong_so as T
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "không có (chạy CPU, chậm)")
''')
k.md("""## Ô 5. Chạy thử trên dữ liệu giả
Mô hình khởi tạo ngẫu nhiên trên vài chục cảnh giả. Kiểm tra 2 điều:
1. Chọn bằng numpy (công thức mặc định) **trùng** với `model.select` của mô hình thật.
2. `dung_trong_so` (notebook 03 dùng để áp bộ trọng số mới) cho cùng lựa chọn với numpy.

Kết quả mong đợi: dòng cuối `Chạy thử thành công.`""")
k.code(r'''
if CHAY_THU:
    from wmad.fake import make_fake_root
    from wmad.train import build_model
    root = make_fake_root("/tmp/fake09", n=320)
    cfg0 = Cfg(cams=("CAM_F0", "CAM_L0", "CAM_R0"))
    m0 = build_model(cfg0, root, dev).eval()
    ds0 = SceneData(root, cfg0, "val")
    D0 = T.chuan_bi(T.diem_tat_ca(m0, DataLoader(ds0, 16), dev, log_every=0))
    khop = (T.chon(D0, T.MAC_DINH) == D0["chon_goc"]).mean()
    print(f"{len(ds0)} cảnh giả | numpy trùng model.select: {khop:.1%}")
    assert khop >= 0.95, "numpy chọn khác mô hình: kiểm tra lại wmad/chon_trong_so.py"
    ts0 = {**T.MAC_DINH, "w_NC": 4.0, "w_EP": 0.5, "lam": 2.0, "top_k": 8}
    chon_m = []
    with dung_trong_so(m0, ts0) as lam0:
        for b in DataLoader(ds0, 16):
            with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                res = m0.infer(b["img"].to(dev), b["ego"].to(dev))
            chon_m.append(m0.select(res, lam0)[0].cpu().numpy())
    khop2 = (np.concatenate(chon_m) == T.chon(D0, ts0)).mean()
    print(f"bộ trọng số thử {ts0} | dung_trong_so trùng numpy: {khop2:.1%} | trả lại mặc định: {m0.cfg.top_k == 16 and m0.cfg.lam == 1.0}")
    assert khop2 >= 0.95 and m0.cfg.top_k == 16
    ts, f, _ = T.do_tim(D0, vong=1)
    print(f"dò thử: PDMS {100 * T.danh_gia(D0, T.chon(D0, T.MAC_DINH))['PDMS']:.1f} → {100 * f:.1f}")
    del m0, D0
    print("Chạy thử thành công.")
''')
k.md("""## Ô 6. Tải checkpoint + dữ liệu navtrain về đĩa Kaggle
Cam lấy từ checkpoint. Giống notebook 02: 3 cam ≈ 14 GB (chỉ dùng các cảnh val nhưng file đặc trưng là một khối).""")
k.code(r'''
t = time.time()
assert rclone("copyto", f"gdrive:navsim_ckpt/{RUN}/{CKPT}", "/tmp/ckpt.pt").returncode == 0, "không tải được checkpoint"
rclone("copyto", f"gdrive:navsim_ckpt/{RUN}/history.json", "/tmp/history.json")
CAMS = list(torch.load("/tmp/ckpt.pt", map_location="cpu", weights_only=False)["cfg"]["cams"])
can = ["index.npz", "meta.json", "labels.npy", "label_mask.npy", "bev.npy", "bev_mask.npy"]
can += [f"frames_{c}.npy" for c in CAMS] + [f"frames_ok_{c}.npy" for c in CAMS]
os.makedirs(LOCAL, exist_ok=True)
ls = {x["Path"]: x["Size"] for x in json.loads(rclone("lsjson", DATA, "--files-only").stdout or "[]")}
can_tai = sum(ls.get(f, 0) for f in can if not os.path.exists(f"{LOCAL}/{f}"))
trong = shutil.disk_usage(LOCAL).free
print(f"{RUN}/{CKPT} dùng cam {CAMS} | cần tải {can_tai / 1e9:.1f} GB | đĩa còn trống {trong / 1e9:.1f} GB")
assert can_tai < trong - 2e9, "không đủ chỗ trên đĩa Kaggle"
r = rclone("copy", DATA, LOCAL, *sum([["--include", f] for f in can], []), "--transfers", "8", "--multi-thread-streams", "8")
print(r.stderr[-500:] or "ok", f"| {time.time() - t:.0f} s")
thieu = [f for f in can if not os.path.exists(f"{LOCAL}/{f}")]
assert not thieu, f"thiếu {thieu}"
''')
k.md("""## Ô 7. Chạy mô hình một lần trên toàn bộ val
⑦ chấm 256 quỹ đạo, ⑥ chấm **cả 256** (lúc chạy thật chỉ chấm top-16; ở đây cần hết vì đổi trọng số thì top-16 đổi).
Kiểm tra:
- numpy chọn với công thức mặc định **trùng** `model.select` (≥ 99 %; vài cảnh lệch do làm tròn fp16 là bình thường);
- PDMS mặc định ≈ `pdms_lam1` của epoch tốt nhất trong `history.json` (notebook 02).""")
k.code(r'''
t = time.time()
model, cfg, EPOCH = load_checkpoint("/tmp/ckpt.pt", dev)
GOC = T.tu_cfg(cfg)
ds = SceneData(LOCAL, cfg, "val")
dl = DataLoader(ds, BATCH, num_workers=WORKERS, multiprocessing_context="fork" if WORKERS else None, pin_memory=True)
print(f"{RUN}/{CKPT}: epoch {EPOCH}, cam {cfg.cams}, {len(ds)} cảnh val | công thức trong checkpoint: {GOC}")
D = T.chuan_bi(T.diem_tat_ca(model, dl, dev))
ix = np.load(f"{LOCAL}/index.npz")
LOGS, TOK = ix["log"][D["idx"]], ix["token"][D["idx"]]
print(f"xong trong {time.time() - t:.0f} s | {len(np.unique(LOGS))} log")
B_GOC = T.chon(D, GOC)
khop = (B_GOC == D["chon_goc"]).mean()
print(f"numpy trùng model.select: {khop:.2%}")
assert khop > 0.98, "numpy chọn khác mô hình quá nhiều"
M_GOC = T.danh_gia(D, B_GOC)
print("công thức mặc định:", {k: round(v, 4) for k, v in M_GOC.items()})
if os.path.exists("/tmp/history.json"):
    h = [x for x in json.load(open("/tmp/history.json")) if x["epoch"] == EPOCH]
    if h:
        print(f"history.json epoch {EPOCH}: pdms_lam1 = {h[0]['pdms_lam1']:.4f} (ở đây {M_GOC['PDMS']:.4f})")
np.savez_compressed(f"{OUT}/diem_val.npz", token=TOK, log=LOGS, **{k: v for k, v in D.items() if k not in ("P", "P_nguoi", "log_swm")})
''')
k.md("""## Ô 8. Chẩn đoán: lỗi nằm ở dự đoán hay ở công thức chọn?
- **AUC** (0.5 = đoán bừa, 1 = phân biệt hoàn hảo): đầu NC của ⑦/⑥ xếp quỹ đạo không đâm cao hơn quỹ đạo đâm tới đâu.
- **Trần khi chọn lại trong top-16:** nếu luôn chọn đúng quỹ đạo tốt nhất **trong 16 ứng viên hiện có**. Khoảng cách giữa
  "chọn hiện tại" và trần này là phần dò trọng số / λ có thể lấy lại (lấy hết là không thể). Trần 256 là trần của cả vocab.
- **Cảnh chọn quỹ đạo đâm:** nếu phần lớn là "⑦ đã đoán NC < 0.5" thì mô hình **biết** mà công thức vẫn chọn → tăng `w_NC` giúp được.
  Nếu phần lớn là "⑦ đoán NC ≥ 0.5" thì mô hình **không thấy** nguy hiểm → phải sửa bằng train/nhãn, dò trọng số không cứu được.""")
k.code(r'''
CD = T.chan_doan(D, GOC)
print("AUC (nhãn an toàn vs không an toàn, mọi cảnh × 256 quỹ đạo)")
for s, v in CD["auc"].items():
    print(f"   {s:4s}  ⑦ {v['⑦']:.3f}   ⑥ {v['⑥']:.3f}   ({100 * v['ty_le_an_toan']:.0f} % quỹ đạo vocab an toàn)")
print("PDMS (xấp xỉ, ×100)")
for s, v in CD["pdms"].items():
    print(f"   {s:34s} {100 * v:6.1f}")
print("Cảnh mà quỹ đạo được chọn bị đâm (NC < 1)")
for s, v in CD["cảnh chọn quỹ đạo đâm"].items():
    txt = str(v) if isinstance(v, int) else f"{v:.3f}" if s.startswith("NC ⑦") else f"{100 * v:.1f} %"
    print(f"   {s:52s} {txt}")
''')
k.md("""## Ô 9. Dò trọng số + kiểm định chéo theo log
Dò **từng trọng số một** trên lưới (giữ `w_im = 1`: chỉ tỉ lệ giữa các trọng số mới quan trọng), lặp `VONG` vòng.
Chỉ nhận thay đổi khi PDMS tăng > 0.01 điểm.

Ba dòng cần so:
- **mặc định**: công thức hiện tại;
- **dò trên cả val (trong mẫu)**: lạc quan, vì dò và chấm trên cùng cảnh;
- **kiểm định chéo (ngoài mẫu)**: mỗi cảnh được chọn bằng bộ trọng số dò trên các log **khác**. Đây là mức tăng đáng tin.

**Quyết định:** dùng bộ đã dò (dò trên cả val) nếu khoảng tin cậy 95 % của mức tăng ngoài mẫu nằm hẳn trên 0.""")
k.code(r'''
LUOI = {**T.LUOI, **LUOI_THEM}
t = time.time()
PHAN = T.chia_theo_log(LOGS, SO_PHAN)
OOF, BO = T.kiem_dinh_cheo(D, PHAN, goc=GOC, luoi=LUOI, vong=VONG)
print(f"kiểm định chéo {SO_PHAN} phần: {time.time() - t:.0f} s")
TEN_TS = ["w_NC", "w_DAC", "w_TTC", "w_EP", "w_C", "lam", "top_k"]
print(f"   {'phần':>4s} {'cảnh dò':>8s} {'cảnh thử':>8s} " + "".join(f"{c:>7s}" for c in TEN_TS) + "   PDMS thử: mặc định → dò")
for b in BO:
    print(f"   {b['phan']:4d} {b['so_canh_do']:8d} {b['so_canh_thu']:8d} " + "".join(f"{b['trong_so'][c]:7g}" for c in TEN_TS)
          + f"   {100 * b['pdms_thu_mac_dinh']:5.1f} → {100 * b['pdms_thu']:5.1f}")
print("\ndò trên cả val:")
TS, F_IN, LS = T.do_tim(D, bat_dau=GOC, luoi=LUOI, vong=VONG, in_ra=True)
B_TS = T.chon(D, TS)
bien = T.cham_bien(TS, LUOI)
if bien:
    print(f"⚠ chạm biên lưới: {bien} → thêm giá trị vào LUOI_THEM ở Ô 1 rồi chạy lại từ Ô 9")

COT = ["PDMS", "NC", "DAC", "TTC", "EP", "C", "ty_le_dam", "l2_4s"]
TEN_COT = {"ty_le_dam": "% đâm", "l2_4s": "L2 4 s"}
print(f"\n{'':34s}" + "".join(f"{TEN_COT.get(c, c):>9s}" for c in COT))
DONG = {"mặc định": B_GOC, "dò trên cả val (trong mẫu)": B_TS, "kiểm định chéo (ngoài mẫu)": OOF}
for ten, b in DONG.items():
    m = T.danh_gia(D, b)
    print(f"{ten:34s}" + "".join(f"{100 * m[c]:9.2f}" if c != "l2_4s" else f"{m[c]:9.2f}" for c in COT))
P_GOC = T.pdms_tung_canh(D, B_GOC)
d_cv, d_in = T.pdms_tung_canh(D, OOF) - P_GOC, T.pdms_tung_canh(D, B_TS) - P_GOC
lo, hi = 100 * T.ci_theo_log(d_cv, LOGS)
lo_in, hi_in = 100 * T.ci_theo_log(d_in, LOGS)
print(f"\nmức tăng PDMS ngoài mẫu: {100 * d_cv.mean():+.2f} điểm (95 %: {lo:+.2f} … {hi:+.2f}, bootstrap theo log)")
print(f"mức tăng PDMS trong mẫu: {100 * d_in.mean():+.2f} điểm (95 %: {lo_in:+.2f} … {hi_in:+.2f}), lạc quan hơn thật")
print(f"bộ trọng số đổi lựa chọn ở {(B_TS != B_GOC).mean():.1%} cảnh val")
NEN_DUNG = bool(lo > 0)
KET_LUAN = (f"NÊN DÙNG: tăng ngoài mẫu {100 * d_cv.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]" if NEN_DUNG else
            f"CHƯA NÊN DÙNG: tăng ngoài mẫu {100 * d_cv.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] chứa 0")
print("\n==>", KET_LUAN)
print("bộ trọng số:", TS)
''')
k.md("""## Ô 10. Độ nhạy từng trọng số
Giữ các trọng số khác ở bộ đã dò, đổi một trọng số. Đường phẳng = trọng số đó không quan trọng; đỉnh nhọn = dễ chạy theo nhiễu.
Ô cuối: khi tăng `w_NC`, xe đâm ít đi nhưng tiến độ (EP) giảm: đó là cái giá của việc thận trọng hơn.""")
k.code(r'''
NHAY = T.do_nhay(D, TS, LUOI)
fig, axs = plt.subplots(2, 4, figsize=(18, 7.5))
for ax, (kk, ds_) in zip(axs.ravel(), NHAY.items()):
    x = np.arange(len(ds_))
    ax.plot(x, [100 * m["PDMS"] for _, m in ds_], "o-", color="#c0392b")
    ax.set_xticks(x); ax.set_xticklabels([f"{v:g}" for v, _ in ds_], fontsize=8)
    vals = [v for v, _ in ds_]
    if GOC[kk] in vals:
        ax.axvline(vals.index(GOC[kk]), color="#7048e8", ls="--", lw=1, label="mặc định")
    ax.axvline(vals.index(TS[kk]), color="#1f8a5b", lw=1.5, label="đã dò")
    ax.set_title(kk, fontsize=10); ax.grid(alpha=.3)
axs[0, 0].set_ylabel("PDMS xấp xỉ (val)"); axs[0, 0].legend(fontsize=8)
ax = axs.ravel()[-1]
x = np.arange(len(NHAY["w_NC"]))
ax.plot(x, [100 * m["ty_le_dam"] for _, m in NHAY["w_NC"]], "o-", color="#c0392b", label="% cảnh đâm")
ax2 = ax.twinx()
ax2.plot(x, [100 * m["EP"] for _, m in NHAY["w_NC"]], "s-", color="#1f6fb4", label="EP (tiến độ)")
ax.set_xticks(x); ax.set_xticklabels([f"{v:g}" for v, _ in NHAY["w_NC"]], fontsize=8)
ax.set_title("đổi w_NC: đâm ít hơn ↔ đi chậm hơn", fontsize=10); ax.set_xlabel("w_NC")
ax.legend(loc="upper left", fontsize=8); ax2.legend(loc="upper right", fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/do_nhay.png", dpi=110); plt.show()
''')
k.md("""## Ô 11. Theo tình huống (ngoài mẫu)
Dùng lựa chọn của kiểm định chéo (trung thực). Nhóm giống notebook 04. Nhóm "đang chạy rồi dừng" là chỗ notebook 08 thấy
63/77 cảnh điểm thấp là đâm xe phía trước: kỳ vọng tăng nhiều nhất ở đây nếu mô hình đã biết nguy cơ.""")
k.code(r'''
NHOM = T.nhom_tinh_huong(D["ego"], D["gt"])
P_CV = T.pdms_tung_canh(D, OOF)
r = np.arange(len(OOF))
dam_goc, dam_cv = D["lab"][r, B_GOC, 0] < 1, D["lab"][r, OOF, 0] < 1
print(f"   {'tình huống':40s} {'cảnh':>5s} {'người':>6s} {'mặc định':>9s} {'đã dò':>6s}  {'chênh':>6s}  {'95 %':>15s}   % đâm")
for ten, m in NHOM.items():
    if m.sum() < 20:
        continue
    lo_, hi_ = 100 * T.ci_theo_log(d_cv[m], LOGS[m])
    print(f"   {ten:40s} {m.sum():5d} {100 * D['P_nguoi'][m].mean():6.1f} {100 * P_GOC[m].mean():9.1f} {100 * P_CV[m].mean():6.1f}  "
          f"{100 * d_cv[m].mean():+6.2f}  [{lo_:+6.2f}, {hi_:+6.2f}]   {100 * dam_goc[m].mean():4.1f} → {100 * dam_cv[m].mean():4.1f}")
''')
k.md("""## Ô 12. Vài cảnh đổi lựa chọn
Nền: BEV đáp án (xám = mặt đường, đỏ = xe, cam = người). Tím: công thức mặc định chọn. Đỏ: bộ đã dò chọn. Xanh lá: người lái.
Hàng trên: 4 cảnh tăng điểm nhiều nhất; hàng dưới: 4 cảnh giảm điểm nhiều nhất (đổi trọng số luôn có cảnh bị thiệt).""")
k.code(r'''
from wmad.viz import bev_rgb
d_ts = T.pdms_tung_canh(D, B_TS) - P_GOC
doi = np.nonzero(B_TS != B_GOC)[0]
print(f"{len(doi)} cảnh đổi lựa chọn: {(d_ts[doi] > 0.01).sum()} tốt hơn, {(d_ts[doi] < -0.01).sum()} kém hơn, còn lại gần như bằng")
VOC = D["vocab"]
def ve(ax, i):
    j = int(D["idx"][i])
    ax.imshow(bev_rgb(np.asarray(ds.bev[j], np.float32)), extent=(-32, 32, -32, 32))
    for tr in VOC[::4]:
        ax.plot(-tr[:, 1], tr[:, 0], color="#8b97a6", lw=0.3, alpha=0.3)
    g = D["gt"][i]
    ax.plot(-g[:, 1], g[:, 0], "o--", color="#1f8a5b", ms=2.5, lw=1.4, label=f"người lái ({D['P_nguoi'][i]:.2f})")
    for b, mau, ten in ((B_GOC[i], "#7048e8", "mặc định"), (B_TS[i], "#c0392b", "đã dò")):
        L = D["lab"][i, b].astype(float)
        ax.plot(-VOC[b, :, 1], VOC[b, :, 0], "o-", color=mau, ms=2.5, lw=1.8,
                label=f"{ten}: PDMS {D['P'][i, b]:.2f}, NC {L[0]:.0f} (⑦ đoán {float(D['p7'][i, b, 0]):.2f}), EP {L[3]:.2f}")
    ax.add_patch(plt.Rectangle((-1.15, -1.13), 2.3, 5.18, color="#14304f"))
    ax.set_xlim(-24, 24); ax.set_ylim(-12, 32); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"{TOK[i][:10]} · v = {np.hypot(*D['ego'][i, :2]):.1f} m/s · chênh {d_ts[i]:+.2f}", fontsize=8)
    ax.legend(loc="lower left", fontsize=6.5)
if len(doi):
    thu_tu = doi[np.argsort(-d_ts[doi])]
    chon_ve = list(thu_tu[:4]) + list(thu_tu[::-1][:4])
    fig, axs = plt.subplots(2, 4, figsize=(18, 10.5))
    for ax, i in zip(axs.ravel(), chon_ve):
        ve(ax, i)
    plt.tight_layout(); plt.savefig(f"{OUT}/canh_doi_lua_chon.png", dpi=100); plt.show()
''')
k.md("""## Ô 13. Lưu kết quả lên Drive + bước tiếp theo
`trong_so_chon.json` (bộ trọng số + số liệu kiểm định), `diem_val.npz` (điểm của mọi quỹ đạo, để phân tích lại không cần GPU), 2 hình.

**Bước tiếp theo** (nếu Ô 9 báo NÊN DÙNG):
1. **Notebook 03** với `TRONG_SO = True`: thêm phương án `mo_hinh_ts` vào `du_doan.npz` (các phương án cũ giữ nguyên).
2. **Notebook 04**: chấm lại; Ô 13 so `mo_hinh_ts` với `mo_hinh_lam1` từng cảnh trên navtest. Đây là con số để báo cáo.
3. (tuỳ chọn) **Notebook 06** với `TRONG_SO = True`: xem NAVSIM v2 có tăng theo không.""")
k.code(r'''
ket_qua = {"run": RUN, "ckpt": CKPT, "epoch": EPOCH, "cams": list(cfg.cams), "so_canh_val": int(len(OOF)),
           "so_log_val": int(len(np.unique(LOGS))), "trong_so": TS, "mac_dinh": GOC, "nen_dung": NEN_DUNG, "ket_luan": KET_LUAN,
           "pdms_xap_xi": {ten: T.danh_gia(D, b) for ten, b in DONG.items()},
           "tang_ngoai_mau": {"tb": float(d_cv.mean()), "ci95": [float(lo) / 100, float(hi) / 100]},
           "tang_trong_mau": {"tb": float(d_in.mean()), "ci95": [float(lo_in) / 100, float(hi_in) / 100]},
           "kiem_dinh_cheo": BO, "so_phan": SO_PHAN, "luoi": LUOI, "cham_bien": bien, "chan_doan": CD,
           "doi_lua_chon": float((B_TS != B_GOC).mean())}
json.dump(ket_qua, open(f"{OUT}/trong_so_chon.json", "w"), ensure_ascii=False, indent=1,
          default=lambda o: o.item() if hasattr(o, "item") else str(o))
r = rclone("copy", OUT, DST)
print("đã lưu" if r.returncode == 0 else r.stderr[-500:], DST, rclone("lsf", DST).stdout.split())
print("\n==>", KET_LUAN)
print("trọng số:", TS)
''')
k.save("09_chon_trong_so.ipynb", gpu=True)


# ============================================================================= 10
q = NB()
q.md(r"""
# 10. Video benchmark: mô hình cuối chạy trên navtest (Kaggle, CPU)

Notebook này **không chấm lại gì**. Nó đọc kết quả đã có của notebook 03 (quỹ đạo) và 04 (điểm từng cảnh) rồi dựng
**một video tổng hợp** để xem mô hình lái thế nào trên benchmark NAVSIM v1 (navtest, 12 146 cảnh):

1. **Thẻ mở đầu**: mô hình nào, màu nào là gì.
2. **Bảng benchmark**: PDMS của mô hình so với các mô hình đã công bố (Constant Velocity, Ego Status MLP, TransFuser, WoTE)
   và người lái; điểm theo từng tình huống.
3. **Từng cảnh** (≈ 6 s mỗi cảnh): **3 ảnh camera thật** (trái trước, trước, phải trước) có chiếu quỹ đạo,
   **bản đồ nhìn từ trên xuống** có hộp xe chạy theo quỹ đạo, **bảng điểm** NC, DAC, TTC, EP, PDMS của cảnh đó.
4. **Thẻ kết luận**: điểm mạnh, điểm yếu bằng số.

| Màu | Ý nghĩa |
|---|---|
| **hộp đỏ đặc** | mô hình cuối (`CHINH`, mặc định `mo_hinh_ts` = trọng số dò ở notebook 09) |
| **khung tím nét đứt** | cùng mô hình, công thức chọn mặc định (λ = 1) |
| **khung cam nét đứt** | λ = 0: chỉ ⑦, không có world model ⑥ (chỉ hiện ở nhóm `world_model_sua`) |
| **khung xanh lá nét đứt** | người lái thật |

| Nhóm cảnh | Chọn |
|---|---|
| `lai_tot` | mô hình cuối ≥ 0.95, mỗi cảnh một tình huống khó (rẽ gắt, xuất phát, phải dừng, chạy nhanh) |
| `world_model_sua` | λ = 0 ≤ 0.2 → λ = 1 ≥ 0.8: world model ⑥ sửa lựa chọn sai |
| `trong_so_sua`, `trong_so_hong` | λ = 1 ↔ mô hình cuối đổi từ sai sang đúng và ngược lại (cái giá của trọng số dò) |
| `va_cham`, `ra_khoi_duong` | lỗi còn lại của mô hình cuối trong khi người lái ≥ 0.9 |

Đây là **phát lại 4 s** với bộ chấm chính thức (xe mình chạy theo quỹ đạo qua mô hình xe + bộ điều khiển, xe khác đi đúng
như dữ liệu đã ghi), **không phải mô phỏng vòng kín**.

**Chuẩn bị:** Accelerator **None (CPU)**, Internet **On**, secret `RCLONE_CONF`. Đã chạy notebook 03 (`TRONG_SO = True`)
và 04 cho `RUN`. Khoảng 40–60 phút (đọc `SO_GOI_ANH` gói ảnh `test_camera` ≈ 4 GB mỗi gói trên Drive).
Ra: `/kaggle/working/video_benchmark/` (tab Output) và `gdrive:navsim_eval/navtest/<RUN>/video_benchmark/`.
""")
q.md("## Ô 1. Cấu hình")
q.code(rf"""
import os, re, io, sys, json, time, glob, shutil, zipfile, tarfile, subprocess, csv
import numpy as np

REPO = "{REPO}"
FEAT_VER = "{FEAT_VER}"
RUN = "f3_v1"
CHINH = "mo_hinh_ts"              # phương án chính; chưa có (chưa chạy 03 với TRONG_SO) thì tự dùng mo_hinh_lam1
SO_CANH_TOT = 5                   # nhóm lai_tot: số cảnh (mỗi cảnh một tình huống)
SO_CANH_MOI_NHOM = 2              # các nhóm còn lại
SO_GOI_ANH = 3                    # số gói test_camera (≈ 4 GB) đọc để lấy ảnh thật 3 cam
FPS = 10
SRC_RAW = "gdrive:navsim_raw"
SRC_FEAT = f"gdrive:navsim_feat/{{FEAT_VER}}"
EVAL = f"gdrive:navsim_eval/navtest/{{RUN}}"
DST = f"{{EVAL}}/video_benchmark"
NAVTEST_YAML = ("https://raw.githubusercontent.com/autonomousvision/navsim/v1.1/navsim/planning/script/config/"
                "common/train_test_split/scene_filter/navtest.yaml")
RCLONE, CONF = "/tmp/rclone", "/tmp/rclone.conf"
CODE = "/tmp/code"
WORK = "/tmp/vbm"
META_DIR = f"{{WORK}}/meta"
ANH = f"{{WORK}}/anh"
MAPS_ROOT = "/tmp/maps/nuplan-maps-v1.0"
OUT = "/kaggle/working/video_benchmark" if os.path.isdir("/kaggle/working") else f"{{WORK}}/out"
HW = (1000, 1600)                 # khung video (cao, rộng) = khung của compare_viz.render_v1
N_WORKER = os.cpu_count() or 4
for d in (WORK, ANH, OUT, f"{{WORK}}/ket_qua"):
    os.makedirs(d, exist_ok=True)
print("CPU:", N_WORKER, "| run:", RUN, "| ffmpeg:", shutil.which("ffmpeg") or "không có (dùng OpenCV)", "| ra:", OUT)
""")
q.md("## Ô 2. Cài rclone")
q.code(RCLONE_CELL)
q.md(CONF_MD)
q.code(CONF_CELL)
q.md("## Ô 4. Lấy code từ GitHub")
q.code(REPO_CELL + r"""
from prep import build, meta
from prep import scene_viz as V
from prep import v2_viz as W
from prep import compare_viz as S
from IPython.display import Image as IImage, Video, display
""" + TRICH_META_FN)
q.md("""## Ô 5. Kết quả của notebook 03 + 04
Quỹ đạo (`du_doan.npz`) và điểm từng cảnh (`ket_qua/<phương án>.csv`) của `RUN`.""")
q.code(r"""
assert rclone("copyto", f"{EVAL}/du_doan.npz", f"{WORK}/du_doan.npz").returncode == 0, f"thiếu {EVAL}/du_doan.npz: chạy notebook 03"
D = {}
for m in ("nguoi_lai", "van_toc_khong_doi", "mo_hinh_lam0", "mo_hinh_lam1", "mo_hinh_ts"):
    if rclone("copyto", f"{EVAL}/ket_qua/{m}.csv", f"{WORK}/ket_qua/{m}.csv").returncode == 0:
        D[m] = W.doc_v1(f"{WORK}/ket_qua/{m}.csv")
for m in ("nguoi_lai", "mo_hinh_lam0", "mo_hinh_lam1"):
    assert m in D, f"thiếu {EVAL}/ket_qua/{m}.csv: chạy notebook 04"
if CHINH not in D:
    print(f"chưa có {CHINH} (chạy notebook 03 với TRONG_SO = True rồi notebook 04) → dùng mo_hinh_lam1")
    CHINH = "mo_hinh_lam1"
PR = np.load(f"{WORK}/du_doan.npz", allow_pickle=False)
IP = {t: i for i, t in enumerate(PR["token"].tolist())}
TOK = [t for t in PR["token"].tolist() if all(t in D[m] for m in D)]
ip = [IP[t] for t in TOK]
COT = ["NC", "DAC", "TTC", "EP", "score"]
M = {m: np.array([[D[m][t].get(c, np.nan) for c in COT] for t in TOK]) for m in D}
TR = {m: PR[m][ip] for m in D}
GT = TR["nguoi_lai"]
V0 = TR["van_toc_khong_doi"][:, 0, 0] / 0.5 if "van_toc_khong_doi" in TR else np.full(len(TOK), np.nan)
TEN = {"nguoi_lai": "người lái", "van_toc_khong_doi": "vận tốc không đổi", "mo_hinh_lam0": "λ = 0 (chỉ ⑦)",
       "mo_hinh_lam1": "λ = 1 (mặc định)", "mo_hinh_ts": "mô hình cuối (dò 09)"}
if CHINH == "mo_hinh_lam1":
    TEN["mo_hinh_lam1"] = "mô hình (λ = 1)"
MAU_PA = {"nguoi_lai": S.MAU["nguoi_lai"], "mo_hinh_lam0": V.MAU["lam0"], "mo_hinh_lam1": S.MAU["a"]}
MAU_PA[CHINH] = S.MAU["b"]
so = lambda n: f"{n:,}".replace(",", " ")
print(f"{so(len(TOK))} cảnh | phương án chính: {CHINH}")
for m in D:
    print(f"  {m:20s} PDMS {100 * M[m][:, 4].mean():5.1f} | NC {100 * M[m][:, 0].mean():5.1f} | DAC {100 * M[m][:, 1].mean():5.1f}")
""")
q.md("""## Ô 6. Hình benchmark
- `benchmark.png`: PDMS của mô hình so với số công bố (bài báo NAVSIM và WoTE) và người lái, kèm điểm từng tiêu chí.
- `tinh_huong.png`: PDMS theo tình huống (người lái, λ = 1, mô hình cuối).""")
q.code(r"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

CONG_BO = {"Constant Velocity": (68.0, 57.8, 50.0, 100, 19.4, 20.6), "Ego Status MLP": (93.0, 77.3, 83.6, 100, 62.8, 65.6),
           "TransFuser": (97.7, 92.8, 92.8, 100, 79.2, 84.0), "WoTE": (98.5, 96.8, 94.9, 99.9, 81.9, 88.3),
           "Human (công bố)": (100, 100, 100, 99.9, 87.5, 94.8)}
COT_BM = ["NC", "DAC", "TTC", "C", "EP", "PDMS"]
tb = lambda m, c: 100 * np.nanmean([D[m][t].get("score" if c == "PDMS" else c, np.nan) for t in TOK])
CUA_BAN = [m for m in ("mo_hinh_lam0", "mo_hinh_lam1", CHINH) if m in D]
CUA_BAN = list(dict.fromkeys(CUA_BAN))
HANG = [(k, v, "#adb5bd", False) for k, v in CONG_BO.items()]
HANG += [(f"{RUN} · {TEN[m]}", tuple(tb(m, c) for c in COT_BM), MAU_PA[m], True) for m in CUA_BAN]
HANG.sort(key=lambda h: -h[1][-1])                   # cao nhất ở trên, bảng bên phải cùng thứ tự

fig = plt.figure(figsize=(16, 10), dpi=100)
fig.text(0.02, 0.965, f"Benchmark NAVSIM v1 · navtest ({so(len(TOK))} cảnh) · PDMS (cao hơn = tốt hơn)", fontsize=17, weight="bold")
fig.text(0.02, 0.93, "xám = số đã công bố (bài báo NAVSIM, WoTE) · màu = mô hình của bạn, chấm bằng script chính thức của navsim",
         fontsize=11, color="#495057")
ax = fig.add_axes([0.25, 0.08, 0.33, 0.8])
y = np.arange(len(HANG))
ax.barh(y, [h[1][-1] for h in HANG], color=[h[2] for h in HANG], edgecolor=["k" if h[3] else "none" for h in HANG])
for yy, h in zip(y, HANG):
    ax.text(h[1][-1] + 0.8, yy, f"{h[1][-1]:.1f}", va="center", fontsize=12, weight="bold" if h[3] else "normal")
ax.set_yticks(y); ax.set_yticklabels([h[0] for h in HANG], fontsize=11)
for lab, h in zip(ax.get_yticklabels(), HANG):
    lab.set_weight("bold" if h[3] else "normal")
ax.set_xlim(0, 105); ax.set_ylim(len(HANG) - 0.5, -1.5); ax.set_xlabel("PDMS")
ax.spines[["top", "right"]].set_visible(False)
at = fig.add_axes([0.61, 0.08, 0.38, 0.8]); at.axis("off")
at.set_xlim(0, len(COT_BM)); at.set_ylim(len(HANG) - 0.5, -1.5)
for j, c in enumerate(COT_BM):
    at.text(j + 0.5, -1, c, ha="center", va="center", fontsize=12, weight="bold")
for i, h in enumerate(HANG):
    for j, v in enumerate(h[1]):
        at.text(j + 0.5, i, f"{v:.1f}", ha="center", va="center", fontsize=11.5, color="k" if h[3] else "#495057",
                weight="bold" if h[3] else "normal")
    if h[3]:
        at.axhspan(i - 0.45, i + 0.45, color=h[2], alpha=0.15)
fig.text(0.99, 0.03, "NC không va chạm · DAC trong mặt đường · TTC không quá gần · C êm · EP tiến độ (×100)", fontsize=10,
         color="#495057", ha="right")
fig.savefig(f"{OUT}/benchmark.png", dpi=100); plt.close(fig)

def nhom_tinh_huong():
    v, x, yy = V0, GT[:, -1, 0], GT[:, -1, 1]
    return {"đang chạy rồi dừng": (v > 3) & (x < 8), "xuất phát": (v < .5) & (x > 4), "chậm (0.5–5 m/s)": (v >= .5) & (v < 5),
            "vừa (5–10 m/s)": (v >= 5) & (v < 10), "nhanh (> 10 m/s)": v >= 10, "đi thẳng": np.abs(yy) < 1,
            "rẽ nhẹ (1–5 m)": (np.abs(yy) >= 1) & (np.abs(yy) < 5), "rẽ trái gắt (> 5 m)": yy > 5,
            "rẽ phải gắt (> 5 m)": yy < -5}
TH = nhom_tinh_huong()
PA_TH = list(dict.fromkeys(["nguoi_lai", "mo_hinh_lam1", CHINH]))
fig, ax = plt.subplots(figsize=(16, 10), dpi=100)
x = np.arange(len(TH)); w = 0.8 / len(PA_TH)
for j, m in enumerate(PA_TH):
    val = [100 * M[m][msk, 4].mean() if msk.any() else np.nan for msk in TH.values()]
    ax.bar(x + (j - (len(PA_TH) - 1) / 2) * w, val, w, color=MAU_PA[m], label=TEN[m])
    for xx, vv in zip(x, val):
        ax.text(xx + (j - (len(PA_TH) - 1) / 2) * w, vv + 0.6, f"{vv:.0f}", ha="center", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels([f"{k}\n({so(int(m.sum()))} cảnh)" for k, m in TH.items()], fontsize=10)
ax.set_ylim(min(50, 5 * np.floor(np.nanmin([100 * M[m][msk, 4].mean() for m in PA_TH for msk in TH.values() if msk.any()]) / 5) - 5), 104)
ax.set_ylabel("PDMS"); ax.legend(fontsize=11, loc="upper center", ncol=len(PA_TH))
ax.spines[["top", "right"]].set_visible(False)
ax.set_title(f"PDMS theo tình huống · {RUN} · navtest", fontsize=16, weight="bold", loc="left")
fig.tight_layout(); fig.savefig(f"{OUT}/tinh_huong.png", dpi=100); plt.close(fig)
for p in ("benchmark.png", "tinh_huong.png"):
    display(IImage(f"{OUT}/{p}", width=1100))
""")
q.md("""## Ô 7. Chọn cảnh
Mỗi log nằm trọn trong một gói ảnh `test_camera`. Chọn `SO_GOI_ANH` gói có nhiều cảnh ứng viên nhất, rồi trong mỗi nhóm
chọn xoay vòng theo tình huống để thấy đủ loại.""")
q.code(r"""
txt = subprocess.run(["curl", "-fsSL", NAVTEST_YAML], text=True, capture_output=True, check=True).stdout
sf = meta.parse_scene_filter(txt)
PKL = trich_metadata(f"{SRC_RAW}/logs/openscene_metadata_test.tgz", set(sf["log_names"]), META_DIR)
REC, ERR = build.collect_scenes(PKL, set(TOK), workers=N_WORKER)
R = {r["token"]: r for r in REC}
done = rclone("lsf", "-R", "--files-only", "--include", "done.json", SRC_FEAT).stdout.split()
GOI = sorted(p.rsplit("/", 1)[0] for p in done if p.startswith("test_camera/"))
rclone("copy", SRC_FEAT, "/tmp/feat_txt", "--include", "test_camera/*/CAM_F0.txt", "--transfers", "16")
AVAIL = build.read_avail({g: f"/tmp/feat_txt/{g}/CAM_F0.txt" for g in GOI if os.path.exists(f"/tmp/feat_txt/{g}/CAM_F0.txt")})
goi_cua = np.array([AVAIL.get(R[t]["keys"]["CAM_F0"][0], ("",))[0] if t in R else "" for t in TOK])

TH_KHO = ["rẽ trái gắt (> 5 m)", "rẽ phải gắt (> 5 m)", "xuất phát", "đang chạy rồi dừng", "nhanh (> 10 m/s)"]
th = np.full(len(TOK), -1)
for j in reversed(range(len(TH_KHO))):          # cảnh thuộc nhiều tình huống: lấy tình huống đứng trước trong TH_KHO
    th[TH[TH_KHO[j]]] = j
C_, L1, L0, H = M[CHINH], M["mo_hinh_lam1"], M["mo_hinh_lam0"], M["nguoi_lai"]
nguoi_tot = H[:, 4] >= 0.9
NHOM = {"lai_tot": ((C_[:, 4] >= 0.95) & (th >= 0), SO_CANH_TOT, "Mô hình lái tốt (PDMS ≥ 0.95) ở tình huống khó"),
        "world_model_sua": ((L0[:, 4] <= .2) & (L1[:, 4] >= .8) & nguoi_tot, SO_CANH_MOI_NHOM,
                            "World model ⑥ sửa lựa chọn sai của ⑦ (λ = 0 sai → λ = 1 đúng)")}
if CHINH != "mo_hinh_lam1":
    NHOM["trong_so_sua"] = ((L1[:, 4] <= .2) & (C_[:, 4] >= .8) & nguoi_tot, SO_CANH_MOI_NHOM,
                            "Trọng số dò (notebook 09) SỬA lỗi của công thức mặc định")
    NHOM["trong_so_hong"] = ((L1[:, 4] >= .8) & (C_[:, 4] <= .2) & nguoi_tot, SO_CANH_MOI_NHOM,
                             "Trọng số dò làm HỎNG cảnh mặc định lái tốt (cái giá phải trả)")
NHOM["va_cham"] = ((C_[:, 0] == 0) & nguoi_tot, SO_CANH_MOI_NHOM, "LỖI còn lại: va chạm (NC = 0), người lái thì không")
NHOM["ra_khoi_duong"] = ((C_[:, 1] == 0) & (C_[:, 0] > 0) & nguoi_tot, SO_CANH_MOI_NHOM, "LỖI còn lại: ra khỏi mặt đường (DAC = 0)")
for k, (m, n, _) in NHOM.items():
    print(f"  {k:16s} {m.sum():5d} cảnh ứng viên (lấy {n})")
def gia_tri(gs):
    return sum(min(n, int((m & np.isin(goi_cua, gs)).sum())) for m, n, _ in NHOM.values())
chon_goi = []
for _ in range(SO_GOI_ANH):
    chon_goi.append(max((g for g in GOI if g not in chon_goi), key=lambda g: gia_tri(chon_goi + [g])))
print("gói ảnh:", [g.split("_")[-1] for g in chon_goi], "| dùng được", gia_tri(chon_goi), "/", sum(n for _, n, _ in NHOM.values()))
rng = np.random.default_rng(0)
CANH, da = [], set()
for k, (m, n, mo_ta) in NHOM.items():
    theo = {}
    for i in rng.permutation(np.flatnonzero(m & np.isin(goi_cua, chon_goi))):
        if TOK[i] not in da:
            theo.setdefault(int(th[i]), []).append(int(i))
    lay = []
    while len(lay) < n and any(theo.values()):
        for g in sorted(theo):
            if theo[g] and len(lay) < n:
                lay.append(theo[g].pop(0))
    for i in lay:
        CANH.append((k, mo_ta, i)); da.add(TOK[i])
ten_th = lambda i: ", ".join(k for k, m in TH.items() if m[i]) or "—"
print(len(CANH), "cảnh:"); [print(f"  {k:16s} {TOK[i]} | {ten_th(i)}") for k, _, i in CANH]
""")
q.md("""## Ô 8. Lấy ảnh thật 3 cam (L0, F0, R0) của các cảnh đã chọn
Đọc thẳng từng gói `.tgz` trên Drive, chỉ giữ ảnh 3 cam của khung t … t + 4 s (27 ảnh mỗi cảnh). Mỗi gói ≈ 4 GB, vài phút.""")
q.code(r"""
FR = {}
for log in sorted({R[TOK[i]]["log"] for _, _, i in CANH}):
    frames = meta.load_pickle(f"{META_DIR}/{log}.pkl")
    for _, _, i in CANH:
        if R[TOK[i]]["log"] == log:
            FR[TOK[i]] = V.scene_frames(frames, TOK[i])
can = {}
for _, _, i in CANH:
    fl = FR[TOK[i]]
    if fl is None:
        continue
    for f in fl[meta.CUR:meta.CUR + 9]:
        for c in S.CAMS:
            if c in f["cams"]:
                can[(c, meta.frame_key(f, c))] = goi_cua[i]
for g in chon_goi:
    can_g = {k for k, gg in can.items() if gg == g}
    if not can_g:
        continue
    t0, n = time.time(), 0
    unz = ["pigz", "-dc"] if shutil.which("pigz") else ["gzip", "-dc"]
    p1 = subprocess.Popen([RCLONE, "--config", CONF, "cat", f"{SRC_RAW}/{g}.tgz", "--buffer-size", "64M"], stdout=subprocess.PIPE)
    p2 = subprocess.Popen(unz, stdin=p1.stdout, stdout=subprocess.PIPE, bufsize=1 << 20)
    p1.stdout.close()
    with tarfile.open(fileobj=p2.stdout, mode="r|") as tf:
        for m in tf:
            parts = m.name.split("/")
            if not (m.isfile() and len(parts) >= 3 and parts[-2] in S.CAMS):
                continue
            k = (parts[-2], f"{parts[-3]}/{parts[-1].rsplit('.', 1)[0]}")
            if k in can_g:
                os.makedirs(f"{ANH}/{parts[-2]}/{parts[-3]}", exist_ok=True)
                with open(f"{ANH}/{parts[-2]}/{parts[-3]}/{parts[-1]}", "wb") as f:
                    shutil.copyfileobj(tf.extractfile(m), f)
                n += 1
                if n == len(can_g):
                    break
    p2.kill(); p1.kill(); p2.wait(); p1.wait()
    print(f"{g.split('/')[-1]}: {n}/{len(can_g)} ảnh, {time.time() - t0:.0f} s", flush=True)
""")
q.md("## Ô 9. Bản đồ nuPlan")
q.code(r"""
if not os.path.exists(f"{MAPS_ROOT}/nuplan-maps-v1.0.json"):
    assert rclone("copyto", f"{SRC_RAW}/maps/nuplan-maps-v1.1.zip", "/tmp/maps.zip").returncode == 0
    with zipfile.ZipFile("/tmp/maps.zip") as z:
        z.extractall("/tmp/maps")
    os.remove("/tmp/maps.zip")
MAPS = V.MapLayers(MAPS_ROOT, {fl[meta.CUR]["map_location"] for fl in FR.values() if fl is not None})
""")
q.md("""## Ô 10. Dựng video
Video tổng hợp: thẻ mở đầu → hình benchmark → điểm theo tình huống → từng nhóm cảnh (có thẻ tiêu đề) → thẻ kết luận.
Mỗi cảnh ≈ 6 s: 1 s đứng ở t → 4 s chạy (10 khung/s) → 1 s đứng ở t + 4 s. Camera đổi ảnh mỗi 0.5 s (ảnh thật 2 Hz).
Mỗi cảnh cũng được ghi thành một file mp4 + png riêng.""")
q.code(r"""
LENH = ["rẽ trái", "đi thẳng", "rẽ phải", "không rõ"]
COT_HIEN = ["NC", "DAC", "TTC", "EP", "PDMS"]
bang = lambda m, i: dict(zip(COT_HIEN, M[m][i]))
tong = V.Mp4Writer(f"{OUT}/benchmark_{RUN}.mp4", FPS)
def them(frames):
    for f in frames:
        tong.add(f if f.shape[:2] == HW else W.dat_vao_khung(f, HW))
anh_png = lambda p: np.asarray(Image.open(p).convert("RGB"))

mau_chu = {"nguoi_lai": "khung xanh lá nét đứt", "mo_hinh_lam0": "khung cam nét đứt", "mo_hinh_lam1": "khung tím nét đứt"}
mau_chu[CHINH] = "hộp đỏ đặc"
chu_them = {"mo_hinh_lam0": " · chỉ ở nhóm world_model_sua"}
mo_dau = (f"Video benchmark · NAVSIM v1 · navtest\n\nmô hình {RUN} · 3 camera (trái trước, trước, phải trước)\n"
          f"phương án chính: {TEN[CHINH]} · PDMS {100 * C_[:, 4].mean():.1f}\n\n"
          + "\n".join(f"{mau_chu[m]} = {TEN[m]}{chu_them.get(m, '')}"
                      for m in dict.fromkeys(["nguoi_lai", "mo_hinh_lam0", "mo_hinh_lam1", CHINH]))
          + "\n\nphát lại 4 s với bộ chấm chính thức · xe khác đi đúng như dữ liệu đã ghi")
them([W.the_chu(mo_dau, HW, 20)] * (FPS * 5))
them([anh_png(f"{OUT}/benchmark.png")] * (FPS * 6))
them([anh_png(f"{OUT}/tinh_huong.png")] * (FPS * 5))

nhom_truoc, t0 = None, time.time()
for stt, (k, mo_ta, i) in enumerate(CANH):
    tok, fl = TOK[i], FR[TOK[i]]
    if fl is None:
        print("bỏ", tok, "(không đủ 14 khung)"); continue
    imgs = {c: {} for c in S.CAMS}
    for f in fl[meta.CUR:meta.CUR + 9]:
        for c in S.CAMS:
            if c in f["cams"]:
                p = f"{ANH}/{c}/{f['log_name']}/{os.path.basename(f['cams'][c]['data_path'])}"
                if os.path.exists(p):
                    imgs[c][meta.frame_key(f, c)] = anh_png(p)
    pa = ["nguoi_lai"] + (["mo_hinh_lam0"] if k == "world_model_sua" else []) + ["mo_hinh_lam1", CHINH]
    pa = list(dict.fromkeys(pa))
    trajs = {TEN[m]: (TR[m][i], MAU_PA[m], "dac" if m == CHINH else "vien") for m in pa}
    hang = [(TEN[m], MAU_PA[m], bang(m, i)) for m in pa]
    lenh = LENH[int(np.argmax(R[tok]["ego"][4:8]))]
    loi = [f"{TEN[m]}: {S.NGUYEN_NHAN_V1[S.nguyen_nhan_v1(M[m][i:i + 1])[0]]}" for m in pa[1:] if M[m][i, 4] < .5]
    ghi = [f"cảnh {tok} · {fl[meta.CUR]['map_location']} · v = {V0[i]:.1f} m/s · lệnh lái: {lenh}",
           f"tình huống: {ten_th(i)}",
           "lỗi chính: " + ("; ".join(loi) if loi else "không (mọi mô hình ≥ 0.5)"),
           " · ".join(f"{mau_chu[m]} = {TEN[m]}" for m in pa),
           "phát lại 4 s: xe khác đi đúng như dữ liệu đã ghi (không phản ứng theo xe mình)"]
    geoms = MAPS.local(fl[meta.CUR]["map_location"], meta.pose_se2(fl[meta.CUR]))
    khung = S.render_v1(fl, trajs, COT_HIEN, hang, imgs, geoms, fps=FPS, title=f"[{k}] {mo_ta}", ghi_chu=ghi,
                        tieu_de_bang="Điểm NAVSIM v1 của cảnh này (1 = đạt, 0 = trượt)")
    V.write_video(khung, f"{OUT}/{stt:02d}_{k}_{tok}.mp4", FPS)
    Image.fromarray(khung[int(FPS * 1.0) + 15]).save(f"{OUT}/{stt:02d}_{k}_{tok}.png")
    if k != nhom_truoc:
        m = NHOM[k][0]
        them([W.the_chu(f"{mo_ta}\n\n{so(int(m.sum()))} cảnh như vậy trên {so(len(TOK))} ({100 * m.mean():.1f} %)", HW)]
             * (FPS * 2))
        nhom_truoc = k
    them(khung)
    print(f"  {stt + 1}/{len(CANH)} {k:16s} {tok} | ảnh {sum(len(v) for v in imgs.values())}/27 | {time.time() - t0:.0f} s",
          flush=True)

ds_th = sorted(((100 * C_[m, 4].mean(), k) for k, m in TH.items() if m.sum() >= 50))
ket = (f"Kết luận · {RUN} · {TEN[CHINH]}\n\n"
       f"PDMS {100 * C_[:, 4].mean():.1f} trên {so(len(TOK))} cảnh navtest "
       f"(TransFuser 84.0 · WoTE 88.3 · người lái {100 * H[:, 4].mean():.1f})\n"
       f"va chạm (NC < 1): {so(int((C_[:, 0] < 1).sum()))} cảnh ({100 * (C_[:, 0] < 1).mean():.1f} %) · "
       f"ra khỏi đường (DAC = 0): {so(int((C_[:, 1] == 0).sum()))} cảnh ({100 * (C_[:, 1] == 0).mean():.1f} %)\n"
       f"tốt nhất: " + ", ".join(f"{k} {v:.1f}" for v, k in ds_th[::-1][:2]) + "\n"
       f"khó nhất: " + ", ".join(f"{k} {v:.1f}" for v, k in ds_th[:2]))
them([W.the_chu(ket, HW, 19)] * (FPS * 6))
tong.close()
print(ket)
print("xong:", f"{sum(os.path.getsize(p) for p in glob.glob(f'{OUT}/*') if os.path.isfile(p)) / 1e6:.1f} MB")
""")
q.md("## Ô 11. Xem và lưu lên Drive")
q.code(r"""
r = rclone("copy", OUT, DST)
print("đã lưu lên Drive:" if r.returncode == 0 else r.stderr[-300:], DST)
dau = {}
for p in sorted(glob.glob(f"{OUT}/[0-9][0-9]_*.png")):
    dau.setdefault(os.path.basename(p)[3:].rsplit("_", 1)[0], p)
for p in dau.values():
    print(os.path.basename(p)); display(IImage(p, width=1200))
display(Video(f"{OUT}/benchmark_{RUN}.mp4", embed=True, width=1200))
""")
q.save("10_video_benchmark.ipynb", gpu=False)


# ============================================================================= 11
o = NB()
o.md(r"""
# 11. Đo lỗi "bỏ rẽ": lệnh là rẽ mà mô hình đi thẳng (Kaggle, CPU)

Ví dụ: cảnh `43162b00fe4550b8`. Lệnh lái "rẽ phải", người lái vào làn rẽ phải, mô hình đi thẳng và cắt qua đảo giao thông
(DAC = 0, PDMS = 0). Notebook này **không train, không chấm lại**: đọc kết quả notebook 03 + 04 (navtest) và 09 (val) để trả lời:

1. **Lệnh lái có đáng tin không?** Lệnh "rẽ" mà người lái đi thẳng bao nhiêu lần (lệnh nhiễu thì ép mô hình nghe lệnh sẽ hại).
2. **Lỗi khi rẽ thuộc loại nào, mất bao nhiêu điểm?** Trong các cảnh rẽ gắt có lệnh đúng, phân loại quỹ đạo của mô hình:

| Loại | Nghĩa | Cách sửa phù hợp |
|---|---|---|
| **bỏ rẽ (đi thẳng)**, **rẽ ngược** | mô hình không nghe lệnh | điều kiện "khớp lệnh" trong công thức chọn (không train), hoặc đưa lệnh vào mạnh hơn (train lại) |
| **rẽ nhưng ra khỏi đường** | có rẽ nhưng đặt xe lệch ngang, cắt lề | điều kiện khớp lệnh **không giúp**; cần phân biệt quỹ đạo gần nhau tốt hơn |
| **rẽ nhưng va chạm** | có rẽ nhưng đâm | giống lỗi NC chung |

   "Mất" = số điểm PDMS (toàn navtest) lấy lại được nếu loại lỗi đó được sửa tới mức người lái: **trần**, không thể đạt hết.
3. **Chọn lại có sửa được không?** Trên val (file `diem_val.npz` của notebook 09, có điểm nhãn của cả 256 quỹ đạo):
   ở các cảnh bỏ rẽ, top-16 hiện tại có sẵn quỹ đạo **khớp lệnh và tốt** không. Có → bước 2 (thêm điều kiện khớp lệnh,
   dò trọng số) đáng làm. Không → lỗi nằm ở ⑦, phải train lại.

Ngưỡng (đổi ở Ô 1): rẽ gắt = người lái lệch > `GAT` = 5 m sau 4 s; mô hình "đi thẳng" = lệch về phía lệnh < `THANG` = 2 m.
Cảnh không có đặc trưng ảnh (notebook 03 thay bằng vận tốc không đổi) bị loại khỏi phép đếm.

**Chuẩn bị:** Accelerator **None (CPU)**, Internet **On**, secret `RCLONE_CONF`. Đã chạy notebook 03, 04 (và 09 cho phần val).
Khoảng 5–10 phút. Ra: `/kaggle/working/do_bo_re/` và `gdrive:navsim_eval/navtest/<RUN>/do_bo_re/`.
""")
o.md("## Ô 1. Cấu hình")
o.code(rf"""
import os, re, io, sys, json, time, glob, shutil, zipfile, tarfile, subprocess, csv
import numpy as np

REPO = "{REPO}"
RUN = "f3_v1"                     # đã đo thêm: "f3_v3"
GAT = 5.0                         # người lái lệch > GAT m (sau 4 s) về phía lệnh = cảnh rẽ gắt
THANG = 2.0                       # mô hình lệch về phía lệnh < THANG m = đi thẳng (bỏ rẽ)
KIEM = "43162b00fe4550b8"         # cảnh đã thấy trong video notebook 10: phải được đếm là "bỏ rẽ"
SO_VI_DU = 12
SRC_RAW = "gdrive:navsim_raw"
EVAL = f"gdrive:navsim_eval/navtest/{{RUN}}"
VAL = f"gdrive:navsim_eval/chon_trong_so/{{RUN}}"
DST = f"{{EVAL}}/do_bo_re"
NAVTEST_YAML = ("https://raw.githubusercontent.com/autonomousvision/navsim/v1.1/navsim/planning/script/config/"
                "common/train_test_split/scene_filter/navtest.yaml")
RCLONE, CONF = "/tmp/rclone", "/tmp/rclone.conf"
CODE = "/tmp/code"
WORK = "/tmp/bo_re"
META_DIR = f"{{WORK}}/meta"
OUT = "/kaggle/working/do_bo_re" if os.path.isdir("/kaggle/working") else f"{{WORK}}/out"
N_WORKER = os.cpu_count() or 4
for d in (WORK, OUT, f"{{WORK}}/ket_qua"):
    os.makedirs(d, exist_ok=True)
print("CPU:", N_WORKER, "| run:", RUN, "| ra:", OUT)
""")
o.md("## Ô 2. Cài rclone")
o.code(RCLONE_CELL)
o.md(CONF_MD)
o.code(CONF_CELL)
o.md("## Ô 4. Lấy code từ GitHub")
o.code(REPO_CELL + r"""
from prep import build, meta
from prep import v2_viz as W
from wmad import lenh_lai as L
from wmad import chon_trong_so as T
from IPython.display import Image as IImage, display
""" + TRICH_META_FN)
o.md("""## Ô 5. navtest: quỹ đạo (notebook 03), điểm từng cảnh (notebook 04), lệnh lái (metadata)""")
o.code(r"""
assert rclone("copyto", f"{EVAL}/du_doan.npz", f"{WORK}/du_doan.npz").returncode == 0, f"thiếu {EVAL}/du_doan.npz: chạy notebook 03"
D = {}
for m in ("nguoi_lai", "mo_hinh_lam1", "mo_hinh_ts"):
    if rclone("copyto", f"{EVAL}/ket_qua/{m}.csv", f"{WORK}/ket_qua/{m}.csv").returncode == 0:
        D[m] = W.doc_v1(f"{WORK}/ket_qua/{m}.csv")
assert "nguoi_lai" in D and "mo_hinh_lam1" in D, f"thiếu {EVAL}/ket_qua/*.csv: chạy notebook 04"
PA = [m for m in ("mo_hinh_lam1", "mo_hinh_ts") if m in D]
TEN = {"mo_hinh_lam1": "λ = 1 (mặc định)", "mo_hinh_ts": "mô hình cuối (dò 09)"}
PR = np.load(f"{WORK}/du_doan.npz", allow_pickle=False)
tok_all = PR["token"].tolist()

txt = subprocess.run(["curl", "-fsSL", NAVTEST_YAML], text=True, capture_output=True, check=True).stdout
sf = meta.parse_scene_filter(txt)
PKL = trich_metadata(f"{SRC_RAW}/logs/openscene_metadata_test.tgz", set(sf["log_names"]), META_DIR)
REC, ERR = build.collect_scenes(PKL, set(tok_all), workers=N_WORKER)
EGO = {r["token"]: r["ego"] for r in REC}
idx = [i for i, t in enumerate(tok_all) if t in EGO and all(t in D[m] for m in D)]
co_anh = ~np.all(np.isclose(PR["mo_hinh_lam1"][idx], PR["van_toc_khong_doi"][idx], atol=1e-4), axis=(1, 2))
idx = [i for i, c in zip(idx, co_anh) if c]
TOK = [tok_all[i] for i in idx]
N = len(TOK)
CMD = L.lenh(np.stack([EGO[t] for t in TOK]))
TR = {m: PR[m][idx] for m in ["nguoi_lai"] + PA}
Y4 = {m: TR[m][:, -1, 1] for m in TR}
DIEM = {m: np.array([[D[m][t].get(c, np.nan) for c in ("NC", "DAC", "score")] for t in TOK]) for m in D}
so = lambda n: f"{n:,}".replace(",", " ")
print(f"{so(len(tok_all))} cảnh navtest | {so(len(EGO))} có metadata | bỏ {so(int((~co_anh).sum()))} cảnh không có ảnh "
      f"| còn {so(N)} cảnh")
print("lệnh lái:", {L.TEN_LENH[k]: so(int((CMD == k).sum())) for k in range(4)})
print("PDMS:", {m: round(100 * DIEM[m][:, 2].mean(), 1) for m in D})
""")
o.md("""## Ô 6. Lệnh lái có đáng tin không
Mỗi hàng là một lệnh, mỗi cột là việc người lái thật làm trong 4 s (lệch ngang > 5 m = gắt, 1–5 m = nhẹ).
Lệnh "rẽ" mà người lái đi thẳng nhiều → lệnh nhiễu (thường do lệnh đã báo rẽ từ xa, chỗ rẽ nằm sau 4 s):
khi đó ép mô hình nghe lệnh sẽ làm hỏng các cảnh đang đúng.""")
o.code(r"""
B = L.bang_lenh(CMD, Y4["nguoi_lai"], GAT, 1.0)
print(f"{'lệnh':10s}" + "".join(f"{c:>11s}" for c in L.NGUOI) + f"{'tổng':>9s}")
for k in range(4):
    if B[k].sum():
        print(f"{L.TEN_LENH[k]:10s}" + "".join(f"{so(int(v)):>6s} {100 * v / B[k].sum():3.0f}%" for v in B[k]) + f"{so(int(B[k].sum())):>9s}")
lenh_re = np.isin(CMD, (0, 2))
NHIEU = float((np.abs(Y4["nguoi_lai"][lenh_re]) <= 1.0).mean()) if lenh_re.any() else float("nan")
gat_nguoi = np.abs(Y4["nguoi_lai"]) > GAT
dung_huong = L.canh_re(CMD, Y4["nguoi_lai"], GAT)
print(f"\nlệnh rẽ mà người lái đi thẳng (|y| ≤ 1 m): {100 * NHIEU:.1f} %")
print(f"người lái rẽ gắt: {so(int(gat_nguoi.sum()))} cảnh, lệnh đúng hướng ở {100 * dung_huong.sum() / max(1, gat_nguoi.sum()):.1f} %"
      f" → {so(int(dung_huong.sum()))} 'cảnh rẽ gắt có lệnh' dùng để đếm bỏ rẽ")
""")
o.md("""## Ô 7. Trên navtest: mô hình làm gì ở các cảnh rẽ gắt có lệnh
Điểm là điểm chính thức của notebook 04. Mỗi phương án một bảng. Thêm: các cảnh DAC = 0 chia theo nguồn gốc,
và chiều ngược lại (lệnh thẳng, người đi thẳng mà mô hình tự rẽ gắt).""")
o.code(r"""
KQ = {}
for m in PA:
    nc, dac, p = DIEM[m][:, 0], DIEM[m][:, 1], DIEM[m][:, 2]
    loai = L.phan_loai(CMD, Y4["nguoi_lai"], Y4[m], nc, dac, GAT, THANG)
    th = L.tong_hop(loai, p, DIEM["nguoi_lai"][:, 2], N)
    KQ[m] = {"loai": loai, "tong_hop": th, "dac0": L.tach_dac0(loai, dac),
             "tu_re": int(L.tu_re(CMD, Y4["nguoi_lai"], Y4[m], GAT).sum())}
    n_re = int((loai != "").sum())
    print(f"== {m} ({TEN[m]}) · {so(n_re)} cảnh rẽ gắt có lệnh")
    print(f"   {'loại':26s} {'cảnh':>6s} {'tỉ lệ':>7s} {'PDMS mô hình':>13s} {'PDMS người':>11s} {'mất (điểm)':>11s}")
    for t, r in th.items():
        print(f"   {t:26s} {so(r['so_canh']):>6s} {100 * r['ty_le']:6.1f}% {100 * r['pdms_mo_hinh']:13.1f} "
              f"{100 * r['pdms_nguoi']:11.1f} {r['mat']:+11.2f}")
    for k, hu in ((0, "trái"), (2, "phải")):
        mm = (CMD == k) & (loai != "")
        bo = mm & np.isin(loai, L.LOAI_BO_RE)
        print(f"   lệnh rẽ {hu}: {so(int(mm.sum()))} cảnh, bỏ rẽ / rẽ ngược {so(int(bo.sum()))} ({100 * bo.sum() / max(1, mm.sum()):.1f} %)")
    print("   DAC = 0 theo nguồn gốc:", KQ[m]["dac0"])
    print(f"   lệnh thẳng, người đi thẳng mà mô hình tự rẽ gắt: {KQ[m]['tu_re']} cảnh")
    if KIEM in TOK:
        i = TOK.index(KIEM)
        print(f"   kiểm tra {KIEM}: lệnh {L.TEN_LENH[CMD[i]]}, người y = {Y4['nguoi_lai'][i]:+.1f} m, "
              f"mô hình y = {Y4[m][i]:+.1f} m → '{loai[i] or 'không phải cảnh rẽ gắt có lệnh'}'")
    print()
CHINH = PA[-1]
L_CHINH = KQ[CHINH]["loai"]
with open(f"{OUT}/canh_bo_re.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["token", "lenh", "loai", "y4_nguoi", *[f"y4_{m}" for m in PA], *[f"pdms_{m}" for m in PA], "pdms_nguoi"])
    for i in np.flatnonzero(L_CHINH != ""):
        w.writerow([TOK[i], L.TEN_LENH[CMD[i]], L_CHINH[i], round(float(Y4["nguoi_lai"][i]), 2),
                    *[round(float(Y4[m][i]), 2) for m in PA], *[round(float(DIEM[m][i, 2]), 3) for m in PA],
                    round(float(DIEM["nguoi_lai"][i, 2]), 3)])
print("đã ghi canh_bo_re.csv (mọi cảnh rẽ gắt có lệnh, kèm loại) theo", CHINH)
""")
o.md("""## Ô 8. Hình
- `phan_tan.png`: mỗi chấm là một cảnh rẽ gắt có lệnh; trục ngang = người lái lệch bao nhiêu, trục dọc = mô hình lệch bao nhiêu.
  Chấm nằm trong dải xám quanh 0 = mô hình đi thẳng (bỏ rẽ).
- `vi_du_bo_re.png`: vài cảnh bỏ rẽ, nhìn từ trên xuống (chỉ quỹ đạo, không có bản đồ).""")
o.code(r"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
MAU_LOAI = dict(zip(L.LOAI, ("#e03131", "#862e9c", "#f08c00", "#1c7ed6", "#2f9e44")))
fig, axs = plt.subplots(1, 2, figsize=(16, 7.5))
for ax, (k, hu) in zip(axs, ((0, "trái"), (2, "phải"))):
    s = L.phia(np.array([k]))[0]
    for t in L.LOAI:
        mm = (CMD == k) & (L_CHINH == t)
        ax.scatter(s * Y4["nguoi_lai"][mm], s * Y4[CHINH][mm], s=7, alpha=0.6, color=MAU_LOAI[t], label=f"{t} ({so(int(mm.sum()))})")
    ax.axhspan(-THANG, THANG, color="#adb5bd", alpha=0.25)
    lim = max(10, float(np.percentile(np.abs(Y4["nguoi_lai"][L_CHINH != ""]), 99)) if (L_CHINH != "").any() else 10)
    ax.plot([0, lim], [0, lim], "k--", lw=0.8)
    ax.set_xlim(GAT - 0.5, lim); ax.set_ylim(-lim / 2, lim)
    ax.set_xlabel(f"người lái lệch về phía {hu} sau 4 s (m)"); ax.set_ylabel(f"mô hình lệch về phía {hu} sau 4 s (m)")
    ax.set_title(f"lệnh rẽ {hu} · {TEN[CHINH]} · dải xám = đi thẳng", fontsize=11)
    ax.legend(fontsize=8.5, loc="upper left")
plt.tight_layout(); plt.savefig(f"{OUT}/phan_tan.png", dpi=100); plt.close()

vd = np.flatnonzero(np.isin(L_CHINH, L.LOAI_BO_RE))
vd = vd[np.argsort(-(DIEM["nguoi_lai"][vd, 2] - DIEM[CHINH][vd, 2]))]
if KIEM in TOK and TOK.index(KIEM) in vd:                 # cảnh đã thấy trong video luôn đứng đầu
    vd = np.r_[TOK.index(KIEM), vd[vd != TOK.index(KIEM)]]
vd = vd[:SO_VI_DU]
if len(vd):
    cot = 6
    fig, axs = plt.subplots(int(np.ceil(len(vd) / cot)), cot, figsize=(3 * cot, 4.2 * int(np.ceil(len(vd) / cot))), squeeze=False)
    MAU = {"nguoi_lai": "#2f9e44", "mo_hinh_lam1": "#7048e8", "mo_hinh_ts": "#e03131"}
    for ax, i in zip(axs.ravel(), vd):
        for m in ["nguoi_lai"] + PA:
            tr = np.r_[np.zeros((1, 3)), TR[m][i]]
            ax.plot(-tr[:, 1], tr[:, 0], "o-", ms=2.5, color=MAU[m], lw=1.6, label={"nguoi_lai": "người lái"}.get(m, TEN.get(m)))
        ax.add_patch(plt.Rectangle((-1, -2.5), 2, 4.9, fc="#868e96", alpha=0.5))
        ax.set_aspect("equal"); ax.set_xlim(-25, 25); ax.set_ylim(-5, 45); ax.set_xlabel("← trái · phải → (m)", fontsize=7)
        ax.set_title(f"{TOK[i][:8]} · lệnh {L.TEN_LENH[CMD[i]]}\nPDMS người {DIEM['nguoi_lai'][i, 2]:.2f} · mô hình {DIEM[CHINH][i, 2]:.2f}",
                     fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in axs.ravel()[len(vd):]:
        ax.axis("off")
    axs.ravel()[0].legend(fontsize=7, loc="lower left")
    plt.tight_layout(); plt.savefig(f"{OUT}/vi_du_bo_re.png", dpi=100); plt.close()
for p in ("phan_tan.png", "vi_du_bo_re.png"):
    if os.path.exists(f"{OUT}/{p}"):
        display(IImage(f"{OUT}/{p}", width=1100))
""")
o.md("""## Ô 9. Trên val: chọn lại có sửa được không (để quyết định bước 2)
Dùng `diem_val.npz` của notebook 09: ⑦ và ⑥ đã chấm **cả 256** quỹ đạo của mỗi cảnh val, và có điểm nhãn (xấp xỉ) cho từng
quỹ đạo. Ở các cảnh bỏ rẽ (phân loại như Ô 7, nhưng bằng nhãn xấp xỉ):
- **top-16 có quỹ đạo khớp lệnh và tốt (PDMS nhãn ≥ 0.8)**: chọn lại là sửa được → bước 2 có cơ hội;
- **vocab có quỹ đạo như vậy** nhưng top-16 không: ⑦ xếp nó quá thấp → phải train lại (hoặc mở rộng top-k);
- **p_im dồn vào quỹ đạo khớp lệnh**: phần bắt chước của ⑦ có "nghe" lệnh không (so với các cảnh rẽ đúng);
- **⑦ đoán DAC của quỹ đạo đã chọn**: ⑦ có biết quỹ đạo đi thẳng đó ra khỏi đường không.
- `tang`: PDMS (×100, toàn val) nếu ở mọi cảnh bỏ rẽ chọn quỹ đạo khớp lệnh tốt nhất trong top-16 (trần của bước 2).""")
o.code(r"""
VAL_KQ = None
if rclone("copyto", f"{VAL}/diem_val.npz", f"{WORK}/diem_val.npz").returncode == 0:
    Z = np.load(f"{WORK}/diem_val.npz", allow_pickle=False)
    DV = T.chuan_bi({k: Z[k] for k in Z.files if k not in ("token", "log")})
    CB = {"mặc định": dict(T.MAC_DINH)}
    if rclone("copyto", f"{VAL}/trong_so_chon.json", f"{WORK}/trong_so_chon.json").returncode == 0:
        J = json.load(open(f"{WORK}/trong_so_chon.json"))
        CB = {"mặc định": J["mac_dinh"], "dò 09": J["trong_so"]}
    cmd_v = L.lenh(DV["ego"])
    y_h = DV["gt"][:, -1, 1].astype(np.float32)
    vy = DV["vocab"][:, -1, 1].astype(np.float32)
    r = np.arange(len(cmd_v))
    VAL_KQ = {}
    print(f"val: {so(len(r))} cảnh | cảnh rẽ gắt có lệnh: {so(int(L.canh_re(cmd_v, y_h, GAT).sum()))} | "
          f"lệnh rẽ mà người đi thẳng: {100 * (np.abs(y_h[np.isin(cmd_v, (0, 2))]) <= 1).mean():.1f} %")
    for ten, ts in CB.items():
        best = T.chon(DV, ts)
        lab = DV["lab"][r, best].astype(np.float32)
        loai = L.phan_loai(cmd_v, y_h, vy[best], lab[:, 0], lab[:, 1], GAT, THANG)
        th = L.tong_hop(loai, DV["P"][r, best], DV["P_nguoi"], len(r))
        bo = np.isin(loai, L.LOAI_BO_RE)
        tran = L.tran_chon_lai(DV["P"], T.top_k_idx(DV, ts), vy, cmd_v, bo, best, THANG)
        kl = L.khoi_luong_khop(DV["lp_im"], vy, cmd_v, THANG)
        dung = loai == L.LOAI[4]
        p_dac = DV["p7"][r, best, 1].astype(np.float32)
        VAL_KQ[ten] = {"tong_hop": th, "tran": tran, "p_im_khop_bo_re": float(kl[bo].mean()) if bo.any() else float("nan"),
                       "p_im_khop_re_dung": float(kl[dung].mean()) if dung.any() else float("nan"),
                       "dac7_bo_re": float(p_dac[bo].mean()) if bo.any() else float("nan"),
                       "dac_nhan_bo_re": float(lab[bo, 1].mean()) if bo.any() else float("nan")}
        v = VAL_KQ[ten]
        print(f"\n== {ten}: {ts}")
        for t, x in th.items():
            print(f"   {t:26s} {so(x['so_canh']):>5s} {100 * x['ty_le']:6.1f}%  mất {x['mat']:+.2f}")
        print(f"   ở {tran['so_canh_bo_re']} cảnh bỏ rẽ: top-{int(ts['top_k'])} có quỹ đạo khớp lệnh {100 * tran['top_k_co_quy_dao_khop_lenh']:.0f} %,"
              f" khớp lệnh và tốt {100 * tran['top_k_co_quy_dao_khop_lenh_va_tot']:.0f} %"
              f" (cả vocab: {100 * tran['vocab_co_quy_dao_khop_lenh_va_tot']:.0f} %)")
        print(f"   p_im dồn vào quỹ đạo khớp lệnh: cảnh bỏ rẽ {v['p_im_khop_bo_re']:.2f} · cảnh rẽ đúng {v['p_im_khop_re_dung']:.2f}")
        print(f"   ⑦ đoán DAC của quỹ đạo đã chọn (cảnh bỏ rẽ): {v['dac7_bo_re']:.2f} · nhãn DAC thật: {v['dac_nhan_bo_re']:.2f}")
        print(f"   trần của bước 2 (chọn quỹ đạo khớp lệnh tốt nhất trong top-k ở mọi cảnh bỏ rẽ): {tran['tang']:+.2f} điểm")
else:
    print(f"không có {VAL}/diem_val.npz (chạy notebook 09) → bỏ phần val")
""")
o.md("""## Ô 10. Kết luận + lưu lên Drive
Quy tắc (ngưỡng ghi rõ, có thể bàn lại):
- trần "bỏ rẽ" trên navtest < 0.3 điểm → hiếm, **ghi vào hạn chế**, không cần bước 2;
- ngược lại, nếu ở val ≥ 50 % cảnh bỏ rẽ có sẵn quỹ đạo khớp lệnh và tốt trong top-k và lệnh rẽ ít nhiễu (< 20 %)
  → **nên làm bước 2** (thêm `w_cmd` vào công thức chọn, dò bằng kiểm định chéo như notebook 09);
- nếu top-k ít khi có quỹ đạo đúng → lỗi ở ⑦, **chọn lại không đủ, cần train lại** (bước 3);
- nếu "rẽ nhưng ra khỏi đường" mất nhiều điểm hơn "bỏ rẽ" → lỗi chính là **đặt xe lệch ngang khi rẽ**, không phải không nghe lệnh.""")
o.code(r"""
th = KQ[CHINH]["tong_hop"]
MAT_BO_RE = sum(th[t]["mat"] for t in L.LOAI_BO_RE)
MAT_LECH = th[L.LOAI[3]]["mat"]
v = (VAL_KQ or {}).get("dò 09") or (VAL_KQ or {}).get("mặc định")
SUA_DUOC = v["tran"]["top_k_co_quy_dao_khop_lenh_va_tot"] if v else float("nan")
dong = [f"{TEN[CHINH]}: bỏ rẽ / rẽ ngược {so(sum(th[t]['so_canh'] for t in L.LOAI_BO_RE))} cảnh, trần {MAT_BO_RE:+.2f} điểm PDMS; "
        f"rẽ nhưng ra khỏi đường {so(th[L.LOAI[3]]['so_canh'])} cảnh, trần {MAT_LECH:+.2f} điểm; lệnh rẽ nhiễu {100 * NHIEU:.0f} %"]
if MAT_BO_RE < 0.3:
    KET_LUAN = "BỎ RẼ HIẾM: ghi vào phần hạn chế, không cần bước 2"
elif v is None:
    KET_LUAN = "BỎ RẼ ĐÁNG KỂ, nhưng thiếu dữ liệu val (chạy notebook 09) để biết chọn lại có sửa được không"
elif SUA_DUOC >= 0.5 and NHIEU < 0.2:
    KET_LUAN = f"NÊN LÀM BƯỚC 2: {100 * SUA_DUOC:.0f} % cảnh bỏ rẽ (val) có sẵn quỹ đạo khớp lệnh và tốt trong top-k"
elif SUA_DUOC < 0.5:
    KET_LUAN = f"LỖI Ở ⑦: chỉ {100 * SUA_DUOC:.0f} % cảnh bỏ rẽ có quỹ đạo đúng trong top-k → chọn lại không đủ, cần train lại (bước 3)"
else:
    KET_LUAN = f"CÓ THỂ THỬ BƯỚC 2 NHƯNG RỦI RO: lệnh rẽ nhiễu {100 * NHIEU:.0f} %, kiểm định chéo sẽ quyết định"
if MAT_LECH > MAT_BO_RE:
    dong.append("lưu ý: 'rẽ nhưng ra khỏi đường' mất nhiều điểm hơn 'bỏ rẽ' → lỗi chính khi rẽ là đặt xe lệch ngang, "
                "điều kiện khớp lệnh không sửa được phần này")
print("\n".join(dong)); print("==>", KET_LUAN)

ket_qua = {"run": RUN, "gat": GAT, "thang": THANG, "so_canh": N, "lenh_nhieu": NHIEU, "bang_lenh": B.tolist(),
           "navtest": {m: {k: x for k, x in KQ[m].items() if k != "loai"} for m in PA},
           "val": VAL_KQ, "ket_luan": KET_LUAN, "ghi_chu": dong}
json.dump(ket_qua, open(f"{OUT}/ket_qua_bo_re.json", "w"), ensure_ascii=False, indent=1,
          default=lambda x: x.item() if hasattr(x, "item") else str(x))
r = rclone("copy", OUT, DST)
print("đã lưu" if r.returncode == 0 else r.stderr[-500:], DST)
""")
o.save("11_do_bo_re.ipynb", gpu=False)


# ============================================================================= 12. điều kiện khớp lệnh trong công thức chọn
u = NB()
u.md(r"""
# 12. Thêm điều kiện "khớp lệnh" vào công thức chọn quỹ đạo (Kaggle, CPU), không train lại

Notebook 11 cho thấy trên navtest:
- công thức đã dò ở notebook 09 (`mo_hinh_ts`: w_DAC = 24, λ = 16, …) **bỏ rẽ** ở 227 cảnh, công thức mặc định (mọi w = 1, λ = 1)
  chỉ 77 cảnh; đổi lại nó giảm lỗi "rẽ nhưng ra khỏi đường" (179 → 116) nên tổng PDMS vẫn tăng;
- ở val, phần lớn cảnh bỏ rẽ có sẵn quỹ đạo khớp lệnh trong top-16.

Notebook này dùng **lại** `diem_val.npz` của notebook 09 (⑦ và ⑥ đã chấm cả 256 quỹ đạo của mỗi cảnh val, kèm điểm nhãn xấp xỉ),
nên mọi phép thử chỉ là numpy trên CPU. Trả lời 2 câu:

1. **Bỏ rẽ tăng vì λ hay vì w_DAC?** Đổi từng thứ một (trong mẫu, chỉ để so tương đối).
2. **Thêm điều kiện khớp lệnh có tăng PDMS không?** Ba quy tắc, đều **không dùng nhãn** lúc chạy (chỉ dùng lệnh lái và quỹ đạo):

| Quy tắc | Làm gì |
|---|---|
| **R1. dự phòng mặc định** | lệnh rẽ, quỹ đạo đang chọn không khớp lệnh, mà quỹ đạo của công thức mặc định khớp lệnh → dùng quỹ đạo mặc định |
| **R2. chỉ chọn trong ứng viên khớp lệnh** | nếu top-k có quỹ đạo khớp lệnh thì chỉ chọn trong các quỹ đạo đó |
| **R3. thưởng khớp lệnh** | `Score += w_cmd · khớp_lệnh` trước khi lấy top-k; `w_cmd` dò cùng các trọng số khác |

"Khớp lệnh" = quỹ đạo lệch ≥ `THANG` = 2 m về phía lệnh sau 4 s (giống notebook 11). Cảnh lệnh thẳng không bị ảnh hưởng.

**So sánh trung thực:** mốc là "dò lại không có điều kiện lệnh" (như notebook 09), tính bằng **kiểm định chéo theo log**:
mỗi phần val được chọn bằng bộ trọng số dò trên các log khác. Quy tắc nào có mức tăng ngoài mẫu với khoảng tin cậy 95 % nằm
hẳn trên 0 thì mới đáng mang sang navtest. Lệnh lái nhiễu (≈ 19 % lệnh rẽ ở val mà người lái đi thẳng) nên quy tắc có thể **hại**:
kiểm định chéo sẽ cho thấy.

**Bước tiếp theo** nếu Ô 10 báo NÊN THỬ: notebook 03 với `LENH = True` (thêm `mo_hinh_lenh`, cần GPU), rồi notebook 04 (Ô 14).

**Chuẩn bị:** Accelerator **None (CPU)**, Internet **On**, secret `RCLONE_CONF`. Đã chạy notebook 09. Khoảng 10–15 phút
(chạy thử mô hình giả ≈ 3 phút, kiểm định chéo ≈ vài phút). Ra: `/kaggle/working/quy_tac_lenh/` và
`gdrive:navsim_eval/chon_trong_so/<RUN>/quy_tac_lenh/`.
""")
u.md("## Ô 1. Cấu hình")
u.code(rf"""
import os, re, io, sys, json, time, glob, shutil, zipfile, tarfile, subprocess
import numpy as np

REPO = "{REPO}"
RUN = "f3_v1"
THANG = 2.0                       # quỹ đạo lệch ≥ THANG m về phía lệnh (4 s) = khớp lệnh
GAT = 5.0                         # người lái lệch > GAT m = cảnh rẽ gắt (để đếm bỏ rẽ, giống notebook 11)
SO_PHAN = 4                       # kiểm định chéo: 4 phần theo log (giống notebook 09)
VONG = 3                          # số vòng dò từng trọng số
LUOI_THEM = {{}}                    # mở rộng lưới nếu báo "chạm biên", vd. {{"w_cmd": [0, 1, 4, 16, 64, 128]}}
TANG_DANG_KE = 0.1                # điểm PDMS: tăng ít hơn mức này thì không đáng chạy lại notebook 03 (GPU) + 04
CHAY_THU = True                   # Ô 5: kiểm tra mô hình (torch) chọn giống numpy khi bật điều kiện lệnh
VAL = f"gdrive:navsim_eval/chon_trong_so/{{RUN}}"
DST = f"{{VAL}}/quy_tac_lenh"
RCLONE, CONF = "/tmp/rclone", "/tmp/rclone.conf"
CODE = "/tmp/code"
WORK = "/tmp/lenh"
OUT = "/kaggle/working/quy_tac_lenh" if os.path.isdir("/kaggle/working") else f"{{WORK}}/out"
for d in (WORK, OUT):
    os.makedirs(d, exist_ok=True)
print("run:", RUN, "| ra:", OUT, "→", DST)
""")
u.md("## Ô 2. Cài rclone")
u.code(RCLONE_CELL)
u.md(CONF_MD)
u.code(CONF_CELL)
u.md("## Ô 4. Lấy code từ GitHub")
u.code(REPO_CELL + r"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from wmad import chon_trong_so as T
from wmad import lenh_lai as L
from IPython.display import Image as IImage, display
so = lambda n: f"{n:,}".replace(",", " ")
""")
u.md("""## Ô 5. Chạy thử: mô hình (torch) chọn giống numpy khi bật điều kiện lệnh
Notebook 03 áp quy tắc bằng mô hình thật (`dung_trong_so` + `model.infer` / `model.select`), còn notebook này dò bằng numpy.
Hai bên phải chọn **cùng** quỹ đạo. Thử trên mô hình khởi tạo ngẫu nhiên + 300 cảnh giả (30 cảnh val, CPU, ≈ 2–3 phút).
So sánh **quỹ đạo** (không so số thứ tự: vocab giả có thể có quỹ đạo trùng nhau). Mong đợi: `Chạy thử thành công.`""")
u.code(r"""
if CHAY_THU:
    import torch
    from torch.utils.data import DataLoader
    from wmad.config import Cfg
    from wmad.data import SceneData
    from wmad.fake import make_fake_root
    from wmad.train import build_model
    from wmad.predict import dung_trong_so
    t = time.time()
    dev = torch.device("cpu")
    torch.manual_seed(0)
    root = make_fake_root("/tmp/fake12", n=300, cams=("CAM_F0",))     # n ≥ 256: vocab giả không lặp quỹ đạo
    m0 = build_model(Cfg(cams=("CAM_F0",)), root, dev).eval()
    ds0 = SceneData(root, m0.cfg, "val")
    D0 = T.chuan_bi(T.diem_tat_ca(m0, DataLoader(ds0, 16), dev, log_every=0), THANG)
    co_re = D0["khop"].any(1)
    V0 = D0["vocab"]
    trung = lambda a, b: float((np.abs(V0[a] - V0[b]).max((1, 2)) < 1e-5).mean())     # cùng quỹ đạo (không cần cùng số thứ tự)
    print(f"{len(ds0)} cảnh giả, {co_re.sum()} cảnh có quỹ đạo khớp lệnh rẽ trong vocab | numpy mặc định trùng model.select: "
          f"{trung(T.chon(D0, T.MAC_DINH), D0['chon_goc']):.0%}")
    assert trung(T.chon(D0, T.MAC_DINH), D0["chon_goc"]) >= 0.95, "numpy (công thức mặc định) chọn khác mô hình"
    for ts0 in ({**T.MAC_DINH, "w_cmd": 4.0, "thang": THANG}, {**T.MAC_DINH, "du_phong": True, "top_k": 8, "thang": THANG},
                {**T.MAC_DINH, "w_DAC": 8.0, "lam": 4.0, "w_cmd": 2.0, "du_phong": True, "thang": THANG}):
        chon_m = []
        with dung_trong_so(m0, ts0) as lam0:
            for b in DataLoader(ds0, 16):
                res = m0.infer(b["img"], b["ego"])
                chon_m.append(m0.select(res, lam0)[0].numpy())
        chon_m = np.concatenate(chon_m)
        chon_n = T.chon(D0, ts0)
        doi = int(round((1 - trung(chon_n, T.chon(D0, T.MAC_DINH))) * len(chon_n)))
        print(f"   {ts0} → torch trùng numpy {trung(chon_m, chon_n):.0%} ({doi} cảnh đổi so với mặc định)")
        assert trung(chon_m, chon_n) >= 0.95, "torch chọn khác numpy: kiểm tra wmad/model.py (khop_lenh, infer, select)"
    assert not any(hasattr(m0, k) for k in ("w_cmd", "du_phong", "thang")), "dung_trong_so không trả lại mô hình như cũ"
    del m0, D0
    print(f"Chạy thử thành công. ({time.time() - t:.0f} s)")
""")
u.md("""## Ô 6. Dữ liệu val của notebook 09
`diem_val.npz` (điểm của cả 256 quỹ đạo mỗi cảnh) và `trong_so_chon.json` (công thức mặc định + bộ đã dò).
Kiểm tra: numpy chọn với công thức mặc định trùng `model.select` (≥ 98 %, như notebook 09).""")
u.code(r"""
for f in ("diem_val.npz", "trong_so_chon.json"):
    assert rclone("copyto", f"{VAL}/{f}", f"{WORK}/{f}").returncode == 0, f"thiếu {VAL}/{f}: chạy notebook 09"
Z = np.load(f"{WORK}/diem_val.npz", allow_pickle=False)
LOGS = Z["log"]
D = T.chuan_bi({k: Z[k] for k in Z.files if k not in ("token", "log")}, THANG)
J = json.load(open(f"{WORK}/trong_so_chon.json"))
GOC, TS09 = J["mac_dinh"], J["trong_so"]
LUOI = {**T.LUOI, **{k: v for k, v in (J.get("luoi") or {}).items()}, **{k: v for k, v in LUOI_THEM.items() if k != "w_cmd"}}
LUOI_L = {**LUOI, **T.LUOI_LENH, **{k: v for k, v in LUOI_THEM.items() if k == "w_cmd"}}
N = len(LOGS)
r = np.arange(N)
CMD = L.lenh(D["ego"])
YH = D["gt"][:, -1, 1].astype(np.float32)
VY = D["vocab"][:, -1, 1].astype(np.float32)
RE = L.canh_re(CMD, YH, GAT)
NHIEU = np.isin(CMD, (0, 2)) & (np.abs(YH) <= 1)
print(f"val: {so(N)} cảnh, {len(np.unique(LOGS))} log | {RUN} {J['ckpt']} epoch {J['epoch']}")
print(f"lệnh rẽ: {so(int(np.isin(CMD, (0, 2)).sum()))} cảnh, trong đó người lái đi thẳng {so(int(NHIEU.sum()))} "
      f"({100 * NHIEU.sum() / max(1, np.isin(CMD, (0, 2)).sum()):.1f} %) | cảnh rẽ gắt có lệnh: {so(int(RE.sum()))}")
print(f"numpy mặc định trùng model.select: {(T.chon(D, GOC) == D['chon_goc']).mean():.2%}")
print("mặc định:", GOC)
print("dò 09:   ", TS09)

def chi_so(b):
    # các số so sánh của một lựa chọn b [N] (chỉ số vocab): PDMS xấp xỉ, NC, DAC, đếm loại lỗi khi rẽ (giống notebook 11)
    lab = D["lab"][r, b].astype(np.float32)
    loai = L.phan_loai(CMD, YH, VY[b], lab[:, 0], lab[:, 1], GAT, THANG)
    return {"PDMS": 100 * float(D["P"][r, b].mean()), "NC": 100 * float(lab[:, 0].mean()), "DAC": 100 * float(lab[:, 1].mean()),
            "bỏ rẽ": int((loai == L.LOAI[0]).sum()), "rẽ ngược": int((loai == L.LOAI[1]).sum()),
            "ra khỏi đường": int((loai == L.LOAI[3]).sum()), "tự rẽ": int(L.tu_re(CMD, YH, VY[b]).sum())}

COT = ["PDMS", "NC", "DAC", "bỏ rẽ", "rẽ ngược", "ra khỏi đường", "tự rẽ"]
def in_bang(dong, rong=44):
    print(f"   {'':{rong}s}" + "".join(f"{c:>14s}" for c in COT))
    for ten, m in dong.items():
        print(f"   {ten:{rong}s}" + "".join(f"{m[c]:14.2f}" if isinstance(m[c], float) else f"{m[c]:14d}" for c in COT))
""")
u.md("""## Ô 7. Bỏ rẽ tăng vì λ hay vì w_DAC? (trong mẫu)
Đổi **một** thứ mỗi lần giữa công thức mặc định và bộ dò 09. Số trong mẫu (bộ 09 dò trên chính các cảnh này) nên chỉ dùng
để so tương đối giữa các dòng. Hình: giữ bộ 09, quét λ (trái) và w_DAC (phải); đường đỏ = PDMS, cột xám = số cảnh bỏ rẽ + rẽ ngược.""")
u.code(r"""
CAU_HINH = {"mặc định": GOC,
            f"mặc định, λ = {TS09['lam']:g}": {**GOC, "lam": TS09["lam"]},
            f"mặc định, w_DAC = {TS09['w_DAC']:g}": {**GOC, "w_DAC": TS09["w_DAC"]},
            "dò 09": TS09,
            f"dò 09, λ = {GOC['lam']:g}": {**TS09, "lam": GOC["lam"]},
            f"dò 09, w_DAC = {GOC['w_DAC']:g}": {**TS09, "w_DAC": GOC["w_DAC"]}}
TACH = {ten: chi_so(T.chon(D, ts)) for ten, ts in CAU_HINH.items()}
in_bang(TACH)
bo = lambda m: m["bỏ rẽ"] + m["rẽ ngược"]
d_lam = bo(TACH["dò 09"]) - bo(TACH[f"dò 09, λ = {GOC['lam']:g}"])
d_dac = bo(TACH["dò 09"]) - bo(TACH[f"dò 09, w_DAC = {GOC['w_DAC']:g}"])
NGUYEN_NHAN = ("λ lớn (⑥ lấn át)" if d_lam > 1.5 * max(d_dac, 0) else "w_DAC lớn (⑦ quá sợ ra khỏi đường)" if d_dac > 1.5 * max(d_lam, 0)
               else "cả λ và w_DAC")
print(f"\nbỏ dần từng thay đổi khỏi bộ 09: trả λ về {GOC['lam']:g} bớt {d_lam} cảnh bỏ rẽ / rẽ ngược, "
      f"trả w_DAC về {GOC['w_DAC']:g} bớt {d_dac} cảnh → nguyên nhân chính: {NGUYEN_NHAN}")

fig, axs = plt.subplots(1, 2, figsize=(14, 4.2))
for ax, k in zip(axs, ("lam", "w_DAC")):
    vals = LUOI[k]
    M = [chi_so(T.chon(D, {**TS09, k: v})) for v in vals]
    x = np.arange(len(vals))
    ax.bar(x, [bo(m) for m in M], color="#adb5bd", label="bỏ rẽ + rẽ ngược (cảnh)")
    ax.set_xticks(x); ax.set_xticklabels([f"{v:g}" for v in vals]); ax.set_xlabel(k + " (các trọng số khác giữ như dò 09)")
    ax.axvline(vals.index(TS09[k]), color="#1f8a5b", lw=1.5, label="dò 09")
    ax2 = ax.twinx()
    ax2.plot(x, [m["PDMS"] for m in M], "o-", color="#c0392b", label="PDMS xấp xỉ (val, trong mẫu)")
    ax.set_ylabel("số cảnh"); ax2.set_ylabel("PDMS")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
plt.tight_layout(); plt.savefig(f"{OUT}/tach_nguyen_nhan.png", dpi=100); plt.close()
display(IImage(f"{OUT}/tach_nguyen_nhan.png", width=1100))
""")
u.md("""## Ô 8. Ba quy tắc khớp lệnh, kiểm định chéo theo log
- **A. dò lại, không lệnh**: như notebook 09 (mốc so sánh, ngoài mẫu).
- **R1**, **R2**: dùng bộ trọng số của A trong từng phần, thêm quy tắc (không dò gì thêm).
- **R3**: dò lại các trọng số **cùng với** `w_cmd`.

Cột "chênh": PDMS ngoài mẫu của quy tắc − của A, khoảng tin cậy 95 % bootstrap theo log. "đổi": % cảnh đổi lựa chọn so với A;
"đổi ở cảnh lệnh nhiễu": trong các cảnh đổi, bao nhiêu cảnh lệnh rẽ mà người lái đi thẳng (đổi ở đó thường là hại).""")
u.code(r"""
t = time.time()
PHAN = T.chia_theo_log(LOGS, SO_PHAN)
GOC0 = {**GOC, "w_cmd": 0.0}
OOF = {}
OOF["A. dò lại, không lệnh"], BO_A = T.kiem_dinh_cheo(D, PHAN, goc=GOC, luoi=LUOI, vong=VONG)
a = OOF["A. dò lại, không lệnh"]
r1, r2 = a.copy(), a.copy()
for b in BO_A:
    te = np.nonzero(PHAN == b["phan"])[0]
    b_md = T.chon(D, GOC, te)
    m = L.du_phong_mac_dinh(CMD[te], VY[a[te]], VY[b_md], THANG)
    r1[te[m]] = b_md[m]
    r2[te] = T.chon(D, {**b["trong_so"], "du_phong": True}, te)
OOF["R1. dự phòng mặc định"], OOF["R2. chỉ chọn ứng viên khớp lệnh"] = r1, r2
OOF["R3. thưởng khớp lệnh (dò w_cmd)"], BO_R3 = T.kiem_dinh_cheo(D, PHAN, goc=GOC0, luoi=LUOI_L, vong=VONG)
print(f"kiểm định chéo: {time.time() - t:.0f} s | w_cmd dò được ở từng phần (R3): {[b['trong_so']['w_cmd'] for b in BO_R3]}")

P_A = T.pdms_tung_canh(D, a)
KQ = {}
for ten, b in OOF.items():
    d = T.pdms_tung_canh(D, b) - P_A
    lo, hi = 100 * T.ci_theo_log(d, LOGS)
    doi = b != a
    KQ[ten] = {**chi_so(b), "chenh": 100 * float(d.mean()), "ci95": [float(lo), float(hi)], "doi": float(doi.mean()),
               "doi_tot": int((d[doi] > 0.01).sum()), "doi_kem": int((d[doi] < -0.01).sum()),
               "doi_lenh_nhieu": int((doi & NHIEU).sum()), "so_doi": int(doi.sum())}
print("\nngoài mẫu (mỗi cảnh được chọn bằng trọng số dò trên các log khác):")
in_bang(KQ)
print(f"\n   {'':44s} {'chênh':>7s}  {'95 %':>17s}  {'đổi':>6s}  tốt hơn / kém hơn  đổi ở cảnh lệnh nhiễu")
for ten, k in KQ.items():
    if ten.startswith("A."):
        continue
    print(f"   {ten:44s} {k['chenh']:+7.2f}  [{k['ci95'][0]:+6.2f}, {k['ci95'][1]:+6.2f}]  {100 * k['doi']:5.1f}%  "
          f"{k['doi_tot']:7d} / {k['doi_kem']:<7d}  {k['doi_lenh_nhieu']:5d} / {k['so_doi']}")
print(f"\nđể tham khảo, dò 09 trong mẫu: PDMS {chi_so(T.chon(D, TS09))['PDMS']:.2f} (lạc quan hơn A vì dò và chấm cùng cảnh)")
""")
u.md("""## Ô 9. Hình: mức tăng ngoài mẫu của từng quy tắc
Thanh = chênh PDMS so với A, vạch = khoảng tin cậy 95 %. Vạch cắt qua 0 = chưa phân biệt được với nhiễu.""")
u.code(r"""
ten_r = [t for t in KQ if not t.startswith("A.")]
fig, axs = plt.subplots(1, 2, figsize=(14, 3.8))
y = np.arange(len(ten_r))
c = np.array([KQ[t]["chenh"] for t in ten_r])
ci_ = np.array([KQ[t]["ci95"] for t in ten_r])
axs[0].barh(y, c, color=["#1f8a5b" if lo > 0 else "#868e96" for lo in ci_[:, 0]])
axs[0].errorbar(c, y, xerr=[c - ci_[:, 0], ci_[:, 1] - c], fmt="none", ecolor="#212529", capsize=4)
axs[0].axvline(0, color="#212529", lw=0.8)
axs[0].set_yticks(y); axs[0].set_yticklabels(ten_r); axs[0].invert_yaxis()
axs[0].set_xlabel("chênh PDMS so với A (điểm, ngoài mẫu)")
ten_all = list(KQ)
x = np.arange(len(ten_all))
for i, (k, mau) in enumerate((("bỏ rẽ", "#c0392b"), ("rẽ ngược", "#e67700"), ("ra khỏi đường", "#1f6fb4"))):
    axs[1].bar(x + (i - 1) * 0.27, [KQ[t][k] for t in ten_all], 0.27, color=mau, label=k)
axs[1].set_xticks(x); axs[1].set_xticklabels([t.split(".")[0] for t in ten_all])
axs[1].set_ylabel("số cảnh (cảnh rẽ gắt có lệnh, val)"); axs[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/so_sanh_quy_tac.png", dpi=100); plt.close()
display(IImage(f"{OUT}/so_sanh_quy_tac.png", width=1100))
""")
u.md("""## Ô 10. Kết luận + ghi `quy_tac_lenh.json` lên Drive
Chọn quy tắc có mức tăng ngoài mẫu lớn nhất. **NÊN THỬ** trên navtest khi khoảng tin cậy nằm hẳn trên 0 **và** mức tăng
≥ `TANG_DANG_KE` (0.1 điểm). Tăng thật nhưng nhỏ hơn thì báo **NHỎ**: bạn tự quyết có đáng tốn một lượt GPU không.

Bộ trọng số ghi ra (notebook 03 dùng): R1, R2 giữ **đúng bộ dò 09** + quy tắc, nên trên navtest `mo_hinh_lenh` − `mo_hinh_ts`
chính là tác dụng của quy tắc. R3 dò lại mọi trọng số cùng `w_cmd` trên cả val.""")
u.code(r"""
ten_r = [t for t in KQ if not t.startswith("A.")]
TOT = max(ten_r, key=lambda t: KQ[t]["chenh"])
k = KQ[TOT]
MA = TOT.split(".")[0]
if MA == "R1":
    TS_L, DP_MD = {**TS09, "thang": THANG}, True
elif MA == "R2":
    TS_L, DP_MD = {**TS09, "du_phong": True, "thang": THANG}, False
else:
    ts3, _, _ = T.do_tim(D, bat_dau=GOC0, luoi=LUOI_L, vong=VONG)
    TS_L, DP_MD = {**ts3, "thang": THANG}, False
    bien = T.cham_bien(ts3, LUOI_L)
    if bien:
        print(f"⚠ chạm biên lưới: {bien} → thêm giá trị vào LUOI_THEM ở Ô 1 rồi chạy lại")
NEN = bool(k["ci95"][0] > 0 and k["chenh"] >= TANG_DANG_KE)
if NEN:
    KET_LUAN = f"NÊN THỬ TRÊN NAVTEST: {TOT} tăng ngoài mẫu {k['chenh']:+.2f} [{k['ci95'][0]:+.2f}, {k['ci95'][1]:+.2f}] so với dò lại không lệnh"
elif k["ci95"][0] > 0:
    KET_LUAN = (f"TĂNG THẬT NHƯNG NHỎ: {TOT} tăng {k['chenh']:+.2f} [{k['ci95'][0]:+.2f}, {k['ci95'][1]:+.2f}] < {TANG_DANG_KE} điểm → "
                "chạy notebook 03 + 04 chỉ khi còn thời gian; đủ để ghi vào báo cáo như một phân tích")
elif k["chenh"] > 0:
    KET_LUAN = (f"CHƯA CHẮC: {TOT} tăng {k['chenh']:+.2f} nhưng khoảng [{k['ci95'][0]:+.2f}, {k['ci95'][1]:+.2f}] chứa 0 → "
                "có thể thử trên navtest, báo cáo là chưa có ý nghĩa thống kê")
else:
    KET_LUAN = f"KHÔNG NÊN: không quy tắc nào tăng PDMS ngoài mẫu (tốt nhất {TOT}: {k['chenh']:+.2f}) → ghi bỏ rẽ vào phần hạn chế"
print("nguyên nhân bỏ rẽ tăng ở bộ 09:", NGUYEN_NHAN)
print("==>", KET_LUAN)
print("bộ ghi ra:", TS_L, "| dự phòng mặc định:", DP_MD)
ket_qua = {"run": RUN, "ckpt": J["ckpt"], "epoch": J["epoch"], "quy_tac": MA, "ten": TOT, "trong_so": TS_L,
           "du_phong_mac_dinh": DP_MD, "thang": THANG, "gat": GAT, "mac_dinh": GOC, "trong_so_09": TS09,
           "nen_thu": NEN, "ket_luan": KET_LUAN, "nguyen_nhan_bo_re": NGUYEN_NHAN, "tach_nguyen_nhan": TACH,
           "kiem_dinh_cheo": KQ, "w_cmd_tung_phan": [b["trong_so"]["w_cmd"] for b in BO_R3], "so_phan": SO_PHAN,
           "so_canh_val": int(N), "lenh_nhieu_val": float(NHIEU.sum() / max(1, np.isin(CMD, (0, 2)).sum()))}
json.dump(ket_qua, open(f"{OUT}/quy_tac_lenh.json", "w"), ensure_ascii=False, indent=1,
          default=lambda x: x.item() if hasattr(x, "item") else str(x))
r_ = rclone("copy", OUT, DST)
print("đã lưu" if r_.returncode == 0 else r_.stderr[-500:], DST, rclone("lsf", DST).stdout.split())
print("\nbước tiếp theo:" + (" notebook 03 với LENH = True (GPU), rồi notebook 04 (Ô 14)" if NEN else
                             " tuỳ bạn (xem kết luận)" if k["chenh"] > 0 else " không cần"))
""")
u.save("12_quy_tac_lenh.ipynb", gpu=False)


# ============================================================================= 13
w = NB()
w.md(r"""
# 13. Album cảnh: mô hình lái tốt hay tệ? (Kaggle, CPU)

Notebook 10 chỉ chọn vài cảnh **có chủ đích** (cảnh đẹp, cảnh lỗi). Notebook này cho xem **nhiều cảnh, chọn ngẫu nhiên**,
để tự đánh giá mô hình đúng như nó là. Không chấm lại gì: đọc quỹ đạo của notebook 03 và điểm từng cảnh của notebook 04.

| Phần | Nội dung | Chọn cảnh thế nào |
|---|---|---|
| **0. Tổng quan** | `tong_quan.png`: phân bố điểm từng cảnh, nguyên nhân các cảnh tệ, % tốt / khá / tệ theo tình huống | toàn bộ navtest |
| **1. Lưới bản đồ** | `luoi_*.png`: `SO_LUOI` cảnh nhìn từ trên xuống, 30 cảnh một trang, xếp từ điểm cao đến thấp | **ngẫu nhiên** trên cả navtest |
| **2. Video ngẫu nhiên** | `album_1_ngau_nhien.mp4`: `SO_NGAU_NHIEN` cảnh, 3 camera thật + bản đồ + bảng điểm | **ngẫu nhiên**, không xét điểm |
| **3. Video theo tình huống** | `album_2_tinh_huong.mp4`: `SO_MOI_TINH_HUONG` cảnh cho mỗi tình huống (rẽ gắt, xuất phát, phải dừng, chạy nhanh …) | ngẫu nhiên **trong** tình huống, không xét điểm |
| **4. Video theo loại lỗi** | `album_3_loi.mp4`: `SO_MOI_LOI` cảnh cho mỗi loại lỗi (va chạm, ra khỏi đường, quá gần xe khác, đi quá chậm, bỏ rẽ) | ngẫu nhiên trong các cảnh mô hình mắc lỗi đó còn người lái thì không |

Phần 1–3 là mẫu ngẫu nhiên nên **tỉ lệ cảnh tốt / tệ trong đó gần đúng tỉ lệ thật** (notebook in ra để so). Phần 4 cố ý chỉ
lấy lỗi, để thấy mô hình sai kiểu gì.

**Đánh giá một cảnh** theo PDMS chính thức của cảnh đó: **tốt** ≥ 0.9 · **khá** 0.5 … 0.9 (thường là đi chậm hơn người, hoặc
hơi gần xe khác) · **tệ** < 0.5 (va chạm, ra khỏi đường, quá gần xe khác, hoặc gần như đứng yên).

| Màu | Ý nghĩa |
|---|---|
| **đỏ đặc** | mô hình (`CHINH`, mặc định `mo_hinh_ts` = f3_v1 + trọng số dò ở notebook 09, PDMS 85.2) |
| **xanh lá nét đứt** | người lái thật |
| hộp xanh dương / hồng / xám | xe khác / người đi bộ, xe đạp / vật cản; nét mảnh = đường đi 4 s của chúng (chỉ ở lưới) |
| khung đen rỗng (lưới) | xe mình lúc t |

Đây là **phát lại 4 s** với bộ chấm chính thức (xe khác đi đúng như dữ liệu đã ghi, không phản ứng theo xe mình),
**không phải mô phỏng vòng kín**.

**Chuẩn bị:** Accelerator **None (CPU)**, Internet **On**, secret `RCLONE_CONF`. Đã chạy notebook 03 (`TRONG_SO = True`) và
04 cho `RUN`. Khoảng 1–1.5 giờ (đọc `SO_GOI_ANH` gói ảnh ≈ 4 GB mỗi gói + dựng ≈ 80 video).
Ra: `/kaggle/working/album/` (tab Output) và `gdrive:navsim_eval/navtest/<RUN>/album/`.
""")
w.md("## Ô 1. Cấu hình")
w.code(rf"""
import os, re, sys, json, time, glob, shutil, zipfile, tarfile, subprocess, csv
import numpy as np

REPO = "{REPO}"
FEAT_VER = "{FEAT_VER}"
RUN = "f3_v1"                     # mô hình chính; đã chấm thêm "f3_v3", "f0_v1" (1 cam)
CHINH = "mo_hinh_ts"              # phương án vẽ; chưa có (chưa chạy 03 với TRONG_SO) thì tự dùng mo_hinh_lam1
SO_LUOI = 180                     # phần 1: số cảnh ngẫu nhiên trong lưới bản đồ (không cần ảnh, nhanh)
O_MOI_TRANG = 30                  # số ô mỗi trang lưới (6 cột)
SO_NGAU_NHIEN = 20                # phần 2: số video cảnh ngẫu nhiên
SO_MOI_TINH_HUONG = 3             # phần 3: số video mỗi tình huống (9 tình huống)
SO_MOI_LOI = 3                    # phần 4: số video mỗi loại lỗi (5 loại)
SO_GOI_ANH = 4                    # số gói test_camera (≈ 4 GB) đọc để lấy ảnh thật 3 cam
SEED = 0                          # đổi SEED để xem bộ cảnh ngẫu nhiên khác
GAT, THANG = 5.0, 2.0             # bỏ rẽ: người lái lệch > GAT m về phía lệnh, mô hình lệch < THANG m (như notebook 11)
FPS = 10
SRC_RAW = "gdrive:navsim_raw"
SRC_FEAT = f"gdrive:navsim_feat/{{FEAT_VER}}"
EVAL = f"gdrive:navsim_eval/navtest/{{RUN}}"
DST = f"{{EVAL}}/album"
NAVTEST_YAML = ("https://raw.githubusercontent.com/autonomousvision/navsim/v1.1/navsim/planning/script/config/"
                "common/train_test_split/scene_filter/navtest.yaml")
RCLONE, CONF = "/tmp/rclone", "/tmp/rclone.conf"
CODE = "/tmp/code"
WORK = "/tmp/album"
META_DIR = f"{{WORK}}/meta"
ANH = f"{{WORK}}/anh"
MAPS_ROOT = "/tmp/maps/nuplan-maps-v1.0"
OUT = "/kaggle/working/album" if os.path.isdir("/kaggle/working") else f"{{WORK}}/out"
HW = (1000, 1600)                 # khung video (cao, rộng) = khung của compare_viz.render_v1
N_WORKER = os.cpu_count() or 4
for d in (WORK, ANH, OUT, f"{{WORK}}/ket_qua", f"{{OUT}}/canh"):
    os.makedirs(d, exist_ok=True)
print("CPU:", N_WORKER, "| run:", RUN, "| ffmpeg:", shutil.which("ffmpeg") or "không có (dùng OpenCV)", "| ra:", OUT)
""")
w.md("## Ô 2. Cài rclone")
w.code(RCLONE_CELL)
w.md(CONF_MD)
w.code(CONF_CELL)
w.md("## Ô 4. Lấy code từ GitHub")
w.code(REPO_CELL + r"""
from prep import build, meta
from prep import scene_viz as V
from prep import v2_viz as W
from prep import compare_viz as S
from prep import album_viz as A
from wmad import lenh_lai as L
from IPython.display import Image as IImage, display
""" + TRICH_META_FN)
w.md("""## Ô 5. Kết quả của notebook 03 + 04
Quỹ đạo (`du_doan.npz`) và điểm từng cảnh (`ket_qua/<phương án>.csv`) của `RUN`.""")
w.code(r"""
assert rclone("copyto", f"{EVAL}/du_doan.npz", f"{WORK}/du_doan.npz").returncode == 0, f"thiếu {EVAL}/du_doan.npz: chạy notebook 03"
D = {}
for m in ("nguoi_lai", "van_toc_khong_doi", "mo_hinh_lam1", "mo_hinh_ts"):
    if rclone("copyto", f"{EVAL}/ket_qua/{m}.csv", f"{WORK}/ket_qua/{m}.csv").returncode == 0:
        D[m] = W.doc_v1(f"{WORK}/ket_qua/{m}.csv")
for m in ("nguoi_lai", "van_toc_khong_doi", "mo_hinh_lam1"):
    assert m in D, f"thiếu {EVAL}/ket_qua/{m}.csv: chạy notebook 04"
if CHINH not in D:
    print(f"chưa có {CHINH} (chạy notebook 03 với TRONG_SO = True rồi notebook 04) → dùng mo_hinh_lam1")
    CHINH = "mo_hinh_lam1"
PR = np.load(f"{WORK}/du_doan.npz", allow_pickle=False)
IP = {t: i for i, t in enumerate(PR["token"].tolist())}
TOK = [t for t in PR["token"].tolist() if all(t in D[m] for m in D)]
ip = [IP[t] for t in TOK]
COT = ["NC", "DAC", "TTC", "EP", "score"]
M = {m: np.array([[D[m][t].get(c, np.nan) for c in COT] for t in TOK]) for m in D}
TR = {m: PR[m][ip] for m in D}
GT = TR["nguoi_lai"]
V0 = TR["van_toc_khong_doi"][:, 0, 0] / 0.5
MC, MH = M[CHINH], M["nguoi_lai"]
TEN_CHINH = f"{RUN} · " + ("trọng số dò 09" if CHINH == "mo_hinh_ts" else "λ = 1")
MAU_C, MAU_H = S.MAU["b"], S.MAU["nguoi_lai"]
MUC_C = A.muc_do(MC[:, 4])
so = lambda n: f"{n:,}".replace(",", " ")
print(f"{so(len(TOK))} cảnh | vẽ: {CHINH} ({TEN_CHINH}) | PDMS {100 * MC[:, 4].mean():.2f} | người lái {100 * MH[:, 4].mean():.2f}")
""")
w.md("""## Ô 6. Tổng quan trên toàn navtest
Trái trên: mỗi cảnh một điểm PDMS, đếm số cảnh theo điểm (thang log để thấy cả nhóm nhỏ). Phải trên: các cảnh tệ (< 0.5)
tệ vì sao, và mất bao nhiêu điểm PDMS trung bình so với người lái. Dưới: trong từng tình huống, bao nhiêu % cảnh tốt / khá / tệ.""")
w.code(r"""
TH = A.tinh_huong(GT, V0)
TQ = A.hinh_tong_quan(MC, MH, TH, f"{OUT}/tong_quan.png", ten=TEN_CHINH)
for j, k in enumerate(A.MUC):
    print(f"  {k:4s} ({A.NGUONG[k]}): {so(int((MUC_C == j).sum()))} cảnh = {100 * (MUC_C == j).mean():.1f} %")
print("  cảnh tệ vì:", {k: v for k, v in TQ["nguyen_nhan_te"].items() if v})
display(IImage(f"{OUT}/tong_quan.png", width=1200))
""")
w.md("""## Ô 7. Chọn cảnh
Metadata navtest (vị trí xe khác, lệnh lái), gói ảnh chứa từng cảnh. Mỗi log nằm trọn trong một gói `test_camera`, nên chỉ đọc
`SO_GOI_ANH` gói phủ được nhiều suất nhất; video chỉ chọn trong các gói đó. Lưới bản đồ không cần ảnh nên chọn trên cả navtest.
Thứ tự chọn: ngẫu nhiên trước (để không bị lệch), rồi loại lỗi, rồi tình huống; một cảnh không xuất hiện hai lần.""")
w.code(r"""
txt = subprocess.run(["curl", "-fsSL", NAVTEST_YAML], text=True, capture_output=True, check=True).stdout
sf = meta.parse_scene_filter(txt)
PKL = trich_metadata(f"{SRC_RAW}/logs/openscene_metadata_test.tgz", set(sf["log_names"]), META_DIR)
REC, ERR = build.collect_scenes(PKL, set(TOK), workers=N_WORKER)
R = {r["token"]: r for r in REC}
co_meta = np.array([t in R for t in TOK])
CMD = np.array([int(np.argmax(R[t]["ego"][4:8])) if t in R else 3 for t in TOK])
LOAI = L.phan_loai(CMD, GT[:, -1, 1], TR[CHINH][:, -1, 1], MC[:, 0], MC[:, 1], GAT, THANG)
done = rclone("lsf", "-R", "--files-only", "--include", "done.json", SRC_FEAT).stdout.split()
GOI = sorted(p.rsplit("/", 1)[0] for p in done if p.startswith("test_camera/"))
rclone("copy", SRC_FEAT, "/tmp/feat_txt", "--include", "test_camera/*/CAM_F0.txt", "--transfers", "16")
AVAIL = build.read_avail({g: f"/tmp/feat_txt/{g}/CAM_F0.txt" for g in GOI if os.path.exists(f"/tmp/feat_txt/{g}/CAM_F0.txt")})
goi_cua = np.array([AVAIL.get(R[t]["keys"]["CAM_F0"][0], ("",))[0] if t in R else "" for t in TOK])

nguoi_tot = MH[:, 4] >= 0.9
nn = S.nguyen_nhan_v1(MC)
NHOM_LOI = {"va chạm": ((nn == 0) & nguoi_tot, SO_MOI_LOI), "ra khỏi đường": ((nn == 1) & nguoi_tot, SO_MOI_LOI),
            "quá gần xe khác": ((nn == 2) & (MC[:, 4] < 0.5) & nguoi_tot, SO_MOI_LOI),
            "đi quá chậm": ((nn == 3) & (MC[:, 4] < 0.5) & nguoi_tot, SO_MOI_LOI),
            "bỏ rẽ / rẽ ngược": (np.isin(LOAI, L.LOAI_BO_RE) & nguoi_tot, SO_MOI_LOI)}
NHOM_TH = {k: (m, SO_MOI_TINH_HUONG) for k, m in TH.items()}
for k, (m, n) in {**NHOM_LOI, **NHOM_TH}.items():
    print(f"  {k:22s} {so(int(m.sum())):>7s} cảnh ứng viên (lấy {n})")
chon_goi, du = A.chon_goi_anh({**NHOM_LOI, **NHOM_TH, "ngẫu nhiên": (co_meta, SO_NGAU_NHIEN)}, goi_cua, GOI, SO_GOI_ANH)
print("gói ảnh:", [g.split("_")[-1] for g in chon_goi], "| phủ", du, "/",
      SO_NGAU_NHIEN + sum(n for _, n in NHOM_LOI.values()) + sum(n for _, n in NHOM_TH.values()), "suất")
co_anh = co_meta & np.isin(goi_cua, chon_goi)
rng = np.random.default_rng(SEED)
da = set()
PHAN = {"ngau_nhien": A.chon_canh({"ngẫu nhiên": (np.ones(len(TOK), bool), SO_NGAU_NHIEN)}, co_anh, rng, da),
        "loi": A.chon_canh(NHOM_LOI, co_anh, rng, da),
        "tinh_huong": A.chon_canh(NHOM_TH, co_anh, rng, da)}
LUOI = [int(i) for i in rng.choice(np.flatnonzero(co_meta), min(SO_LUOI, int(co_meta.sum())), replace=False)]
LUOI.sort(key=lambda i: -MC[i, 4])

def ty_le(idx):
    mu = MUC_C[np.asarray(idx, int)]
    return " · ".join(f"{k} {int((mu == j).sum())}" for j, k in enumerate(A.MUC))
toan = " · ".join(f"{k} {100 * (MUC_C == j).mean():.0f} %" for j, k in enumerate(A.MUC))
print(f"\nlưới {len(LUOI)} cảnh ngẫu nhiên: {ty_le(LUOI)}  (toàn navtest: {toan})")
print(f"video ngẫu nhiên {len(PHAN['ngau_nhien'])} cảnh: {ty_le([i for _, i in PHAN['ngau_nhien']])}")
print(f"video theo tình huống {len(PHAN['tinh_huong'])} cảnh: {ty_le([i for _, i in PHAN['tinh_huong']])}")
print(f"video theo loại lỗi {len(PHAN['loi'])} cảnh")
""")
w.md("""## Ô 8. Khung metadata của các cảnh + ảnh thật 3 cam (L0, F0, R0)
Đọc thẳng từng gói `.tgz` trên Drive, chỉ giữ ảnh 3 cam của khung t … t + 4 s (27 ảnh mỗi cảnh). Mỗi gói ≈ 4 GB, vài phút.""")
w.code(r"""
CANH = [(p, k, i) for p in ("ngau_nhien", "tinh_huong", "loi") for k, i in PHAN[p]]
can_fl = sorted({i for _, _, i in CANH} | set(LUOI))
FR = {}
for log in sorted({R[TOK[i]]["log"] for i in can_fl}):
    frames = meta.load_pickle(f"{META_DIR}/{log}.pkl")
    for i in can_fl:
        if R[TOK[i]]["log"] == log:
            FR[TOK[i]] = V.scene_frames(frames, TOK[i])
print(f"khung metadata: {sum(v is not None for v in FR.values())}/{len(can_fl)} cảnh")
can = {}
for _, _, i in CANH:
    fl = FR[TOK[i]]
    if fl is None:
        continue
    for f in fl[meta.CUR:meta.CUR + 9]:
        for c in S.CAMS:
            if c in f["cams"]:
                can[(c, meta.frame_key(f, c))] = goi_cua[i]
for g in chon_goi:
    can_g = {k for k, gg in can.items() if gg == g}
    if not can_g:
        continue
    t0, n = time.time(), 0
    unz = ["pigz", "-dc"] if shutil.which("pigz") else ["gzip", "-dc"]
    p1 = subprocess.Popen([RCLONE, "--config", CONF, "cat", f"{SRC_RAW}/{g}.tgz", "--buffer-size", "64M"], stdout=subprocess.PIPE)
    p2 = subprocess.Popen(unz, stdin=p1.stdout, stdout=subprocess.PIPE, bufsize=1 << 20)
    p1.stdout.close()
    with tarfile.open(fileobj=p2.stdout, mode="r|") as tf:
        for m in tf:
            parts = m.name.split("/")
            if not (m.isfile() and len(parts) >= 3 and parts[-2] in S.CAMS):
                continue
            k = (parts[-2], f"{parts[-3]}/{parts[-1].rsplit('.', 1)[0]}")
            if k in can_g:
                os.makedirs(f"{ANH}/{parts[-2]}/{parts[-3]}", exist_ok=True)
                with open(f"{ANH}/{parts[-2]}/{parts[-3]}/{parts[-1]}", "wb") as f:
                    shutil.copyfileobj(tf.extractfile(m), f)
                n += 1
                if n == len(can_g):
                    break
    p2.kill(); p1.kill(); p2.wait(); p1.wait()
    print(f"{g.split('/')[-1]}: {n}/{len(can_g)} ảnh, {time.time() - t0:.0f} s", flush=True)
""")
w.md("## Ô 9. Bản đồ nuPlan")
w.code(r"""
if not os.path.exists(f"{MAPS_ROOT}/nuplan-maps-v1.0.json"):
    assert rclone("copyto", f"{SRC_RAW}/maps/nuplan-maps-v1.1.zip", "/tmp/maps.zip").returncode == 0
    with zipfile.ZipFile("/tmp/maps.zip") as z:
        z.extractall("/tmp/maps")
    os.remove("/tmp/maps.zip")
MAPS = V.MapLayers(MAPS_ROOT, {fl[meta.CUR]["map_location"] for fl in FR.values() if fl is not None})
""")
w.md("""## Ô 10. Phần 1: lưới bản đồ nhiều cảnh
Mỗi ô một cảnh lúc t, nhìn từ trên xuống (đầu xe hướng lên). Đường đỏ + hộp đỏ đặc = mô hình sau 4 s; xanh lá nét đứt =
người lái. Viền ô và chữ: xanh = tốt, cam = khá, đỏ = tệ. Xếp từ điểm cao đến thấp.""")
w.code(r"""
from PIL import Image
LENH_NGAN = ["trái", "thẳng", "phải", "không rõ"]
ngan = lambda s: re.sub(r" \(.*?\)", "", s)
def o_luoi(stt, i):
    fl = FR.get(TOK[i])
    if fl is None:
        return None
    muc, ly_do = A.danh_gia(MC[i])
    return {"fl": fl, "geoms": MAPS.local(fl[meta.CUR]["map_location"], meta.pose_se2(fl[meta.CUR])),
            "trajs": {"người lái": (GT[i], MAU_H, False), TEN_CHINH: (TR[CHINH][i], MAU_C, True)},
            "dong1": f"{stt} · PDMS {MC[i, 4]:.2f} · {muc}: {ly_do}",
            "dong2": f"{ngan(A.ten_tinh_huong(TH, i))} · lệnh {LENH_NGAN[CMD[i]]} · {V0[i]:.0f} m/s",
            "mau": A.MAU_MUC[muc]}
o = [x for x in (o_luoi(s + 1, i) for s, i in enumerate(LUOI)) if x is not None]
TRANG = []
t0 = time.time()
for p in range(0, len(o), O_MOI_TRANG):
    path = f"{OUT}/luoi_{p // O_MOI_TRANG + 1:02d}.png"
    A.ve_luoi(o[p:p + O_MOI_TRANG], path, cot=6,
              tieu_de=f"{TEN_CHINH} · {len(o)} cảnh navtest ngẫu nhiên (SEED {SEED}), xếp từ điểm cao đến thấp · "
                      f"trang {p // O_MOI_TRANG + 1}/{-(-len(o) // O_MOI_TRANG)}",
              chu_thich="đỏ đặc = mô hình (hộp ở t + 4 s) · xanh lá nét đứt = người lái · hộp xanh dương = xe khác lúc t, "
                        "nét mảnh = đường đi 4 s của chúng (chấm = lúc t + 4 s) · khung đen = xe mình lúc t")
    TRANG.append(path)
print(f"{len(TRANG)} trang, {time.time() - t0:.0f} s")
for p in TRANG:
    display(IImage(p, width=1200))
""")
w.md("""## Ô 11. Phần 2–4: video từng cảnh + 3 video tổng hợp
Mỗi cảnh ≈ 6 s: 1 s đứng ở t → 4 s chạy (10 khung/s) → 1 s đứng ở t + 4 s; camera đổi ảnh mỗi 0.5 s (ảnh thật 2 Hz).
Mỗi cảnh cũng có mp4 + png riêng trong `canh/`, và một dòng trong `album.csv`.""")
w.code(r"""
TEN_PHAN = {"ngau_nhien": ("1_ngau_nhien", "Phần 2 · cảnh NGẪU NHIÊN (không chọn theo điểm)"),
            "tinh_huong": ("2_tinh_huong", "Phần 3 · theo TÌNH HUỐNG (ngẫu nhiên trong từng tình huống)"),
            "loi": ("3_loi", "Phần 4 · theo LOẠI LỖI (mô hình sai, người lái đúng)")}
COT_HIEN = ["NC", "DAC", "TTC", "EP", "PDMS"]
anh_png = lambda p: np.asarray(Image.open(p).convert("RGB"))
DONG = []
t0 = time.time()
for p, (ten_tep, tieu_de_phan) in TEN_PHAN.items():
    ds = [(k, i) for pp, k, i in CANH if pp == p]
    if not ds:
        continue
    tong = V.Mp4Writer(f"{OUT}/album_{ten_tep}.mp4", FPS)
    mu = MUC_C[[i for _, i in ds]]
    mo = (f"{tieu_de_phan}\n\n{TEN_CHINH} · {len(ds)} cảnh: " + " · ".join(f"{k} {int((mu == j).sum())}" for j, k in enumerate(A.MUC))
          + (f"\n(toàn navtest: {toan})" if p != "loi" else "") + "\n\nhộp đỏ đặc = mô hình · khung xanh lá nét đứt = người lái"
          + "\nphát lại 4 s: xe khác đi đúng như dữ liệu đã ghi")
    the = W.the_chu(mo, HW, 20)
    for _ in range(FPS * 4):
        tong.add(the)
    nhom_truoc = None
    for stt, (k, i) in enumerate(ds):
        tok, fl = TOK[i], FR.get(TOK[i])
        if fl is None:
            print("bỏ", tok, "(không đủ 14 khung)"); continue
        imgs = {c: {} for c in S.CAMS}
        for f in fl[meta.CUR:meta.CUR + 9]:
            for c in S.CAMS:
                if c in f["cams"]:
                    pth = f"{ANH}/{c}/{f['log_name']}/{os.path.basename(f['cams'][c]['data_path'])}"
                    if os.path.exists(pth):
                        imgs[c][meta.frame_key(f, c)] = anh_png(pth)
        muc, ly_do = A.danh_gia(MC[i])
        trajs = {"người lái": (GT[i], MAU_H, "vien"), TEN_CHINH: (TR[CHINH][i], MAU_C, "dac")}
        hang = [(TEN_CHINH, MAU_C, dict(zip(COT_HIEN, MC[i]))), ("người lái", MAU_H, dict(zip(COT_HIEN, MH[i])))]
        ghi = [f"ĐÁNH GIÁ: {muc.upper()} (PDMS {MC[i, 4]:.2f}) · {ly_do}",
               f"cảnh {tok} · {fl[meta.CUR]['map_location']} · v = {V0[i]:.1f} m/s · lệnh lái: {LENH_NGAN[CMD[i]]}",
               f"tình huống: {A.ten_tinh_huong(TH, i)}" + (f" · rẽ: {LOAI[i]}" if LOAI[i] else ""),
               "hộp đỏ đặc = mô hình · khung xanh lá nét đứt = người lái",
               "phát lại 4 s: xe khác đi đúng như dữ liệu đã ghi (không phản ứng theo xe mình)"]
        geoms = MAPS.local(fl[meta.CUR]["map_location"], meta.pose_se2(fl[meta.CUR]))
        khung = S.render_v1(fl, trajs, COT_HIEN, hang, imgs, geoms, fps=FPS, title=f"[{k}] {stt + 1}/{len(ds)} · {muc}",
                            ghi_chu=ghi, tieu_de_bang="Điểm NAVSIM v1 của cảnh này (1 = đạt, 0 = trượt)")
        ten = f"{ten_tep}_{stt + 1:02d}_{dict(zip(A.MUC, ('tot', 'kha', 'te')))[muc]}_{tok}"
        V.write_video(khung, f"{OUT}/canh/{ten}.mp4", FPS)
        Image.fromarray(khung[min(int(FPS * 1.0) + 15, len(khung) - 1)]).save(f"{OUT}/canh/{ten}.png")
        if p != "ngau_nhien" and k != nhom_truoc:
            m = (NHOM_TH if p == "tinh_huong" else NHOM_LOI)[k][0]
            the = W.the_chu(f"{k}\n\n{so(int(m.sum()))} cảnh như vậy trên {so(len(TOK))} ({100 * m.mean():.1f} %)"
                            + ("\ntrong đó mô hình: " + " · ".join(f"{kk} {100 * (MUC_C[m] == j).mean():.0f} %"
                                                                   for j, kk in enumerate(A.MUC)) if p == "tinh_huong" else ""), HW)
            for _ in range(FPS * 2):
                tong.add(the)
            nhom_truoc = k
        for f in khung:
            tong.add(f if f.shape[:2] == HW else W.dat_vao_khung(f, HW))
        DONG.append({"phan": ten_tep, "nhom": k, "token": tok, "danh_gia": muc, "ly_do": ly_do, "lenh": LENH_NGAN[CMD[i]],
                     "tinh_huong": A.ten_tinh_huong(TH, i), "loai_re": LOAI[i], "v": round(float(V0[i]), 2),
                     **{f"{c}_mo_hinh": round(float(MC[i, j]), 4) for j, c in enumerate(COT_HIEN)},
                     "PDMS_nguoi_lai": round(float(MH[i, 4]), 4), "anh": sum(len(v) for v in imgs.values()), "tep": ten})
        print(f"  {ten_tep} {stt + 1}/{len(ds)} {k:22s} {muc:4s} {MC[i, 4]:.2f} | ảnh {DONG[-1]['anh']}/27 | "
              f"{time.time() - t0:.0f} s", flush=True)
    tong.close()
with open(f"{OUT}/album.csv", "w", newline="", encoding="utf-8") as f:
    wr = csv.DictWriter(f, fieldnames=list(DONG[0]))
    wr.writeheader(); wr.writerows(DONG)
print(f"xong {len(DONG)} video cảnh, {sum(os.path.getsize(p) for p in glob.glob(f'{OUT}/**/*', recursive=True) if os.path.isfile(p)) / 1e6:.0f} MB")
""")
w.md("""## Ô 12. Lưu lên Drive + xem nhanh
Video tổng hợp (`album_*.mp4`) và từng cảnh (`canh/`) tải ở tab **Output** hoặc trên Drive. Dưới đây: ảnh chụp giữa video
của mọi cảnh ngẫu nhiên (phần 2) và một cảnh mỗi loại lỗi (phần 4).""")
w.code(r"""
json.dump({"run": RUN, "chinh": CHINH, "seed": SEED, "so_canh": len(TOK), "tong_quan": TQ,
           "luoi": [TOK[i] for i in LUOI], "video": DONG}, open(f"{OUT}/album.json", "w"), ensure_ascii=False, indent=1)
r = rclone("copy", OUT, DST)
print("đã lưu lên Drive:" if r.returncode == 0 else r.stderr[-300:], DST)
for d in DONG:
    if d["phan"] == "1_ngau_nhien":
        print(d["tep"]); display(IImage(f"{OUT}/canh/{d['tep']}.png", width=1000))
da_xem = set()
for d in DONG:
    if d["phan"] == "3_loi" and d["nhom"] not in da_xem:
        da_xem.add(d["nhom"])
        print(d["tep"]); display(IImage(f"{OUT}/canh/{d['tep']}.png", width=1000))
""")
w.save("13_album_canh.ipynb", gpu=False)
