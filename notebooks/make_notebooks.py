"""Sinh 2 notebook Kaggle: 01_chuan_bi_du_lieu.ipynb (CPU) và 02_train.ipynb (GPU T4).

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
**Chuyển sang 3 cam:** đặt `CAMS_LUU = ["CAM_F0", "CAM_L0", "CAM_R0"]` rồi chạy lại. Notebook dùng lại cảnh và nhãn đã có, chỉ gom thêm đặc trưng cam mới.
""")
a.md("## Ô 1. Cấu hình")
a.code(rf'''
import os, re, io, sys, json, time, glob, shutil, zipfile, tarfile, subprocess
import numpy as np

REPO = "{REPO}"
FEAT_VER = "{FEAT_VER}"          # thư mục đặc trưng do notebook mã hoá tạo
CAMS_LUU = ["CAM_F0"]            # 3 cam: ["CAM_F0", "CAM_L0", "CAM_R0"]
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
Mặc định **1 cam (F0)**: 64 token × 2 thời điểm = 128 token ảnh, z_t `[B, 129, 384]`.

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

**Chuyển sang 3 cam:** chạy lại notebook 01 với 3 cam, rồi ở đây đặt `CAMS = ["CAM_F0", "CAM_L0", "CAM_R0"]`, `RUN` mới,
`INIT_FROM = "<RUN 1 cam>/best.pt"` để khởi tạo từ mô hình 1 cam.
""")
b.md("## Ô 1. Cấu hình")
b.code(rf'''
import os, re, sys, json, time, zipfile, subprocess
import numpy as np

REPO = "{REPO}"
FEAT_VER = "{FEAT_VER}"
DATA = f"gdrive:navsim_scene/{{FEAT_VER}}/navtrain_50000"   # thư mục notebook 01 đã tạo (thêm đuôi _chi_t nếu 01 dùng THIEU_TM05 = "dung_t")
CAMS = ["CAM_F0"]                 # 3 cam: ["CAM_F0", "CAM_L0", "CAM_R0"]
RUN = "f0_v1"                     # tên lần chạy; checkpoint ở gdrive:navsim_ckpt/<RUN>
INIT_FROM = None                  # vd. "f0_v1/best.pt" khi train 3 cam từ mô hình 1 cam
EPOCHS, BATCH, LR = 20, 64, 3e-4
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
Kiểm tra shape từng khối, số tham số (⑤ ≈ 7.1M, ⑥ ≈ 16M), loss giảm, chọn quỹ đạo, nạp mô hình 1 cam vào mô hình 3 cam.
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
Chỉ tải file cần cho các cam đang dùng. 50k cảnh, 1 cam ≈ 5 GB.""")
b.code(r'''
t = time.time()
can = ["index.npz", "meta.json", "vocab.npy", "labels.npy", "label_mask.npy", "bev.npy", "bev_mask.npy"]
can += [f"frames_{c}.npy" for c in CAMS] + [f"frames_ok_{c}.npy" for c in CAMS]
inc = sum([["--include", f] for f in can], [])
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
cfg = Cfg(cams=tuple(CAMS))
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
