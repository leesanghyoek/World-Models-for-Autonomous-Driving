# World Model cho xe tự lái trên NAVSIM (đồ án)

Mô hình chọn quỹ đạo 4 s cho xe, theo **cấu hình B** của đồ án:

- ⑦ chấm nhanh 256 quỹ đạo mẫu (kiểu Hydra-MDP).
- ⑥ "tưởng tượng" 2 s tới cho 16 ứng viên rồi chấm lại (kiểu WoTE).
- Khối gộp điểm chọn quỹ đạo cuối.

Đặc trưng ảnh ① là DINOv3 ViT-S+/16 (`dinov3_splus16_…`), đã mã hoá sẵn: mỗi ảnh 8 × 8 = 64 token × 384.

| Khối | Vào → Ra | Tham số |
|---|---|---|
| ② gộp + nhúng camera/thời điểm/vị trí | `[B, n_img, 384]` (n_img = 128 với 1 cam, 256 với 3 cam) | ≈ 0.1M |
| ③ Ego MLP | 20 số → `[B, 1, 384]` | ≈ 0.1M |
| ⑤ Fusion, 4 lớp Transformer | `[B, 1 + n_img, 384]` → z_t | ≈ 7.1M |
| ④ mã hoá quỹ đạo | `[…, 8, 4]` → `[…, 384]` | ≈ 0.16M |
| ⑦ Planner, 2 lớp giải mã + 6 đầu MLP | 256 quỹ đạo → `[B, 256, 6]` → Score → top-16 | ≈ 5.6M |
| ⑥ World model, 6 lớp AdaLN-Zero, 66 token | `[B·K, 66, 384]` → ẑ `[B, K, 64, 384]`, 5 điểm | ≈ 16.7M |
| ⑧ Đầu BEV (chỉ khi train) | z_t → `[B, 3, 64, 64]` | ≈ 5M |

Chọn quỹ đạo: `Final = Score₇ + λ·log ŝ`, lấy argmax, tra `vocab`, ra `[B, 8, 3]`.

Hàm loss: `L = L_im + L_sub + 0.5·L_wm + 0.5·L_rr + 0.5·L_bev`.

## Chạy trên Kaggle

| Bước | Notebook | Máy | Ra |
|---|---|---|---|
| 0 | `ma_hoa_dinov3` (repo đồ án) | GPU | `My Drive/navsim_feat/<phiên bản>/…/CAM_xx.npy` |
| 1 | `notebooks/01_chuan_bi_du_lieu.ipynb` | CPU | `My Drive/navsim_scene/dinov3_splus16_512x256_crop60_pool8x8_v1/navtrain_50000/` |
| 2 | `notebooks/02_train.ipynb` | GPU T4 | `My Drive/navsim_ckpt/<RUN>/{last,best}.pt`. Mặc định `f3_v3` (= f3_v2 nhưng không lấy thêm cảnh khó đặt ngang). f3_v2: train tiếp từ `f3_v1/best.pt` với nhúng lệnh lái vào ⑦ (`cmd_embed`), lấy mẫu cảnh rẽ gắt × 3 / khó đặt ngang × 2, L_sub DAC × 2, L_bev × 1 (các cờ trong `Cfg`, tắt hết = f3_v1) |
| 3 | `notebooks/03_du_doan_navtest.ipynb` | GPU T4 | `My Drive/navsim_eval/navtest/<RUN>/du_doan.npz` (quỹ đạo `[8, 3]` cho ≈ 12 146 cảnh navtest) |
| 4 | `notebooks/04_cham_diem_navsim.ipynb` | CPU | `My Drive/navsim_eval/navtest/<RUN>/ket_qua/*.csv`: PDMS **chính thức** của navsim v1.1 |
| 5 | `notebooks/05_video_minh_hoa.ipynb` | CPU | `My Drive/navsim_eval/navtest/<RUN>/video/*.mp4`: clip từng cảnh (ảnh camera thật + bản đồ từ trên xuống) |
| 6 | `notebooks/06_navsim_v2_warmup.ipynb` | GPU T4 | `My Drive/navsim_eval/warmup_two_stage/<RUN>/`: EPDMS **chính thức** của navsim v2.2 (hai giai đoạn, cảnh tổng hợp 3DGS) |
| 7 | `notebooks/07_minh_hoa_v1_v2.ipynb` | CPU | `My Drive/navsim_eval/warmup_two_stage/<RUN>/minh_hoa/`: hình so sánh v1 / v2 GĐ1 / GĐ2, điểm theo độ lệch xuất phát, video cảnh gốc → cảnh GĐ2 |
| 8 | `notebooks/08_so_sanh_1cam_3cam.ipynb` | CPU | `My Drive/navsim_eval/so_sanh/<RUN_A>_vs_<RUN_B>/`: so từng cảnh hai lần train (v1 + v2 GĐ2, khoảng tin cậy), nguyên nhân lỗi còn lại → hướng sửa, video 3 cam + bản đồ + bảng điểm |
| 9 | `notebooks/09_chon_trong_so.ipynb` | GPU | `My Drive/navsim_eval/chon_trong_so/<RUN>/`: dò trọng số chọn quỹ đạo (w_NC … w_C, λ, top-k) trên val của navtrain, kiểm định chéo theo log, `trong_so_chon.json` cho notebook 03 / 06 (phương án `mo_hinh_ts`) |
| 10 | `notebooks/10_video_benchmark.ipynb` | CPU | `My Drive/navsim_eval/navtest/<RUN>/video_benchmark/`: video benchmark của mô hình cuối (`mo_hinh_ts`): bảng PDMS so với số công bố, điểm theo tình huống, cảnh lái tốt / world model sửa / trọng số dò sửa và làm hỏng / lỗi còn lại, 3 camera thật + bản đồ + bảng điểm |
| 11 | `notebooks/11_do_bo_re.ipynb` | CPU | `My Drive/navsim_eval/navtest/<RUN>/do_bo_re/`: đo lỗi "bỏ rẽ" (lệnh rẽ mà mô hình đi thẳng) và "rẽ nhưng lệch ngang" trên navtest, độ tin cậy của lệnh lái, và trên val (`diem_val.npz` của 09): top-k có sẵn quỹ đạo khớp lệnh không → có nên thêm điều kiện khớp lệnh vào công thức chọn |
| 12 | `notebooks/12_quy_tac_lenh.ipynb` | CPU | `My Drive/navsim_eval/chon_trong_so/<RUN>/quy_tac_lenh/`: trên val (`diem_val.npz` của 09) tách nguyên nhân bỏ rẽ (λ hay w_DAC), so 3 quy tắc khớp lệnh (dự phòng mặc định, chỉ chọn ứng viên khớp lệnh, thưởng `w_cmd`) bằng kiểm định chéo theo log, ghi `quy_tac_lenh.json` → notebook 03 (`LENH = True`, thêm `mo_hinh_lenh`) → notebook 04 Ô 14 |
| 13 | `notebooks/13_album_canh.ipynb` | CPU | `My Drive/navsim_eval/navtest/<RUN>/album/`: album cảnh **chọn ngẫu nhiên** để tự đánh giá mô hình: `tong_quan.png` (phân bố điểm từng cảnh, nguyên nhân cảnh tệ, % tốt / khá / tệ theo tình huống), lưới bản đồ 180 cảnh, video 20 cảnh ngẫu nhiên + 3 cảnh mỗi tình huống + 3 cảnh mỗi loại lỗi (3 camera thật + bản đồ + bảng điểm), `album.csv` |

Các notebook đều cần secret `RCLONE_CONF`, tức file cấu hình rclone đã dùng để tải dữ liệu lên Drive. Notebook tự `git clone` repo này.

**Chấm điểm chính thức (bước 3–4).** Notebook 04 tạo môi trường Python 3.9 riêng bằng `uv`, cài navsim v1.1 + nuplan-devkit v1.2,
tạo metric cache cho navtest (lưu lên Drive để dùng lại) rồi gọi đúng `navsim.evaluate.pdm_score` (`navsim_eval/score.py`).
Hai phương án mốc đi kèm để kiểm tra bộ chấm: quỹ đạo người lái (phải ≈ 94.8) và vận tốc không đổi (≈ 20.6).

**NAVSIM v2 (bước 6).** Notebook 06 cài navsim v2.2 (commit cố định) trong môi trường Python 3.9 riêng, tải bộ `warmup_two_stage`
(1.16 GB, HuggingFace OpenDriveLab/OpenScene), gom đầu vào bằng đúng `SceneLoader` của navsim (`navsim_eval/v2_dump.py`).
Cảnh thật (giai đoạn 1) dùng đặc trưng DINOv3 có sẵn trên Drive; ảnh cảnh tổng hợp (giai đoạn 2) được mã hoá lại bằng
`prep/dino.py` và kiểm tra khớp đặc trưng lúc train (cosine ≥ 0.99). Điểm EPDMS do `run_pdm_score_from_submission.py` của navsim
tính (`navsim_eval/v2_score.py`). Cảnh tổng hợp không có quỹ đạo người lái nên không có mốc "người lái" ở v2.

**Minh hoạ v1 + v2 (bước 7).** Notebook 07 không chấm lại: đọc kết quả của 04, 05, 06, đọc cảnh tổng hợp bằng
`prep/v2_viz.py` (không cần navsim), tính độ lệch của từng điểm xuất phát GĐ2 so với người lái thật và tim làn, rồi vẽ hình + video.

**So sánh hai lần train (bước 8).** Notebook 08 đọc kết quả 03, 04, 06 của `RUN_A` (mặc định `f0_v1`, 1 cam) và `RUN_B`
(`f3_v1`, 3 cam): chênh từng cảnh theo tình huống có khoảng tin cậy, nguyên nhân các cảnh điểm thấp (Ô 8 xếp loại lỗi theo số điểm
mất kèm hướng sửa), và video từng cảnh: ảnh L0, F0, R0 có chiếu quỹ đạo của hai mô hình, bản đồ, bảng điểm.

**Dò trọng số chọn quỹ đạo (bước 9), không train lại.** Công thức chọn `Score = w_im·log p_im + Σ w·log(điểm phụ)`, top-k,
`Final = Score + λ·log ŝ` đang để mọi trọng số = 1, λ = 1, k = 16. Notebook 09 chạy `best.pt` một lần trên val của navtrain,
⑥ chấm cả 256 quỹ đạo, rồi dò bằng numpy (`wmad/chon_trong_so.py`) với PDMS xấp xỉ tra từ `labels.npy`. Mức tăng báo cáo là
mức **ngoài mẫu** (kiểm định chéo 4 phần theo log, khoảng tin cậy bootstrap theo log). Không dò trên navtest.
Dùng: notebook 03 với `TRONG_SO = True` thêm phương án `mo_hinh_ts` vào `du_doan.npz` (`wmad/predict.py: dung_trong_so`),
notebook 04 Ô 13 so `mo_hinh_ts` với `mo_hinh_lam1` từng cảnh trên navtest; notebook 06 cũng có `TRONG_SO`.

**3 cam (mặc định từ 2026-12-13):** notebook 01 và 02 mặc định 3 cam (F0, L0, R0), lần train `f3_v1` khởi tạo từ `f0_v1/best.pt`.
1. Notebook 01: thư mục trên Drive đã có cảnh + nhãn nên chỉ gom thêm `frames_CAM_L0.npy`, `frames_CAM_R0.npy` (≈ 4.5 GB mỗi cam).
2. Notebook 02: tải ≈ 14 GB về đĩa Kaggle (ô 6 in dung lượng trống trước khi tải), train `f3_v1`.
3. Notebook 03, 06 đọc danh sách cam từ checkpoint và gom đặc trưng đúng các cam đó (`wmad/predict.py` ghép ảnh bằng
   `prep/build.ghep_anh`, cùng thứ tự token như lúc train). Notebook 04 (ô 12) so `f3_v1` với `f0_v1` từng cảnh, có khoảng tin cậy.
Quay về 1 cam: `CAMS = ["CAM_F0"]`, `INIT_FROM = None`, `RUN` khác.

## Định dạng thư mục dữ liệu (notebook 01 tạo)

| File | Shape, kiểu | Nội dung |
|---|---|---|
| `index.npz` | `token`, `log` `[N]`; `ego [N, 20]`; `gt [N, 8, 3]`; `row_t`, `row_tm`, `row_fut [N]`; `split [N]` | trạng thái xe, quỹ đạo thật (hệ xe lúc t), hàng khung t / t − 0.5 s / t + 2 s (−1 = thiếu), 0 = train, 1 = val |
| `frames_CAM_xx.npy` | `[M, 64, 384]` fp16 | đặc trưng mỗi khung; cam bên được gộp còn 32 token lúc đọc |
| `frames_ok_CAM_xx.npy` | `[M]` uint8 | khung đã có đặc trưng |
| `frame_keys_CAM_xx.txt` | M dòng | khoá `log_name/mã_file` của từng hàng (đủ 8 cam) |
| `vocab.npy` | `[256, 8, 4]` | k-means trên quỹ đạo thật (x, y, cos θ, sin θ) |
| `labels.npy` | `[N, 257, 5]` fp16 | NC, DAC, TTC, EP, C của 256 vocab và quỹ đạo thật (hàng 256) |
| `label_mask.npy` | `[N, 5]` | điểm nào có nhãn (DAC = 0 nếu không có bản đồ) |
| `bev.npy` | `[N, 3, 64, 64]` uint8 | xe/vật cản, người, mặt đường; ô 1 m; hàng 0 = phía trước; cột 0 = bên trái |
| `bev_mask.npy`, `meta.json` | | |

**Nhãn PDM là bản xấp xỉ** (`prep/labels.py`). Nó tính va chạm bằng hộp chữ nhật xoay ở 8 bước × 0.5 s, mặt đường lấy từ bản đồ nuPlan, và dùng các ngưỡng comfort của navsim v1.1. Bản này không có bộ điều khiển LQR và không có tuyến đường thật. Vì vậy PDMS in ra khi train chỉ để so sánh các lần chạy, không phải điểm NAVSIM chính thức.

## Kiểm tra code

```bash
python3 tests/test_prep.py        # chỉ cần numpy + PIL: đọc pickle an toàn, cảnh, khung, vocab, nhãn PDM, BEV
python tests/smoke_model.py       # cần PyTorch (notebook 02, Ô 5): shape, tham số, loss giảm, 1 cam → 3 cam
python3 notebooks/make_notebooks.py   # sinh lại các notebook
```

## Cấu trúc

```
wmad/   config.py  model.py (②③④⑤⑦⑥⑧)  losses.py  data.py  train.py  viz.py  fake.py
prep/   meta.py (pickle an toàn, cảnh 14 khung)  labels.py (nhãn PDM xấp xỉ, BEV, k-means)  scene_viz.py (vẽ cảnh, video)
        dino.py (mã hoá ảnh DINOv3 giống notebook mã hoá, cho ảnh chưa có đặc trưng)
        v2_viz.py (đọc cảnh tổng hợp navsim v2 không cần navsim, hình + video so sánh v1 / v2)
        compare_viz.py (so hai lần train: 3 ảnh camera + bản đồ + bảng điểm, hình chênh lệch theo tình huống)
        album_viz.py (notebook 13: chọn cảnh ngẫu nhiên, hình tổng quan tốt / khá / tệ, lưới bản đồ nhiều cảnh)
        drivable.py (bản đồ nuPlan)  build.py (ghép cảnh, bảng khung)
wmad/predict.py  chạy mô hình trên cảnh không nhãn (navtest), mốc vận tốc không đổi, áp bộ trọng số chọn của notebook 09
wmad/chon_trong_so.py  dò trọng số chọn quỹ đạo trên val (notebook 09): chấm 256 quỹ đạo một lần, chọn bằng numpy, kiểm định chéo
wmad/lenh_lai.py  đo lỗi bỏ rẽ (notebook 11): phân loại cảnh rẽ gắt có lệnh, trần điểm, chọn lại có sửa được không;
                  quỹ đạo khớp lệnh, quy tắc dự phòng (notebook 12)
navsim_eval/  metric_cache.py  score.py   (navsim v1.1)   v2_dump.py  v2_score.py   (navsim v2.2)   — chạy trong môi trường navsim, Python 3.9
tests/  test_prep.py  smoke_model.py
notebooks/  make_notebooks.py → 01_chuan_bi_du_lieu, 02_train, 03_du_doan_navtest, 04_cham_diem_navsim, 05_video_minh_hoa, 06_navsim_v2_warmup, 07_minh_hoa_v1_v2, 08_so_sanh_1cam_3cam, 09_chon_trong_so, 10_video_benchmark, 11_do_bo_re, 12_quy_tac_lenh, 13_album_canh
```
