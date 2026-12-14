"""Đo lỗi "bỏ rẽ" (notebook 11): lệnh lái là rẽ, người lái rẽ gắt, nhưng mô hình đi thẳng hoặc rẽ ngược.

Chỉ cần numpy. Toạ độ: hệ xe lúc t, x trước, y trái (y > 0 là lệch trái). Lệnh lái = ego[4:8] one-hot
(trái, thẳng, phải, không rõ), lấy từ metadata (navtest) hoặc từ diem_val.npz (val, notebook 09).

Phân loại một cảnh "rẽ gắt có lệnh" (lệnh trái/phải, người lái lệch > GAT m về đúng phía đó sau 4 s).
Gọi s = +1 (lệnh trái) hoặc −1 (lệnh phải), d = s · y_mô_hình(4 s) = mô hình lệch về phía lệnh bao nhiêu mét:
    d < −THANG              → "rẽ ngược"
    −THANG ≤ d < THANG      → "bỏ rẽ (đi thẳng)"
    d ≥ THANG, NC = 0       → "rẽ nhưng va chạm"
    d ≥ THANG, DAC = 0      → "rẽ nhưng ra khỏi đường"  (đặt xe lệch ngang: lỗi khác hẳn bỏ rẽ)
    d ≥ THANG, còn lại      → "rẽ, không lỗi nặng"
"""
import numpy as np

TEN_LENH = ("trái", "thẳng", "phải", "không rõ")
GAT, THANG, NHE = 5.0, 2.0, 1.0
LOAI = ("bỏ rẽ (đi thẳng)", "rẽ ngược", "rẽ nhưng va chạm", "rẽ nhưng ra khỏi đường", "rẽ, không lỗi nặng")
LOAI_BO_RE = ("bỏ rẽ (đi thẳng)", "rẽ ngược")
NGUOI = ("trái gắt", "trái nhẹ", "thẳng", "phải nhẹ", "phải gắt")


def lenh(ego):
    """ego [N, 20] → chỉ số lệnh [N] (0 trái, 1 thẳng, 2 phải, 3 không rõ)."""
    return np.asarray(ego)[:, 4:8].argmax(1)


def phia(cmd):
    """Lệnh → +1 (trái), −1 (phải), 0 (thẳng / không rõ)."""
    return np.select([cmd == 0, cmd == 2], [1.0, -1.0], 0.0)


def ma_tran_khop(ego, vocab_y4, thang=THANG):
    """[N, 256] bool: quỹ đạo vocab lệch ≥ thang m về phía lệnh rẽ sau 4 s (cảnh lệnh thẳng / không rõ: toàn False).
    Giống WorldModelPlanner.khop_lenh (torch) để numpy và mô hình chọn như nhau."""
    ego = np.asarray(ego, np.float32)
    s = ego[:, 4] - ego[:, 6]                                     # +1 lệnh trái, −1 lệnh phải (đúng như torch)
    return s[:, None] * np.asarray(vocab_y4, np.float32)[None, :] >= thang


def du_phong_mac_dinh(cmd, y4_chon, y4_mac_dinh, thang=THANG):
    """Quy tắc dự phòng (notebook 12): lệnh rẽ, quỹ đạo đang chọn KHÔNG khớp lệnh mà quỹ đạo của công thức mặc định
    (λ = 1, mọi w = 1) khớp lệnh → dùng quỹ đạo mặc định. → mask [N] các cảnh cần đổi. Không dùng nhãn."""
    s = phia(cmd)
    return (s != 0) & (s * y4_chon < thang) & (s * y4_mac_dinh >= thang)


def kieu_nguoi(y4, gat=GAT, nhe=NHE):
    """Độ lệch ngang 4 s của người lái → chỉ số trong NGUOI."""
    return np.select([y4 > gat, y4 > nhe, y4 >= -nhe, y4 >= -gat], [0, 1, 2, 3], 4)


def bang_lenh(cmd, y4_nguoi, gat=GAT, nhe=NHE):
    """Bảng chéo [4 lệnh, 5 kiểu lái của người]: lệnh có khớp với việc người lái làm không (lệnh nhiễu tới đâu)."""
    k = kieu_nguoi(y4_nguoi, gat, nhe)
    out = np.zeros((len(TEN_LENH), len(NGUOI)), int)
    np.add.at(out, (cmd, k), 1)
    return out


def canh_re(cmd, y4_nguoi, gat=GAT):
    """Cảnh rẽ gắt có lệnh đúng: lệnh trái/phải và người lái lệch > gat m về đúng phía lệnh."""
    return (phia(cmd) != 0) & (phia(cmd) * y4_nguoi > gat)


def phan_loai(cmd, y4_nguoi, y4_mo_hinh, nc, dac, gat=GAT, thang=THANG):
    """→ mảng nhãn [N] (chuỗi trong LOAI, "" nếu không phải cảnh rẽ gắt có lệnh)."""
    re_ = canh_re(cmd, y4_nguoi, gat)
    d = phia(cmd) * y4_mo_hinh
    loai = np.full(len(cmd), "", dtype=object)
    loai[re_ & (d < -thang)] = LOAI[1]
    loai[re_ & (d >= -thang) & (d < thang)] = LOAI[0]
    da_re = re_ & (d >= thang)
    loai[da_re & (nc == 0)] = LOAI[2]
    loai[da_re & (nc > 0) & (dac == 0)] = LOAI[3]
    loai[da_re & (nc > 0) & (dac > 0)] = LOAI[4]
    return loai


def tu_re(cmd, y4_nguoi, y4_mo_hinh, gat=GAT, nhe=NHE):
    """Chiều ngược lại: lệnh thẳng, người lái đi thẳng (|y| ≤ nhe) mà mô hình rẽ gắt (|y| > gat)."""
    return (cmd == 1) & (np.abs(y4_nguoi) <= nhe) & (np.abs(y4_mo_hinh) > gat)


def tong_hop(loai, p_mo_hinh, p_nguoi, n_tat_ca):
    """Mỗi loại: số cảnh, % trong các cảnh rẽ gắt có lệnh, PDMS trung bình của mô hình và người lái,
    'mất' = Σ(PDMS người − PDMS mô hình) / n_tat_ca × 100 = số điểm PDMS (toàn tập) lấy lại được nếu loại lỗi này
    được sửa tới mức người lái (trần, không thể đạt hết)."""
    n_re = max(1, int((loai != "").sum()))
    out = {}
    for t in LOAI:
        m = loai == t
        out[t] = {"so_canh": int(m.sum()), "ty_le": float(m.sum() / n_re),
                  "pdms_mo_hinh": float(p_mo_hinh[m].mean()) if m.any() else float("nan"),
                  "pdms_nguoi": float(p_nguoi[m].mean()) if m.any() else float("nan"),
                  "mat": float(np.clip(p_nguoi[m] - p_mo_hinh[m], 0, None).sum() / n_tat_ca * 100)}
    return out


def tach_dac0(loai, dac):
    """Các cảnh DAC = 0 của mô hình chia theo nguồn gốc: bỏ rẽ / rẽ lệch ngang / cảnh không phải rẽ gắt có lệnh."""
    m = dac == 0
    return {"tổng DAC = 0": int(m.sum()),
            "do bỏ rẽ / rẽ ngược": int((m & np.isin(loai, LOAI_BO_RE)).sum()),
            "rẽ nhưng lệch ngang": int((m & (loai == LOAI[3])).sum()),
            "rẽ nhưng va chạm (DAC cũng 0)": int((m & (loai == LOAI[2])).sum()),
            "cảnh khác (không phải rẽ gắt có lệnh)": int((m & (loai == "")).sum())}


# --------------------------------------------------------------------------- val: chọn lại có sửa được không (bước 2)
def tran_chon_lai(P, top, vocab_y4, cmd, bo_re, best, thang=THANG, nguong=0.8):
    """Với các cảnh bỏ rẽ (val, nhãn xấp xỉ): trong top-k hiện tại có quỹ đạo khớp lệnh (lệch ≥ thang m về phía lệnh)
    và tốt (PDMS nhãn ≥ nguong) không? Đây là phần điều kiện "khớp lệnh" trong công thức chọn (bước 2) có thể sửa.

    P [N, 256] PDMS nhãn của từng quỹ đạo vocab; top [N, k] chỉ số top-k; vocab_y4 [256]; best [N] quỹ đạo đang chọn.
    → dict số liệu + 'tang' = PDMS (×100, toàn tập) nếu ở mọi cảnh bỏ rẽ chọn quỹ đạo khớp lệnh tốt nhất trong top-k."""
    s = phia(cmd)
    khop = s[:, None] * vocab_y4[None, :] >= thang                              # [N, 256]
    k_top = np.take_along_axis(khop, top, 1)
    p_top = np.take_along_axis(P, top, 1)
    tot_top = np.where(k_top, p_top, -1).max(1)
    tot_256 = np.where(khop, P, -1).max(1)
    r = np.arange(len(best))
    p_now = P[r, best]
    m = bo_re
    n = max(1, int(m.sum()))
    moi = np.where(m & (tot_top >= 0), np.maximum(tot_top, p_now), p_now)          # chỉ đổi khi tốt hơn
    return {"so_canh_bo_re": int(m.sum()),
            "top_k_co_quy_dao_khop_lenh": float((k_top[m].any(1)).sum() / n),
            "top_k_co_quy_dao_khop_lenh_va_tot": float((tot_top[m] >= nguong).sum() / n),
            "vocab_co_quy_dao_khop_lenh_va_tot": float((tot_256[m] >= nguong).sum() / n),
            "pdms_hien_tai_canh_bo_re": float(p_now[m].mean()) if m.any() else float("nan"),
            "tang": float((moi - p_now).sum() / len(best) * 100)}


def khoi_luong_khop(lp_im, vocab_y4, cmd, thang=THANG):
    """Xác suất p_im (⑦, phần bắt chước) dồn vào các quỹ đạo khớp lệnh [N]: thấp nghĩa là ⑦ không 'nghe' lệnh."""
    p = np.exp(lp_im.astype(np.float64))
    p /= p.sum(1, keepdims=True)
    khop = phia(cmd)[:, None] * vocab_y4[None, :] >= thang
    return (p * khop).sum(1)
