"""Cấu hình mô hình (cấu hình B của đồ án, bản DINOv3 8 × 8 token mỗi ảnh).

Đổi 1 cam → 3 cam: cams=("CAM_F0", "CAM_L0", "CAM_R0"). F0 giữ 64 token, cam bên gộp còn 32 (trung bình từng cặp hàng),
nên 3 cam × 2 thời điểm = 256 token ảnh như sổ tay. CAM_F0 phải đứng đầu: hàng 1–64 của z_t là F0 lúc t, ⑥ cắt hàng 0–64.
"""
from dataclasses import asdict, dataclass, field


@dataclass
class Cfg:
    cams: tuple = ("CAM_F0",)
    side_tokens: int = 32                 # cam khác F0: 64 → 32 token
    d: int = 384                          # bề rộng token (DINOv3 ViT-S = 384)
    feat_dim: int = 384                   # bề rộng đặc trưng đọc từ đĩa
    heads: int = 6
    ffn: int = 1536
    dropout: float = 0.1
    fusion_layers: int = 4                # ⑤
    plan_layers: int = 2                  # ⑦
    wm_layers: int = 6                    # ⑥
    bev_layers: int = 2                   # ⑧
    n_vocab: int = 256
    top_k: int = 16                       # ⑦ giữ 16 ứng viên cho ⑥
    n_neg_top: int = 2                    # khi train: 2 ứng viên âm lấy trong top-16 ...
    n_neg_rand: int = 1                   # ... + 1 ứng viên âm ngẫu nhiên trong vocab
    n_dt: int = 4                         # bảng E(Δ): Δ = 0.5, 1, 1.5, 2 s; mặc định dùng Δ = 2 s
    dt_idx: int = 3
    # gộp điểm (mục 7.4, 0.6 của sổ tay)
    w_im: float = 1.0
    w_sub: tuple = (1.0, 1.0, 1.0, 1.0, 1.0)  # NC, DAC, TTC, EP, C
    lam: float = 1.0
    # loss
    tau: float = 10.0                     # nhãn mềm softmax(−d²/τ), d tính bằng mét
    loss_w: dict = field(default_factory=lambda: {"im": 1.0, "sub": 1.0, "wm": 0.5, "rr": 0.5, "bev": 0.5})
    # chuẩn hoá đầu vào
    traj_scale: tuple = (40.0, 10.0)      # x/40, y/10 (④)
    ego_scale: tuple = (10.0, 2.0, 3.0, 3.0, 1.0, 1.0, 1.0, 1.0) + (20.0, 5.0, 1.0) * 4
    # f3_v2 (notebook 11, 12: mô hình bỏ rẽ / đặt quỹ đạo rẽ lệch ngang). Mặc định tắt = giống hệt f3_v1.
    cmd_embed: bool = False               # ⑦: cộng E_lệnh[lệnh lái] (học được, khởi tạo 0) vào từng truy vấn quỹ đạo
    sub_loss_w: tuple = (1.0, 1.0, 1.0, 1.0, 1.0)   # trọng số từng điểm phụ trong L_sub (NC, DAC, TTC, EP, C)
    w_mau_re: float = 1.0                 # lấy mẫu train: cảnh người lái lệch > 5 m sau 4 s được lấy nhiều gấp w lần
    w_mau_kho: float = 1.0                # ... cảnh "khó đặt ngang": ≥ 25 % trong 16 quỹ đạo vocab gần người lái nhất có DAC = 0

    @property
    def tok_per_cam(self):
        return {c: (64 if c == "CAM_F0" else self.side_tokens) for c in self.cams}

    @property
    def n_img(self):
        return 2 * sum(self.tok_per_cam.values())

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        d = dict(d)
        for k in ("cams", "w_sub", "traj_scale", "ego_scale", "sub_loss_w"):
            if k in d:
                d[k] = tuple(d[k])
        return Cfg(**d)
