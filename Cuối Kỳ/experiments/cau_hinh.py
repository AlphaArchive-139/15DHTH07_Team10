#!/usr/bin/env python3
"""
Tập trung MỌI siêu tham số, hạt giống và cấu hình thí nghiệm của đề tài DA-08.
Đặt tại: experiments/cau_hinh.py
"""

from pathlib import Path

# --------------------------------------------------------------------------- #
# Đường dẫn chuẩn của dự án
# --------------------------------------------------------------------------- #
THU_MUC_GOC = Path(__file__).resolve().parents[1]
THU_MUC_DATA = THU_MUC_GOC / "data"
THU_MUC_RAW = THU_MUC_DATA / "raw"
THU_MUC_CACHE = THU_MUC_DATA / "cache"
THU_MUC_RESULTS = THU_MUC_GOC / "results"
THU_MUC_HINH = THU_MUC_RESULTS / "hinh"

# --------------------------------------------------------------------------- #
# Dữ liệu & Tiền xử lý
# --------------------------------------------------------------------------- #
DANH_SACH_LOP = ["cloudy", "foggy", "rainy", "shine", "sunrise"]
SO_LOP = len(DANH_SACH_LOP)
TONG_ANH_THAM_CHIEU = 1530

KICH_THUOC_ANH = 64
SO_KENH_MAU = 3
SO_CHIEU_THO = KICH_THUOC_ANH * KICH_THUOC_ANH * SO_KENH_MAU  # 12.288
CHE_DO_TRUNG = "giu"  # "giu" hoặc "bo_trung"

# --------------------------------------------------------------------------- #
# Hạt giống & Giao thức kiểm chứng (Validation)
# --------------------------------------------------------------------------- #
SEED_GOC = 42
SEED_EDA = 42
SEED_KIEM_THU = 123

SO_FOLD_CV = 5
SO_LAN_LAP_CV = 5  # Kiểm định chéo phân tầng 5 phần, lặp 5 lần

# --------------------------------------------------------------------------- #
# Siêu tham số gom cụm k-means & giảm chiều PCA
# --------------------------------------------------------------------------- #
SO_CUM_CHINH = 5
SO_LAN_KHOI_TAO_KMEANS = 10  # n_init = 10
SO_LAN_LAP_THI_NGHIEM = 10   # Lặp toàn bộ quy trình 10 lần với hạt giống khác nhau
MAX_ITER_LLOYD = 300
TOL_LLOYD = 1e-6

TY_LE_MAU_TRAN_CHIEU = [0.10, 0.25, 0.50, 1.00]
DANH_SACH_K_QUET = [2, 5, 10, 20, 50, 100, 200]  # Mức cuối n - 1 tự động thêm theo n thực tế
SO_PC_TRUC_QUAN = 12
SO_ANH_TIEU_BIEU_MOI_PC = 9
NGUONG_PHUONG_SAI_TICH_LUY = 0.95

# --------------------------------------------------------------------------- #
# Siêu tham số đối chứng có giám sát & Hướng mở rộng (Chiều sâu)
# --------------------------------------------------------------------------- #
C_LOGISTIC = 1.0
MAX_ITER_LOGISTIC = 1000

# Hướng chiều sâu: So găng 4 phép giảm chiều + Friedman / Nemenyi
SO_CHIEU_PCA_TRUNG_GIAN_LDA = 50   # Siêu tham số ẩn khi chiếu trước PCA để tránh S_W suy biến
SO_CHIEU_LDA_TOI_DA = SO_LOP - 1   # 4 chiều cho 5 lớp
SO_BIN_BIEU_DO_MAU = 16           # Số bin mỗi kênh màu cho SVD cắt cụt trên histogram
DANH_SACH_K_SO_GANG = [2, 4, 10, 20, 50, 100]
ALPHA_KIEM_DINH = 0.05             # Mức ý nghĩa cho kiểm định Friedman và hậu kiểm Nemenyi
