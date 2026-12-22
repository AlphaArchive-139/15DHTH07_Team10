# Đề D63 (UCI HIGGS) – Tổng hợp Yêu cầu A, B, C

Mã nguồn Python thực hiện trọn vẹn 3 phần của bài tập cá nhân/nhóm trên bộ dữ liệu **UCI HIGGS** (`BTCN_2033210424.csv`), được gộp trong một file duy nhất `HIGGS.py`. Tất nhiên, các file part vẫn có thể chạy được, đơn giản là rút gọn lại cho nó tiện hơn thôi.

## 1. Cấu trúc nội dung

* **Phần A – Chuẩn bị dữ liệu và khám phá:**
  * Đọc dữ liệu, báo cáo kích thước và kiểu cột.
  * Tạo bảng kiểm kê chất lượng dữ liệu gốc và đếm bản ghi trùng.
  * Phát hiện ngoại lai bằng 3 phương pháp: IQR $1,5\times$, điểm $z$ ($|z|>3$) và $z$ hiệu chỉnh (MAD, $|z|>3,5$).
  * Xử lý dữ liệu: bỏ trùng, điền khuyết bằng trung vị, giữ nguyên ngoại lai.
  * Xuất 6 biểu đồ (`h1` đến `h6`) và bảng số liệu phục vụ nhận xét.
* **Phần B – Hồi quy (biến mục tiêu `m_bb`):**
  * Loại bỏ `nhan` và `m_bb` khỏi biến độc lập; chia tập 80/20 (`SEED = 424`).
  * Pipeline: điền khuyết (trung vị) $\rightarrow$ chuẩn hoá $\rightarrow$ mô hình (khớp chỉ trên tập huấn luyện).
  * Huấn luyện và so sánh hồi quy tuyến tính thường (OLS), Ridge và Lasso (kèm 5-fold CV chọn `alpha`).
  * Xuất bảng đánh giá (`MSE`, `RMSE`, `MAE`, `R²`), hệ số mô hình và 3 biểu đồ (`b1` đến `b3`).
* **Phần C – Phân lớp (biến mục tiêu `nhan`):**
  * Chia tập 80/20 phân tầng (`stratify=y`).
  * Đánh giá 3 họ thuật toán khác nhau: Hồi quy logistic, Rừng ngẫu nhiên (`n_estimators=300`) và k láng giềng (`k=15`).
  * Kiểm định chéo phân tầng 5 phần (trung bình ± độ lệch chuẩn) và đánh giá trên tập kiểm tra.
  * Xuất ma trận nhầm lẫn, đường cong ROC, độ quan trọng đặc trưng và 3 biểu đồ (`c1` đến `c3`).

## 2. Cấu trúc thư mục yêu cầu

```text
../Cá Nhân/
├── models/
│   └── BTCN_2033210424.csv
└── results/          # Tự động tạo khi chạy script
```

## 3. Cài đặt và chạy chương trình

```bash
# Cài đặt thư viện cần thiết
pip install numpy pandas matplotlib scikit-learn

# Chạy toàn bộ Phần A, B và C
python3 HIGGS.py

# Chạy các phần riêng biệt
python3 partA.py
python3 partB.py
python3 partC.py

```

## 4. Kết quả đầu ra (`../Cá Nhân/results/`)

* **Bảng dữ liệu (.csv):** `bang_kiem_ke.csv`, `bang_ngoai_lai.csv`, `du_lieu_sach.csv`, `bang_ket_qua_hoi_quy.csv`, `he_so_mo_hinh.csv`, `bang_cv_phan_lop.csv`, `bang_test_phan_lop.csv`, `do_quan_trong_dac_trung.csv`.
* **Biểu đồ (.png):**
  * Phần A: `h1_phan_bo_lop.png` – `h6_ngoai_lai.png`
  * Phần B: `b1_du_doan_theo_that.png`, `b2_phan_du.png`, `b3_r2_theo_alpha.png`
  * Phần C: `c1_ma_tran_nham_lan.png`, `c2_roc.png`, `c3_cv.png`
