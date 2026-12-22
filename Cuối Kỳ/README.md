# DA-08: Nhìn ảnh đoán trời — Gom cụm k-means và Giảm chiều PCA tự viết

Đề tài khảo sát cấu trúc ẩn trong bộ dữ liệu ảnh thời tiết 5 lớp (`cloudy`, `foggy`, `rainy`, `shine`, `sunrise`) bằng các thuật toán **PCA (SVD & thủ thuật ma trận Gram)**, **k-means++**, **Silhouette Score** và **Adjusted Rand Index (ARI)** tự cài đặt từ đầu bằng NumPy. Mục tiêu nghiên cứu cốt lõi là trả lời câu hỏi: *Thời tiết có phải là cấu trúc biến thiên mạnh nhất trong dữ liệu ảnh này hay không?*

---

## Cấu trúc thư mục dự án

```text
├── data/
│   ├── nap.py                 # Nạp ảnh, kiểm kê 9 mục, phát hiện trùng lặp MD5 & pixel
│   └── tien_xu_ly.py          # Làm sạch, mã hóa nhãn, Stratified 5-Fold & kiểm thử không rò rỉ
├── models/
│   ├── kmeans.py              # Khởi tạo k-means++ và vòng lặp Lloyd tự viết bằng NumPy
│   ├── giam_chieu.py          # PCA tự viết qua SVD và thủ thuật ma trận Gram (n << p)
│   └── do_do.py               # Hệ số bóng (Silhouette) và ARI (bảng chéo + tổ hợp C(n,2)) tự viết
├── experiments/
│   ├── cau_hinh.py            # Tập trung MỌI siêu tham số và hạt giống tại một nơi duy nhất
│   ├── chay.py                # Thí nghiệm kiểm chứng trần số chiều min(n - 1, p) theo tỉ lệ mẫu
│   └── quet_k.py              # Quét k ∈ {2, 5, 10, 20, 50, 100, 200, n-1} tối ưu bộ nhớ & BLAS
├── analysis/
│   ├── kham_pha.py            # Khám phá dữ liệu ban đầu (EDA) & xuất kiểm kê
│   ├── phan_tich_ket_qua.py   # Lưới 12 PC + 9 ảnh tiêu biểu, bảng chéo, baseline 2 đặc trưng & supervised
│   └── ve_hinh.py             # Thư viện vẽ biểu đồ dùng chung & xuất toàn bộ hình từ results/
├── tests/
│   └── test_thuat_toan.py     # Bộ kiểm thử xác minh các thuật toán tự viết khớp scikit-learn
├── app/
│   └── ung_dung.py            # Ứng dụng minh họa 6 màn hình chạy hoàn toàn OFFLINE
├── results/                   # Chứa các bảng CSV, báo cáo tổng hợp và thư mục con hinh/ (300 DPI)
└── requirements.txt           # Danh sách thư viện cần thiết
```

---

## Cài đặt môi trường

Khuyến nghị sử dụng môi trường ảo Python ($\ge 3.10$) và cài đặt các gói phụ thuộc:

```bash
pip install -r requirements.txt
```
Trong directory này không có file dataset cần thiết, các bạn hãy vào phần release của nhóm để tải cụm file cần thiết.

https://github.com/AlphaArchive-139/15DHTH07_Team10/releases/tag/Dataset

---

## Ba lệnh tái tạo toàn bộ kết quả và hình vẽ

Đặt dữ liệu ảnh gốc vào `data/raw/<ten_lop>/` và thực thi tuần tự **đúng 3 lệnh** sau từ thư mục gốc của dự án:

### Lệnh 1: Tiền xử lý, kiểm thử không rò rỉ & xác minh thuật toán khớp `scikit-learn`
Kiểm kê dữ liệu, xác minh giao thức chia phân tầng 5 phần (Stratified 5-Fold) không rò rỉ thông tin và kiểm thử toàn bộ hàm tự viết (`PCA`, `k-means++`, `ARI`, `Silhouette`).
```bash
python data/tien_xu_ly.py && python tests/test_thuat_toan.py
```

### Lệnh 2: Khảo sát trần số chiều $\min(n - 1, p)$ và quét tham số $k$
Chạy thí nghiệm trần số chiều trên các tỉ lệ mẫu (10%, 25%, 50%, 100%) và quét $k \in \{2, 5, 10, 20, 50, 100, 200, n-1\}$ (mỗi cấu hình lặp 10 lần với hạt giống khác nhau, `n_init=10`). Kết quả lưu ra `results/tran_chieu.csv` và `results/quet_k.csv`.
```bash
python experiments/chay.py --tran-chieu --chi-quet-k && python experiments/quet_k.py
```
*(Ghi chú: File `experiments/quet_k.py` tự động ghi nối từng dòng kết quả vào CSV; nếu bị gián đoạn giữa chừng trên máy ít RAM, có thể chạy tiếp phần còn lại bằng `python experiments/quet_k.py --tiep-tuc`).*

### Lệnh 3: Phân tích chuyên sâu, đối chứng & sinh toàn bộ hình báo cáo
Xuất lưới 12 thành phần chính đầu kèm 9 ảnh tiêu biểu mỗi trục, lập bảng chéo cụm $\times$ nhãn (phân tích cặp `cloudy–foggy`), chạy baseline 2 đặc trưng (độ sáng $V$, độ bão hòa $S$), đối chứng phân lớp có giám sát (`LogisticRegression`) và vẽ toàn bộ biểu đồ vào `results/hinh/`.
```bash
python analysis/phan_tich_ket_qua.py && python analysis/ve_hinh.py
```

---

## Khởi chạy ứng dụng minh họa 6 màn hình (Offline)

Ứng dụng đọc trực tiếp kết quả đã lưu trong `results/` và cache cục bộ, hoạt động hoàn toàn không cần kết nối Internet:

```bash
streamlit run app/ung_dung.py --browser.gatherUsageStats false
```
