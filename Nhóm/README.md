# Đề tài N01: Nhận dạng chữ số viết bằng bút cảm ứng (`pendigits`)

Bài tập nhóm môn **Học Máy (Machine Learning)** sử dụng bộ dữ liệu **UCI Pen-Based Recognition of Handwritten Digits (`pendigits`)** gồm 10.992 mẫu chữ số (0–9) với 16 đặc trưng tọa độ `(x, y)` của 8 điểm dọc theo nét bút.

## 1. Cấu trúc thư mục

* `Result Folder` – Chứa toàn bộ file hình xuất ra kết quả từ thuật toán.
* `N01_pendigits.py` – Mã nguồn Python đầy đủ (Phần A: Thu thập & trực quan hóa; Phần B: Tiền xử lý, tương quan, phân lớp, gom cụm & ma trận nhầm lẫn).
* `Pendigits(demo 1).py` và `Pendigits(demo 2).py` – Phiên bản Prototype mà Trần Nghị đã làm trước khi hoàn chỉnh mã nguồn Python. 
* `N01_pendigits.ipynb` – File Jupyter Notebook được chuyển đổi từ `N01_pendigits.py`.
* `requirements.txt` – Danh sách các thư viện cần thiết.
* `Nhom10_baocao_PenDigits.pdf` – Báo cáo Word hoàn chỉnh (Phần A, B, C, D).

## 2. Hướng dẫn cài đặt và chạy (Linux Terminal)

```bash
# 1. Cài đặt thư viện
pip install -r requirements.txt

# 2. Chuyển file .py sang Jupyter Notebook (.ipynb)
jupytext --to notebook N01_pendigits.py

# 3. Chạy toàn bộ notebook và lưu kết quả + biểu đồ
jupyter nbconvert --to notebook --execute --inplace N01_pendigits.ipynb

# 4. Mở xem notebook
jupyter notebook N01_pendigits.ipynb
```
