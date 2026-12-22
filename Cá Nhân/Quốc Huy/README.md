# Bài tập cá nhân Học máy – NASA MDP PC1

**Sinh viên** Hà Quốc Huy · **MSSV** 2001240169 · **Mã đề** D20

Bài tập sử dụng bộ dữ liệu PC1 của NASA Metrics Data Program (MDP) để khám phá dữ liệu, dự đoán chỉ số `iv(G)` và phân loại theo cột `nhan`.

## Nội dung

1. **Khám phá và tiền xử lý.** Kiểm tra kiểu dữ liệu, bản ghi trùng lặp và ngoại lai, rồi trực quan hóa phân phối và tương quan giữa các biến.
2. **Hồi quy.** Dự đoán `iv(G)` bằng Linear Regression (OLS), Ridge và Lasso. Đánh giá bằng MSE, RMSE, MAE và R².
3. **Phân loại.** So sánh Logistic Regression và Random Forest bằng F1 trên tập kiểm tra và qua kiểm định chéo. Xem thêm ma trận nhầm lẫn và đường cong kiểm định.

## Cách chạy

[Tải gói bài nộp từ lịch sử GitHub](https://github.com/AlphaArchive-139/15DHTH07_Team10/blob/13855d0/C%C3%A1%20Nh%C3%A2n/Qu%E1%BB%91c%20Huy/HocMay-BTCN-2001240169.rar), giải nén và mở terminal tại thư mục chứa `nasa-mdp.py` và `BTCN_2001240169.csv`.

```bash
python -m pip install pandas numpy scipy matplotlib scikit-learn
python nasa-mdp.py
```

Báo cáo Word nằm trong tệp `HocMay_D20_PC1_2001240169.docx`. Script ghi dữ liệu đã làm sạch và các bảng kết quả vào `outputs/`, còn biểu đồ được lưu trong `outputs/imgs/`.

## Kết quả lưu trong bài nộp

| Bài toán | Mô hình | Kết quả |
| --- | --- | --- |
| Hồi quy | Lasso (`alpha=1.0`) | R² trên tập kiểm tra 0,6012 và RMSE 4,4801. |
| Phân loại | Logistic Regression | F1 trung bình qua kiểm định chéo 0,3094 và F1 trên tập kiểm tra 0,3137. |
| Phân loại | Random Forest | F1 trung bình qua kiểm định chéo 0,1173 và F1 trên tập kiểm tra 0,3636. |