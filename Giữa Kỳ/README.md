# Bài giữa kỳ Nhóm 10 – HR11 ToddlerBot

Bài giữa kỳ khảo sát khả năng đi bộ của robot hình người ToddlerBot trong mô phỏng MuJoCo. Nhóm so sánh lần chạy cơ sở với các lần chạy thay đổi khối lượng hoặc ma sát trượt, rồi đo sai số giữa chuyển động quan sát được và lệnh điều khiển.

- [Báo cáo giai đoạn 1 (PDF)](BaoCao_GiaiDoan1_HR11_ToddlerBot.pdf)
- [Video đánh giá giữa kỳ](../Video%20Assesment/Gi%E1%BB%AFa%20K%E1%BB%B3/README.md)

## Mã nguồn và minh chứng

| Đường dẫn | Nội dung |
| --- | --- |
| [`locomotion/`](locomotion/) | Môi trường mô phỏng và cấu hình huấn luyện. |
| [`policies/`](policies/) | Chính sách điều khiển và mã chạy mô phỏng. |
| [`algorithms/`](algorithms/) | Lập kế hoạch và điều khiển bước đi dùng ZMP. |
| [`actuation/`](actuation/) | Mã giao tiếp với động cơ Dynamixel. |
| [`run_policy_perturbed.py`](run_policy_perturbed.py) | Chạy chính sách với hệ số khối lượng và ma sát trượt tùy chỉnh. |
| [`compute_table2_metrics.py`](compute_table2_metrics.py) | Tính RMSE vị trí, vận tốc tuyến tính và vận tốc góc từ nhật ký mô phỏng cho Bảng 2. |
| [`evidence_V2.txt`](evidence_V2.txt) và [`evidence_V3.txt`](evidence_V3.txt) | Nhật ký thiết lập, kiểm thử và truy cập checkpoint đã huấn luyện. |

## Tái hiện thí nghiệm

1. Chuẩn bị môi trường ToddlerBot và các thư viện trong [`requirements.txt`](requirements.txt). Nhật ký V2 ghi nhận Python 3.10.11 và ToddlerBot 0.2.0 được cài ở chế độ editable.
2. Chuẩn bị checkpoint phù hợp với chính sách đi bộ. Nhật ký V3 ghi nhận lần lấy checkpoint qua W&B ở chế độ offline và lần truy cập bằng API chỉ đọc đều thất bại.
3. Chạy mô phỏng cơ sở với `MASS_SCALE=1.0` và `FRICTION_SCALE=1.0`. Với mỗi lần chạy sim2sim, đổi một hệ số thành `0.8` hoặc `1.2` và giữ hệ số còn lại ở `1.0`. Script áp dụng các hệ số ở bước mô phỏng đầu tiên.
4. Đặt `RESULT_DIR` trong `compute_table2_metrics.py` thành thư mục chứa `log_data.lz4` của lần chạy cần đánh giá. Từ thư mục giữa kỳ, chạy `python compute_table2_metrics.py`. Script dùng tối đa 2.100 bước đầu để tính RMSE.