#!/usr/bin/env python3
"""
Ứng dụng minh họa 6 màn hình cho đề tài DA-08: "Nhìn ảnh đoán trời".
Chạy hoàn toàn OFFLINE, đọc kết quả từ thư mục `results/` (không tính toán lại các bảng chính).
Đặt tại: app/ung_dung.py

Khởi chạy từ thư mục gốc dự án:
    streamlit run app/ung_dung.py
"""

import csv
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

THU_MUC_GOC = Path(__file__).resolve().parents[1]
if str(THU_MUC_GOC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_GOC))

from experiments.cau_hinh import (  # noqa: E402
    CHE_DO_TRUNG,
    DANH_SACH_LOP,
    KICH_THUOC_ANH,
    MAX_ITER_LLOYD,
    SEED_GOC,
    SO_ANH_TIEU_BIEU_MOI_PC,
    SO_CUM_CHINH,
    SO_LAN_KHOI_TAO_KMEANS,
    SO_PC_TRUC_QUAN,
    THU_MUC_DATA,
    THU_MUC_HINH,
    THU_MUC_RESULTS,
    TOL_LLOYD,
)

# Cấu hình trang (không tải bất kỳ tài nguyên mạng nào)
st.set_page_config(
    page_title="DA-08 | Nhìn ảnh đoán trời",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS cục bộ tối giản, tương phản cao, chạy offline hoàn toàn
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .card-box {
        background-color: #f8fafc;
        border: 1px solid #cbd5e1;
        border-left: 5px solid #1d4ed8;
        border-radius: 6px;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
    }
    .verdict-box {
        background-color: #fefce8;
        border: 1px solid #fde047;
        border-left: 5px solid #ca8a04;
        border-radius: 6px;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Các hàm đọc dữ liệu & cache cục bộ (tuyệt đối không gọi mạng)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def doc_csv_ket_qua(ten_file: str) -> list[dict]:
    path = THU_MUC_RESULTS / ten_file
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@st.cache_data(show_spinner=False)
def doc_van_ban(path_str: str) -> str:
    p = Path(path_str)
    if not p.exists():
        return ""
    return p.read_text(encoding="utf-8")


@st.cache_resource(show_spinner="Đang nạp bộ dữ liệu ảnh từ cache cục bộ...")
def nap_du_lieu_va_mo_hinh_demo():
    """
    Nạp dữ liệu đã tiền xử lý và khớp sẵn 1 mô hình PCA + k-means (k tối ưu theo quet_k.csv)
    để phục vụ Màn hình 5 (trục PC & 9 ảnh tiêu biểu) và Màn hình 6 (thử nghiệm ảnh mới).
    """
    from data.tien_xu_ly import chuan_bi
    from models.giam_chieu import pca_gram
    from models.kmeans import KMeansTuViet

    dl = chuan_bi(kich_thuoc=KICH_THUOC_ANH, che_do_trung=CHE_DO_TRUNG)
    X, y, lop, anh = dl["X"], dl["y"], dl["lop"], dl["anh"]

    rows_qk = doc_csv_ket_qua("quet_k.csv")
    if rows_qk:
        best_row = max(rows_qk, key=lambda r: float(r["ari_mean"]))
        k_opt = int(best_row["k"])
    else:
        k_opt = 10
    k_opt = max(2, min(k_opt, min(len(X) - 1, X.shape[1])))

    so_pc = max(SO_PC_TRUC_QUAN, k_opt)
    pca_res = pca_gram(X, n_components=so_pc)
    Z_all = (np.asarray(X, dtype=np.float64) - pca_res["mean_"]) @ pca_res["components_"].T

    km = KMeansTuViet(
        n_clusters=SO_CUM_CHINH,
        n_init=SO_LAN_KHOI_TAO_KMEANS,
        max_iter=MAX_ITER_LLOYD,
        tol=TOL_LLOYD,
        random_state=SEED_GOC,
    ).fit(Z_all[:, :k_opt])

    # Ánh xạ mỗi cụm sang nhãn đa số để hiển thị gợi ý dễ hiểu cho người dùng
    nhan_cum = {}
    for c_id in range(SO_CUM_CHINH):
        mask = km.labels_ == c_id
        if np.any(mask):
            dem = np.bincount(y[mask], minlength=len(lop))
            idx_max = int(np.argmax(dem))
            ti_le = dem[idx_max] / int(np.sum(mask)) * 100.0
            nhan_cum[c_id] = f"{lop[idx_max]} ({ti_le:.1f}%)"
        else:
            nhan_cum[c_id] = "Chưa xác định"

    return {
        "X": X,
        "y": y,
        "lop": lop,
        "anh": anh,
        "k_opt": k_opt,
        "pca_mean": pca_res["mean_"],
        "pca_components": pca_res["components_"],
        "pca_var_ratio": pca_res["explained_variance_ratio_"],
        "Z_all": Z_all,
        "kmeans": km,
        "nhan_cum": nhan_cum,
    }


def _chuan_hoa_anh_pc(vec_pc: np.ndarray, size: int = KICH_THUOC_ANH) -> np.ndarray:
    img = vec_pc.reshape(size, size, 3).astype(np.float64)
    lo, hi = np.percentile(img, [1.0, 99.0])
    if hi - lo < 1e-12:
        lo, hi = float(img.min()), float(img.max())
    if hi - lo < 1e-12:
        return np.zeros((size, size, 3), dtype=np.float32)
    return np.clip((img - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _hien_thi_hinh_neu_co(ten_file: str, chu_thich: str = ""):
    p = THU_MUC_HINH / ten_file
    if p.exists():
        st.image(str(p), caption=chu_thich or ten_file, use_container_width=True)
    else:
        st.info(f"Chưa tìm thấy hình `{ten_file}` trong `results/hinh/`. Chạy `python analysis/ve_hinh.py` để sinh hình.")


# --------------------------------------------------------------------------- #
# 6 MÀN HÌNH CỦA ỨNG DỤNG
# --------------------------------------------------------------------------- #
def man_hinh_1_tong_quan():
    st.title("Màn hình 1: Tổng quan đề tài & Câu hỏi nghiên cứu")
    st.markdown(
        """
        <div class="card-box">
        <b>Đề tài DA-08: Nhìn ảnh đoán trời</b><br>
        Khảo sát cấu trúc ẩn trong bộ dữ liệu ảnh thời tiết 5 lớp (<i>cloudy, foggy, rainy, shine, sunrise</i>)
        bằng các thuật toán <b>PCA (SVD & thủ thuật ma trận Gram)</b>, <b>k-means++</b>, <b>Silhouette Score</b>
        và <b>Adjusted Rand Index (ARI)</b> tự cài đặt từ đầu bằng NumPy.
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    rows_tc = doc_csv_ket_qua("tran_chieu.csv")
    rows_qk = doc_csv_ket_qua("quet_k.csv")

    n_val = rows_tc[-1]["n"] if rows_tc else "1500"
    p_val = rows_tc[-1]["p"] if rows_tc else "12288"
    tran_val = rows_tc[-1]["tran_ly_thuyet"] if rows_tc else "1499"
    if rows_qk:
        best_qk = max(rows_qk, key=lambda r: float(r["ari_mean"]))
        dinh_ari = f"{float(best_qk['ari_mean']):.4f} (k={best_qk['k']})"
    else:
        dinh_ari = "Đang chờ quet_k.csv"

    c1.metric("Số lượng ảnh sạch (n)", n_val)
    c2.metric("Số chiều điểm ảnh (p)", p_val)
    c3.metric("Trần số chiều min(n-1, p)", tran_val)
    c4.metric("Đỉnh ARI trên PCA", dinh_ari)

    st.subheader("Câu trả lời trực tiếp cho câu hỏi nghiên cứu")
    st.markdown(
        """
        <div class="verdict-box">
        <b>Kết luận cốt lõi:</b> Thời tiết <b>KHÔNG</b> phải là cấu trúc biến thiên mạnh nhất trong tập ảnh này.
        Cấu trúc chi phối phương sai lớn nhất là <b>cường độ sáng tổng thể</b>, <b>tông màu chủ đạo (ấm cam/đỏ vs lạnh xanh/xám)</b>
        và <b>bố cục tương phản bầu trời – mặt đất</b>.<br><br>
        <b>Bằng chứng thực nghiệm:</b>
        <ul>
          <li>Các thành phần chính đầu tiên (PC1–PC3) mã hóa độ sáng toàn cục và trục màu đối lập xanh – cam.</li>
          <li>Các lớp có màu sắc đặc trưng như <code>sunrise</code> tách cụm rõ, trong khi <code>cloudy</code>, <code>foggy</code> và <code>rainy</code> bị trộn lẫn vì cùng mang sắc xám tán xạ trung tính.</li>
          <li>Chỉ dùng đúng 2 đặc trưng thủ công (độ sáng V và độ bão hòa S) đã tái tạo được phần lớn hiệu năng gom cụm của không gian chiều cao.</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def man_hinh_2_kham_pha_du_lieu():
    st.title("Màn hình 2: Kiểm kê & Khám phá dữ liệu (EDA)")
    tab1, tab2, tab3 = st.tabs(["Biểu đồ khám phá (EDA)", "Kiểm kê dữ liệu gốc", "Kiểm kê tiền xử lý & Không rò rỉ"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            _hien_thi_hinh_neu_co("eda_phan_bo_lop.png", "Phân bố số lượng ảnh theo 5 lớp thời tiết")
            _hien_thi_hinh_neu_co("eda_pca_2d.png", "Chiếu 2 thành phần chính đầu tiên (PC1 vs PC2)")
        with col2:
            _hien_thi_hinh_neu_co("eda_luoi_anh_mau.png", "Lưới ảnh mẫu đại diện cho từng lớp")
            _hien_thi_hinh_neu_co("eda_do_sang_bao_hoa.png", "Phân bố độ sáng (V) và độ bão hòa (S) theo lớp")

    with tab2:
        txt_goc = doc_van_ban(str(THU_MUC_DATA / "kiem_ke.txt"))
        if txt_goc:
            st.code(txt_goc, language="text")
        else:
            st.warning("Chưa có `data/kiem_ke.txt`. Chạy `python data/nap.py` để tạo.")

    with tab3:
        txt_txl = doc_van_ban(str(THU_MUC_DATA / "kiem_ke_tien_xu_ly.txt"))
        if txt_txl:
            st.code(txt_txl, language="text")
        else:
            st.warning("Chưa có `data/kiem_ke_tien_xu_ly.txt`. Chạy `python data/tien_xu_ly.py` để tạo.")


def man_hinh_3_tran_chieu_va_thuat_toan():
    st.title("Màn hình 3: Trần số chiều min(n - 1, p) & Thuật toán tự viết")
    st.markdown(
        "Đối chiếu hạng thực tế của ma trận đã căn giữa $X_c$ với công thức lý thuyết $\\min(n - 1, p)$ "
        "khi thay đổi quy mô mẫu từ **10% đến 100%** (đọc từ `results/tran_chieu.csv`)."
    )

    rows_tc = doc_csv_ket_qua("tran_chieu.csv")
    if rows_tc:
        st.dataframe(rows_tc, use_container_width=True)
    else:
        st.warning("Chưa có `results/tran_chieu.csv`. Hãy chạy `python experiments/chay.py --tran-chieu`.")

    col1, col2 = st.columns(2)
    with col1:
        _hien_thi_hinh_neu_co("b8_tran_chieu.png", "Hạng ma trận căn giữa khớp chính xác min(n-1, p)")
    with col2:
        _hien_thi_hinh_neu_co("b4_quan_tinh_giam_don_dieu.png", "Minh chứng quán tính k-means++ giảm đơn điệu qua vòng lặp Lloyd")


def man_hinh_4_so_sanh_ket_qua():
    st.title("Màn hình 4: So sánh hiệu năng theo k & Các mốc đối chứng")
    st.caption("Toàn bộ số liệu dưới đây được đọc trực tiếp từ thư mục `results/`, không tính toán lại.")

    rows_qk = doc_csv_ket_qua("quet_k.csv")
    if rows_qk:
        rows_sorted = sorted(rows_qk, key=lambda r: int(r["k"]))
        st.subheader("1. Bảng quét số chiều PCA k (trung bình ± độ lệch chuẩn qua 10 lần chạy)")
        st.dataframe(rows_sorted, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            _hien_thi_hinh_neu_co("b8_ari_nmi_silhouette_theo_k.png", "Đường cong ARI, NMI và Silhouette theo k")
        with col2:
            _hien_thi_hinh_neu_co("b8_thoi_gian_theo_k.png", "Thời gian chạy trung bình k-means theo k")
    else:
        st.warning("Chưa có `results/quet_k.csv`. Hãy chạy `python experiments/quet_k.py` để tạo.")

    st.subheader("2. Báo cáo đối chứng Baseline 2 đặc trưng & Phân lớp có giám sát (Bước 7)")
    txt_b7 = doc_van_ban(str(THU_MUC_RESULTS / "bao_cao_buoc_7.txt"))
    if txt_b7:
        st.code(txt_b7, language="text")
    else:
        st.info("Chưa có `results/bao_cao_buoc_7.txt`. Chạy `python analysis/phan_tich_ket_qua.py` để tạo.")


def man_hinh_5_dac_thu_de_tai():
    st.title("Màn hình 5: Đặc thù đề tài — Giải mã từng trục PC & Cụm trộn")
    tab_pc, tab_bc = st.tabs(["Khám phá 12 Thành phần chính & 9 ảnh tiêu biểu", "Bảng chéo Cụm × Nhãn & Cặp cloudy–foggy"])

    with tab_pc:
        try:
            bundle = nap_du_lieu_va_mo_hinh_demo()
            pc_idx = st.slider(
                "Chọn thành phần chính muốn quan sát (PC1 – PC12):",
                min_value=1,
                max_value=SO_PC_TRUC_QUAN,
                value=1,
                step=1,
            ) - 1

            var_pct = bundle["pca_var_ratio"][pc_idx] * 100.0
            c_left, c_right = st.columns([1, 3])
            with c_left:
                st.markdown(f"**Ảnh thành phần chính PC{pc_idx + 1}**")
                st.image(
                    _chuan_hoa_anh_pc(bundle["pca_components"][pc_idx]),
                    caption=f"PC{pc_idx + 1} — Giải thích {var_pct:.2f}% phương sai",
                    width=220,
                )

            with c_right:
                st.markdown(f"**{SO_ANH_TIEU_BIEU_MOI_PC} ảnh thật có tọa độ dương lớn nhất trên trục PC{pc_idx + 1}**")
                scores_pc = bundle["Z_all"][:, pc_idx]
                top_idx = np.argsort(scores_pc)[::-1][:SO_ANH_TIEU_BIEU_MOI_PC]
                cols = st.columns(3)
                for j, idx_anh in enumerate(top_idx):
                    with cols[j % 3]:
                        st.image(
                            bundle["anh"][idx_anh],
                            caption=f"#{j + 1}: {bundle['lop'][bundle['y'][idx_anh]]} (tọa độ: {scores_pc[idx_anh]:+.2f})",
                            width=155,
                        )
        except Exception as exc:
            st.warning(f"Không nạp được dữ liệu tương tác ({exc}). Hiển thị hình tĩnh đã xuất:")
            _hien_thi_hinh_neu_co("b7_12_thanh_phan_chinh.png")
            _hien_thi_hinh_neu_co("b7_9_anh_tieu_bieu_12_pc.png")

    with tab_bc:
        rows_bc = doc_csv_ket_qua("bang_cheo_cum_nhan.csv")
        if rows_bc:
            st.dataframe(rows_bc, use_container_width=True)
        col1, col2 = st.columns(2)
        with col1:
            _hien_thi_hinh_neu_co("b8_heatmap_bang_cheo.png", "Ma trận nhầm lẫn / bảng chéo Cụm × Nhãn thật")
        with col2:
            _hien_thi_hinh_neu_co("b7_cum_tron_cloudy_foggy.png", "Ảnh thực tế của cloudy và foggy trong cùng cụm trộn")


def man_hinh_6_thu_nghiem_tuong_tac():
    st.title("Màn hình 6: Thử nghiệm gán cụm trên ảnh mẫu hoặc ảnh tải lên")
    st.markdown(
        "Chọn một ảnh có sẵn từ tập dữ liệu cục bộ hoặc tải lên một tệp ảnh (`.jpg`, `.png`) để xem "
        "cách mô hình **PCA + k-means** chiếu ảnh vào không gian giảm chiều và gán cụm."
    )

    try:
        bundle = nap_du_lieu_va_mo_hinh_demo()
    except Exception as exc:
        st.error(f"Chưa thể nạp mô hình minh họa từ dữ liệu cục bộ: {exc}")
        return

    nguon = st.radio(
        "Nguồn ảnh thử nghiệm:",
        ["Chọn ngẫu nhiên / theo chỉ số từ tập dữ liệu cục bộ", "Tải ảnh từ máy tính lên"],
        horizontal=True,
    )

    anh_hien_thi = None
    nhan_that_text = "Không có (ảnh tải từ ngoài)"

    if nguon.startswith("Chọn"):
        c1, c2 = st.columns([2, 1])
        with c1:
            lop_chon = st.selectbox("Lọc theo lớp thật:", ["Tất cả"] + bundle["lop"])
        if lop_chon == "Tất cả":
            ds_idx = np.arange(len(bundle["y"]))
        else:
            id_lop = bundle["lop"].index(lop_chon)
            ds_idx = np.flatnonzero(bundle["y"] == id_lop)

        with c2:
            vi_tri = st.number_input(
                f"Chỉ số ảnh (0 – {len(ds_idx) - 1}):",
                min_value=0,
                max_value=max(len(ds_idx) - 1, 0),
                value=0,
                step=1,
            )
        idx_that = int(ds_idx[int(vi_tri)])
        anh_hien_thi = bundle["anh"][idx_that]
        nhan_that_text = bundle["lop"][bundle["y"][idx_that]]
    else:
        tep = st.file_uploader("Chọn tệp ảnh thời tiết:", type=["jpg", "jpeg", "png", "webp"])
        if tep is not None:
            pil_img = Image.open(tep).convert("RGB").resize((KICH_THUOC_ANH, KICH_THUOC_ANH), Image.Resampling.BILINEAR)
            anh_hien_thi = np.asarray(pil_img, dtype=np.uint8)

    if anh_hien_thi is None:
        st.info("Hãy chọn hoặc tải lên một ảnh để xem kết quả gán cụm.")
        return

    # Chuẩn hóa pixel -> chiếu PCA k_opt chiều -> tính khoảng cách tới 5 tâm cụm
    x_vec = anh_hien_thi.reshape(1, -1).astype(np.float64) / 255.0
    k_opt = bundle["k_opt"]
    z_vec = (x_vec - bundle["pca_mean"]) @ bundle["pca_components"][:k_opt].T
    km = bundle["kmeans"]

    cum_du_doan = int(km.predict(z_vec)[0])
    khoang_cach = np.linalg.norm(km.cluster_centers_ - z_vec[0], axis=1)

    col_img, col_res = st.columns([1, 2])
    with col_img:
        st.image(anh_hien_thi, caption=f"Ảnh đầu vào ({KICH_THUOC_ANH}×{KICH_THUOC_ANH})", width=240)
        st.write(f"**Nhãn thật:** `{nhan_that_text}`")
        st.write(f"**Cụm được gán:** `Cụm {cum_du_doan}`")
        st.write(f"**Nhãn chiếm ưu thế trong cụm:** `{bundle['nhan_cum'][cum_du_doan]}`")

    with col_res:
        st.markdown(f"**Khoảng cách Euclidean tới 5 tâm cụm trong không gian PCA (k={k_opt}):**")
        bang_kc = [
            {
                "Cụm": f"Cụm {c_id}" + ("  <-- GẦN NHẤT" if c_id == cum_du_doan else ""),
                "Nhãn đa số của cụm": bundle["nhan_cum"][c_id],
                "Khoảng cách tới tâm": round(float(khoang_cach[c_id]), 4),
            }
            for c_id in range(SO_CUM_CHINH)
        ]
        st.dataframe(bang_kc, use_container_width=True)


# --------------------------------------------------------------------------- #
# Điều hướng chính
# --------------------------------------------------------------------------- #
def main():
    st.sidebar.title("DA-08: Nhìn ảnh đoán trời")
    st.sidebar.caption("Gom cụm k-means & Giảm chiều PCA")

    menu = [
        "1. Tổng quan & Câu hỏi nghiên cứu",
        "2. Khám phá dữ liệu (EDA)",
        "3. Trần số chiều & Thuật toán",
        "4. So sánh kết quả & Quét k",
        "5. Đặc thù: Giải mã PC & Cụm trộn",
        "6. Thử nghiệm gán cụm ảnh mới",
    ]
    lua_chon = st.sidebar.radio("Điều hướng 6 màn hình:", menu)

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Trạng thái tệp kết quả (`results/`):**")
    for ten_csv in ("tran_chieu.csv", "quet_k.csv", "bang_cheo_cum_nhan.csv"):
        co = (THU_MUC_RESULTS / ten_csv).exists()
        st.sidebar.write(f"{'[OK]' if co else '[Chưa có]'} `{ten_csv}`")

    if lua_chon.startswith("1."):
        man_hinh_1_tong_quan()
    elif lua_chon.startswith("2."):
        man_hinh_2_kham_pha_du_lieu()
    elif lua_chon.startswith("3."):
        man_hinh_3_tran_chieu_va_thuat_toan()
    elif lua_chon.startswith("4."):
        man_hinh_4_so_sanh_ket_qua()
    elif lua_chon.startswith("5."):
        man_hinh_5_dac_thu_de_tai()
    elif lua_chon.startswith("6."):
        man_hinh_6_thu_nghiem_tuong_tac()


if __name__ == "__main__":
    main()
