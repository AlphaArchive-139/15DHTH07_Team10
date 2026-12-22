#!/usr/bin/env python3
"""
Bước 7 (a - d): Trực quan hóa 12 PC đầu + 9 ảnh tiêu biểu mỗi trục,
lập bảng chéo cụm × nhãn (phân tích cặp cloudy - foggy), chạy baseline
2 đặc trưng thủ công (độ sáng, độ bão hòa) và đối chứng phân lớp có giám sát.

Đặt tại: analysis/phan_tich.py
Chạy từ thư mục gốc dự án:
    python analysis/phan_tich.py
"""

import argparse
import csv
import gc
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, normalized_mutual_info_score

THU_MUC_GOC = Path(__file__).resolve().parents[1]
if str(THU_MUC_GOC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_GOC))

from data.tien_xu_ly import chuan_bi, tao_cac_lan_gap_stratified_kfold  # noqa: E402
from experiments.cau_hinh import (  # noqa: E402
    CHE_DO_TRUNG,
    C_LOGISTIC,
    KICH_THUOC_ANH,
    MAX_ITER_LLOYD,
    MAX_ITER_LOGISTIC,
    SEED_GOC,
    SO_ANH_TIEU_BIEU_MOI_PC,
    SO_CUM_CHINH,
    SO_FOLD_CV,
    SO_LAN_KHOI_TAO_KMEANS,
    SO_LAN_LAP_THI_NGHIEM,
    SO_PC_TRUC_QUAN,
    THU_MUC_HINH,
    THU_MUC_RESULTS,
    TOL_LLOYD,
)
from models.do_do import ari_tu_viet, bang_cheo_cum_nhan, silhouette_tu_viet  # noqa: E402
from models.giam_chieu import pca_gram  # noqa: E402
from models.kmeans import KMeansTuViet  # noqa: E402


# --------------------------------------------------------------------------- #
# Ý (a): Lưới 12 thành phần chính 64x64 và 9 ảnh tiêu biểu cho từng trục
# --------------------------------------------------------------------------- #
def _chuan_hoa_anh_pc(vec_pc: np.ndarray, size: int) -> np.ndarray:
    """Đưa véc-tơ thành phần chính (p,) về ảnh RGB (size, size, 3) trong [0, 1]."""
    img = vec_pc.reshape(size, size, 3).astype(np.float64)
    lo, hi = np.percentile(img, [1.0, 99.0])
    if hi - lo < 1e-12:
        lo, hi = float(img.min()), float(img.max())
    if hi - lo < 1e-12:
        return np.zeros((size, size, 3), dtype=np.float32)
    img_norm = np.clip((img - lo) / (hi - lo), 0.0, 1.0)
    return img_norm.astype(np.float32)


def ve_12_pc_va_anh_tieu_bieu(
    components: np.ndarray,
    var_ratio: np.ndarray,
    scores: np.ndarray,
    anh_goc: np.ndarray,
    y: np.ndarray,
    lop: list[str],
    size: int = KICH_THUOC_ANH,
    so_pc: int = SO_PC_TRUC_QUAN,
    so_anh_moi_pc: int = SO_ANH_TIEU_BIEU_MOI_PC,
    out_dir: Path = THU_MUC_HINH,
):
    """
    1. Lưu lưới 12 thành phần chính đầu dưới dạng ảnh 64x64.
    2. Lưu lưới 12 hàng × 9 ảnh có tọa độ dương lớn nhất trên từng trục PC.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    k_hien_thi = min(so_pc, components.shape[0])

    # Hình 1: Lưới 3x4 các thành phần chính dạng ảnh 64x64
    fig1, axes1 = plt.subplots(3, 4, figsize=(11.5, 8.6))
    for i, ax in enumerate(axes1.flat):
        if i >= k_hien_thi:
            ax.axis("off")
            continue
        ax.imshow(_chuan_hoa_anh_pc(components[i], size))
        ax.set_title(f"PC{i + 1} ({var_ratio[i] * 100:.2f}%)", fontsize=10, fontweight="bold")
        ax.axis("off")
    fig1.suptitle(
        "12 Thành phần chính đầu tiên dưới dạng ảnh 64×64 (chuẩn hóa hiển thị 1%–99%)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig1.tight_layout()
    p_pc = out_dir / "b7_12_thanh_phan_chinh.png"
    fig1.savefig(p_pc, dpi=300, bbox_inches="tight")
    plt.close(fig1)

    # Hình 2: Mỗi PC một hàng gồm ảnh PC bên trái + 9 ảnh thật có tọa độ lớn nhất bên phải
    so_cot = so_anh_moi_pc + 1
    fig2, axes2 = plt.subplots(k_hien_thi, so_cot, figsize=(1.55 * so_cot, 1.65 * k_hien_thi))
    if k_hien_thi == 1:
        axes2 = axes2[None, :]

    for i in range(k_hien_thi):
        ax_pc = axes2[i, 0]
        ax_pc.imshow(_chuan_hoa_anh_pc(components[i], size))
        ax_pc.set_title(f"PC{i + 1}\n({var_ratio[i] * 100:.1f}%)", fontsize=8.5, fontweight="bold")
        ax_pc.axis("off")

        top_idx = np.argsort(scores[:, i])[::-1][:so_anh_moi_pc]
        for j, idx_anh in enumerate(top_idx):
            ax = axes2[i, j + 1]
            ax.imshow(anh_goc[idx_anh])
            ax.set_title(f"{lop[y[idx_anh]]}\n({scores[idx_anh, i]:+.1f})", fontsize=7.5)
            ax.axis("off")

    fig2.suptitle(
        "9 ảnh thật có tọa độ lớn nhất trên từng trục trong 12 thành phần chính đầu",
        fontsize=12.5,
        fontweight="bold",
        y=1.002,
    )
    fig2.tight_layout()
    p_top = out_dir / "b7_9_anh_tieu_bieu_12_pc.png"
    fig2.savefig(p_top, dpi=250, bbox_inches="tight")
    plt.close(fig2)

    return p_pc, p_top


# --------------------------------------------------------------------------- #
# Ý (b): Bảng chéo cụm × nhãn & phân tích riêng cặp cloudy - foggy
# --------------------------------------------------------------------------- #
def doc_k_tot_nhat_tu_csv(csv_path: Path, mac_dinh: int = 10) -> int:
    """Đọc số chiều k có ari_mean cao nhất từ results/quet_k.csv (nếu file tồn tại)."""
    if not csv_path.exists():
        return mac_dinh
    best_k, best_ari = mac_dinh, -1.0
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            try:
                k_val = int(row["k"])
                ari_val = float(row["ari_mean"])
                if ari_val > best_ari:
                    best_ari = ari_val
                    best_k = k_val
            except (KeyError, ValueError, TypeError):
                continue
    return best_k


def phan_tich_bang_cheo(
    Z_pca: np.ndarray,
    y: np.ndarray,
    lop: list[str],
    anh_goc: np.ndarray,
    k_pca: int,
    out_csv: Path = THU_MUC_RESULTS / "bang_cheo_cum_nhan.csv",
    out_hinh: Path = THU_MUC_HINH / "b7_cum_tron_cloudy_foggy.png",
):
    """
    Chạy k-means (k=5 cụm) trên không gian PCA `k_pca` chiều, lập bảng chéo
    cụm × nhãn, phân tích cụm thuần / cụm trộn và kiểm tra riêng cặp cloudy - foggy.
    """
    Z_sub = Z_pca[:, :k_pca]
    km = KMeansTuViet(
        n_clusters=SO_CUM_CHINH,
        n_init=SO_LAN_KHOI_TAO_KMEANS,
        max_iter=MAX_ITER_LLOYD,
        tol=TOL_LLOYD,
        random_state=SEED_GOC,
    ).fit(Z_sub)
    cum = km.labels_

    ari_val = ari_tu_viet(cum, y)
    nmi_val = float(normalized_mutual_info_score(y, cum))
    sil_val = silhouette_tu_viet(Z_sub, cum)

    M, _, _ = bang_cheo_cum_nhan(cum, y)  # shape: (5, 5)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Cum"] + lop + ["Tong_cum", "Nhan_chiem_uu_the", "Do_thuan_pct"])
        for c_id in range(M.shape[0]):
            tong_c = int(M[c_id].sum())
            idx_max = int(np.argmax(M[c_id]))
            do_thuan = (M[c_id, idx_max] / tong_c * 100.0) if tong_c > 0 else 0.0
            writer.writerow(
                [f"Cụm {c_id}"] + [int(v) for v in M[c_id]] + [tong_c, lop[idx_max], f"{do_thuan:.1f}%"]
            )

    # Định dạng báo cáo chữ cho bảng chéo & cặp cloudy - foggy
    dong = [
        f"Không gian phân tích: PCA k = {k_pca} chiều | Số cụm k-means = {SO_CUM_CHINH}",
        f"ARI = {ari_val:.4f} | NMI = {nmi_val:.4f} | Silhouette = {sil_val:.4f}",
        "",
        "Bảng chéo Cụm × Nhãn thật:",
        f"{'Cụm':<8}" + "".join(f"{ten:>10}" for ten in lop) + f"{'Tổng':>9}  {'Nhãn chính (độ thuần)':<24}",
        "-" * 92,
    ]
    for c_id in range(M.shape[0]):
        tong_c = int(M[c_id].sum())
        idx_max = int(np.argmax(M[c_id]))
        do_thuan = (M[c_id, idx_max] / tong_c * 100.0) if tong_c > 0 else 0.0
        nhan_chinh = f"{lop[idx_max]} ({do_thuan:.1f}%)"
        dong.append(
            f"Cụm {c_id:<4}" + "".join(f"{int(v):>10}" for v in M[c_id]) + f"{tong_c:>9}  {nhan_chinh:<24}"
        )

    # Phân tích riêng cặp cloudy và foggy
    idx_cloudy = lop.index("cloudy")
    idx_foggy = lop.index("foggy")
    tong_cloudy = int(M[:, idx_cloudy].sum())
    tong_foggy = int(M[:, idx_foggy].sum())

    # Tìm cụm chứa nhiều (cloudy + foggy) nhất để trực quan hóa sự chồng lấn
    tong_cf_theo_cum = M[:, idx_cloudy] + M[:, idx_foggy]
    cum_tron_cf = int(np.argmax(tong_cf_theo_cum))

    dong.extend([
        "",
        "Phân tích riêng cặp 'cloudy' và 'foggy':",
        f"  - Phân bố 'cloudy' qua 5 cụm: {list(int(x) for x in M[:, idx_cloudy])} (tổng {tong_cloudy})",
        f"  - Phân bố 'foggy'  qua 5 cụm: {list(int(x) for x in M[:, idx_foggy])} (tổng {tong_foggy})",
        f"  - Cụm tập trung nhiều nhất cả hai lớp là Cụm {cum_tron_cf}: "
        f"gồm {int(M[cum_tron_cf, idx_cloudy])} ảnh 'cloudy' và {int(M[cum_tron_cf, idx_foggy])} ảnh 'foggy' "
        f"(chiếm {(tong_cf_theo_cum[cum_tron_cf] / max(int(M[cum_tron_cf].sum()), 1)) * 100:.1f}% quy mô cụm này).",
    ])

    # Vẽ lưới 10 ảnh mẫu trong cụm trộn (5 ảnh cloudy + 5 ảnh foggy)
    idx_c_in_cum = np.flatnonzero((cum == cum_tron_cf) & (y == idx_cloudy))[:5]
    idx_f_in_cum = np.flatnonzero((cum == cum_tron_cf) & (y == idx_foggy))[:5]
    if len(idx_c_in_cum) > 0 and len(idx_f_in_cum) > 0:
        out_hinh.parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(2, 5, figsize=(10.5, 4.5))
        for j in range(5):
            ax0 = axes[0, j]
            if j < len(idx_c_in_cum):
                ax0.imshow(anh_goc[idx_c_in_cum[j]])
                ax0.set_title(f"cloudy (Cụm {cum_tron_cf})", fontsize=8.5)
            ax0.axis("off")

            ax1 = axes[1, j]
            if j < len(idx_f_in_cum):
                ax1.imshow(anh_goc[idx_f_in_cum[j]])
                ax1.set_title(f"foggy (Cụm {cum_tron_cf})", fontsize=8.5)
            ax1.axis("off")

        fig.suptitle(
            f"Ảnh thực tế của 'cloudy' (hàng trên) và 'foggy' (hàng dưới) bị gom chung vào Cụm {cum_tron_cf}",
            fontsize=11,
            fontweight="bold",
        )
        fig.tight_layout()
        fig.savefig(out_hinh, dpi=250, bbox_inches="tight")
        plt.close(fig)

    return dong, out_csv, out_hinh


# --------------------------------------------------------------------------- #
# Ý (c): Baseline chỉ 2 đặc trưng thủ công (Độ sáng V & Độ bão hòa S)
# --------------------------------------------------------------------------- #
def trich_hai_dac_trung_thu_cong(anh_uint8: np.ndarray) -> np.ndarray:
    """
    Tính 2 đặc trưng toàn cục cho mỗi ảnh:
      1. Độ sáng trung bình V = mean(max(R, G, B)) trong [0, 1]
      2. Độ bão hòa trung bình S = mean((max - min) / max) trong [0, 1]
    """
    rgb = anh_uint8.astype(np.float64) / 255.0
    c_max = np.max(rgb, axis=-1)
    c_min = np.min(rgb, axis=-1)
    delta = c_max - c_min

    v_mean = np.mean(c_max, axis=(1, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        sat = np.where(c_max > 1e-8, delta / c_max, 0.0)
    s_mean = np.mean(sat, axis=(1, 2))
    return np.column_stack([v_mean, s_mean])


def chay_baseline_hai_dac_trung(anh_uint8: np.ndarray, y: np.ndarray):
    """Chạy k-means 10 lần trên 2 đặc trưng (độ sáng, độ bão hòa) đã chuẩn hóa z-score."""
    F2 = trich_hai_dac_trung_thu_cong(anh_uint8)
    mean = F2.mean(axis=0)
    std = F2.std(axis=0)
    std[std < 1e-8] = 1.0
    F2_norm = (F2 - mean) / std

    ari_list, nmi_list, sil_list = [], [], []
    for run in range(SO_LAN_LAP_THI_NGHIEM):
        km = KMeansTuViet(
            n_clusters=SO_CUM_CHINH,
            n_init=SO_LAN_KHOI_TAO_KMEANS,
            max_iter=MAX_ITER_LLOYD,
            tol=TOL_LLOYD,
            random_state=SEED_GOC + 700 + run,
        ).fit(F2_norm)
        ari_list.append(ari_tu_viet(km.labels_, y))
        nmi_list.append(float(normalized_mutual_info_score(y, km.labels_)))
        sil_list.append(silhouette_tu_viet(F2_norm, km.labels_))

    return {
        "ari_mean": float(np.mean(ari_list)),
        "ari_std": float(np.std(ari_list, ddof=1)),
        "nmi_mean": float(np.mean(nmi_list)),
        "nmi_std": float(np.std(nmi_list, ddof=1)),
        "sil_mean": float(np.mean(sil_list)),
        "sil_std": float(np.std(sil_list, ddof=1)),
    }


# --------------------------------------------------------------------------- #
# Ý (d): Đối chứng bộ phân lớp có giám sát (Stratified 5-Fold)
# --------------------------------------------------------------------------- #
def chay_phan_lop_co_giam_sat(X: np.ndarray, y: np.ndarray, k_pca: int):
    """
    Huấn luyện LogisticRegression theo giao thức Stratified 5-Fold không rò rỉ dữ liệu
    trên hai không gian: (1) PCA k_pca chiều và (2) toàn bộ 12.288 điểm ảnh.
    """
    folds = tao_cac_lan_gap_stratified_kfold(
        X, y, n_splits=SO_FOLD_CV, seed=SEED_GOC, chia_do_lech=False
    )

    acc_pca, f1_pca = [], []
    acc_raw, f1_raw = [], []

    for f in folds:
        X_tr, X_te = f["X_tr"], f["X_te"]
        y_tr, y_te = f["y_tr"], f["y_te"]

        # Nhánh 1: PCA khớp CHỈ trên X_tr rồi chiếu X_te
        pca_res = pca_gram(X_tr, n_components=k_pca)
        Z_tr = (np.asarray(X_tr, dtype=np.float64) - pca_res["mean_"]) @ pca_res["components_"].T
        Z_te = (np.asarray(X_te, dtype=np.float64) - pca_res["mean_"]) @ pca_res["components_"].T

        clf_pca = LogisticRegression(C=C_LOGISTIC, max_iter=MAX_ITER_LOGISTIC, random_state=SEED_GOC)
        clf_pca.fit(Z_tr, y_tr)
        pred_pca = clf_pca.predict(Z_te)
        acc_pca.append(float(accuracy_score(y_te, pred_pca)))
        f1_pca.append(float(f1_score(y_te, pred_pca, average="macro")))

        # Nhánh 2: Không gian gốc 12.288 chiều
        clf_raw = LogisticRegression(C=C_LOGISTIC, max_iter=MAX_ITER_LOGISTIC, random_state=SEED_GOC)
        clf_raw.fit(X_tr, y_tr)
        pred_raw = clf_raw.predict(X_te)
        acc_raw.append(float(accuracy_score(y_te, pred_raw)))
        f1_raw.append(float(f1_score(y_te, pred_raw, average="macro")))

    return {
        "pca_acc_mean": float(np.mean(acc_pca)),
        "pca_acc_std": float(np.std(acc_pca, ddof=1)),
        "pca_f1_mean": float(np.mean(f1_pca)),
        "pca_f1_std": float(np.std(f1_pca, ddof=1)),
        "raw_acc_mean": float(np.mean(acc_raw)),
        "raw_acc_std": float(np.std(acc_raw, ddof=1)),
        "raw_f1_mean": float(np.mean(f1_raw)),
        "raw_f1_std": float(np.std(f1_raw, ddof=1)),
    }


def main():
    ap = argparse.ArgumentParser(description="Bước 7: Phân tích trực quan, bảng chéo và đối chứng")
    ap.add_argument("--k-pca", type=int, default=None,
                    help="Số chiều PCA tối ưu (mặc định đọc tự động từ results/quet_k.csv)")
    args = ap.parse_args()

    dl = chuan_bi(kich_thuoc=KICH_THUOC_ANH, che_do_trung=CHE_DO_TRUNG)
    X, y, lop, anh_goc = dl["X"], dl["y"], dl["lop"], dl["anh"]

    k_pca = args.k_pca if args.k_pca is not None else doc_k_tot_nhat_tu_csv(THU_MUC_RESULTS / "quet_k.csv", mac_dinh=10)
    k_pca = max(2, min(k_pca, min(len(X) - 1, X.shape[1])))

    # Tính PCA qua thủ thuật ma trận Gram
    so_pc_can = max(SO_PC_TRUC_QUAN, k_pca)
    pca_res = pca_gram(X, n_components=so_pc_can)
    Z_pca = (np.asarray(X, dtype=np.float64) - pca_res["mean_"]) @ pca_res["components_"].T

    # (a) Lưới 12 PC và 9 ảnh tiêu biểu cho mỗi trục
    p_pc, p_top = ve_12_pc_va_anh_tieu_bieu(
        components=pca_res["components_"][:SO_PC_TRUC_QUAN],
        var_ratio=pca_res["explained_variance_ratio_"][:SO_PC_TRUC_QUAN],
        scores=Z_pca[:, :SO_PC_TRUC_QUAN],
        anh_goc=anh_goc,
        y=y,
        lop=lop,
    )
    del pca_res
    gc.collect()

    # (b) Bảng chéo cụm × nhãn & cặp cloudy - foggy
    dong_bc, p_csv_bc, p_hinh_cf = phan_tich_bang_cheo(Z_pca, y, lop, anh_goc, k_pca=k_pca)

    # (c) Baseline 2 đặc trưng thủ công (độ sáng, độ bão hòa)
    res_2dt = chay_baseline_hai_dac_trung(anh_goc, y)

    # (d) Phân lớp có giám sát Stratified 5-Fold
    res_sup = chay_phan_lop_co_giam_sat(X, y, k_pca=k_pca)

    bao_cao = [
        "=" * 84,
        "BÁO CÁO TỔNG HỢP BƯỚC 7 — PHÂN TÍCH CẤU TRÚC & TRẢ LỜI CÂU HỎI NGHIÊN CỨU",
        "=" * 84,
        "(a) TRỰC QUAN HÓA 12 THÀNH PHẦN CHÍNH ĐẦU & 9 ẢNH TIÊU BIỂU:",
        f"    - Lưới 12 PC (64x64)   : {p_pc}",
        f"    - Lưới 9 ảnh tiêu biểu : {p_top}",
        "",
        "(b) BẢNG CHÉO CỤM × NHÃN & PHÂN TÍCH CẶP CLOUDY - FOGGY:",
    ]
    bao_cao.extend("    " + line for line in dong_bc)
    bao_cao.extend([
        f"    - File CSV bảng chéo   : {p_csv_bc}",
        f"    - Hình minh họa trộn   : {p_hinh_cf}",
        "",
        "(c) BASELINE 2 ĐẶC TRƯNG THỦ CÔNG (ĐỘ SÁNG V & ĐỘ BÃO HÒA S TRUNG BÌNH):",
        f"    - ARI (10 lần chạy)    : {res_2dt['ari_mean']:.4f} ± {res_2dt['ari_std']:.4f}",
        f"    - NMI (10 lần chạy)    : {res_2dt['nmi_mean']:.4f} ± {res_2dt['nmi_std']:.4f}",
        f"    - Silhouette           : {res_2dt['sil_mean']:.4f} ± {res_2dt['sil_std']:.4f}",
        "",
        "(d) ĐỐI CHỨNG PHÂN LỚP CÓ GIÁM SÁT (LOGISTIC REGRESSION, STRATIFIED 5-FOLD):",
        f"    - Trên PCA (k={k_pca:<3})    : Accuracy = {res_sup['pca_acc_mean']:.4f} ± {res_sup['pca_acc_std']:.4f} | "
        f"Macro-F1 = {res_sup['pca_f1_mean']:.4f} ± {res_sup['pca_f1_std']:.4f}",
        f"    - Trên 12.288 pixel    : Accuracy = {res_sup['raw_acc_mean']:.4f} ± {res_sup['raw_acc_std']:.4f} | "
        f"Macro-F1 = {res_sup['raw_f1_mean']:.4f} ± {res_sup['raw_f1_std']:.4f}",
        "=" * 84,
    ])

    text_out = "\n".join(bao_cao)
    print(text_out)
    p_txt = THU_MUC_RESULTS / "bao_cao_buoc_7.txt"
    p_txt.write_text(text_out + "\n", encoding="utf-8")
    print(f"\nĐã lưu báo cáo Bước 7 vào: {p_txt}")


if __name__ == "__main__":
    main()
