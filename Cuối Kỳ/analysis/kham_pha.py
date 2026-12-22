#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import numpy as np

THU_MUC_GOC = Path(__file__).resolve().parents[1]
if str(THU_MUC_GOC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_GOC))

from analysis.ve_hinh import (  # noqa: E402
    cau_hinh_matplotlib,
    hinh_1_luoi_anh_mau,
    hinh_2_bieu_do_cot_lop,
    hinh_3_boxplot_do_sang,
    hinh_4_violin_do_bao_hoa,
    hinh_5_hexbin_kich_thuoc_goc,
    hinh_6_scatter_pca_2d,
)
from data.nap import nap_du_lieu  # noqa: E402
from data.tien_xu_ly import chuan_bi  # noqa: E402

THU_MUC_HINH = THU_MUC_GOC / "results" / "hinh"


def tinh_hsv_trung_binh(anh: np.ndarray):
    """Tính độ sáng trung bình (V) và độ bão hòa trung bình (S) trong [0, 1] cho từng ảnh."""
    anh_f = anh.astype(np.float32) / 255.0
    c_max = anh_f.max(axis=-1)
    c_min = anh_f.min(axis=-1)
    delta = c_max - c_min

    do_sang = c_max.mean(axis=(1, 2))
    do_bao_hoa = np.where(c_max > 1e-8, delta / (c_max + 1e-8), 0.0).mean(axis=(1, 2))
    return do_sang, do_bao_hoa


def pca_2d_numpy(X: np.ndarray):
    """Chiếu ma trận X (n, p) đã chuẩn hóa về 2 thành phần chính đầu tiên bằng Gram + eigh."""
    X_center = X - X.mean(axis=0, keepdims=True)
    G = (X_center @ X_center.T) / (len(X_center) - 1)
    eigvals, eigvecs = np.linalg.eigh(G)
    idx = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[idx], 0.0)
    eigvecs = eigvecs[:, idx]

    ti_le_phuong_sai = eigvals[:2] / eigvals.sum()
    Z_2d = eigvecs[:, :2] * np.sqrt(eigvals[:2] * (len(X_center) - 1))
    return Z_2d, ti_le_phuong_sai


def main():
    ap = argparse.ArgumentParser(description="B2: Khám phá và trực quan hóa dữ liệu (>= 6 biểu đồ khác loại)")
    ap.add_argument("--data", type=Path, default=None, help="Thư mục dữ liệu gốc (mặc định data/raw)")
    ap.add_argument("--size", type=int, default=64, help="Kích thước ảnh (mặc định 64)")
    ap.add_argument("--trung", choices=["giu", "bo_trung"], default="giu", help="Chế độ xử lý ảnh trùng")
    ap.add_argument("--so-mau", type=int, default=6, help="Số ảnh mẫu mỗi lớp trên lưới")
    ap.add_argument("--seed", type=int, default=42, help="Hạt giống ngẫu nhiên")
    ap.add_argument("--out", type=Path, default=THU_MUC_HINH, help="Thư mục lưu hình đầu ra")
    args = ap.parse_args()

    cau_hinh_matplotlib()
    args.out.mkdir(parents=True, exist_ok=True)

    raw = nap_du_lieu(thu_muc_raw=args.data, kich_thuoc=args.size)
    dl = chuan_bi(thu_muc_raw=args.data, kich_thuoc=args.size, che_do_trung=args.trung)

    X, y, lop, anh = dl["X"], dl["y"], dl["lop"], dl["anh"]
    do_sang, do_bao_hoa = tinh_hsv_trung_binh(anh)
    Z_2d, ti_le_ps = pca_2d_numpy(X)

    if args.trung == "giu":
        rong_goc, cao_goc = raw["rong_goc"], raw["cao_goc"]
    else:
        map_size = {dd: (w, h) for dd, w, h in zip(raw["duong_dan"], raw["rong_goc"], raw["cao_goc"])}
        rong_goc = np.array([map_size[dd][0] for dd in dl["duong_dan"]])
        cao_goc = np.array([map_size[dd][1] for dd in dl["duong_dan"]])

    nhan_xet = [
        hinh_1_luoi_anh_mau(anh, y, lop, args.so_mau, args.seed,
                            args.out / "01_luoi_anh_mau_5_lop.png"),
        hinh_2_bieu_do_cot_lop(y, lop,
                               args.out / "02_phan_bo_so_anh_moi_lop.png"),
        hinh_3_boxplot_do_sang(do_sang, y, lop,
                               args.out / "03_do_sang_trung_binh_boxplot.png"),
        hinh_4_violin_do_bao_hoa(do_bao_hoa, y, lop,
                                 args.out / "04_phan_bo_do_bao_hoa_violin.png"),
        hinh_5_hexbin_kich_thuoc_goc(rong_goc, cao_goc, args.size,
                                     args.out / "05_phan_bo_kich_thuoc_anh_goc.png"),
        hinh_6_scatter_pca_2d(Z_2d, ti_le_ps, y, lop,
                              args.out / "06_pca_2d_phan_tan.png"),
    ]

    tep_nx = args.out / "nhan_xet_b2.txt"
    tep_nx.write_text("\n\n".join(nhan_xet) + "\n", encoding="utf-8")

    print("=" * 70)
    print(f"ĐÃ XUẤT 6 BIỂU ĐỒ KHÁC LOẠI VÀO: {args.out}")
    print("=" * 70)
    for nx in nhan_xet:
        print("- " + nx)
    print(f"\nĐã lưu bản nháp nhận xét cho báo cáo tại: {tep_nx}")


if __name__ == "__main__":
    main()