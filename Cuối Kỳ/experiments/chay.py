#!/usr/bin/env python3
"""
Bước 6: Thí nghiệm chính — Trần số chiều và quét k cho k-means trên không gian PCA.
Đặt tại: experiments/chay.py

Chạy từ thư mục gốc dự án:
    python experiments/chay.py --tran-chieu
"""

import argparse
import csv
import gc
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

THU_MUC_GOC = Path(__file__).resolve().parents[1]
if str(THU_MUC_GOC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_GOC))

from data.tien_xu_ly import chuan_bi, chia_stratified_kfold_indices  # noqa: E402
from models.do_do import ari_tu_viet, silhouette_tu_viet  # noqa: E402
from models.giam_chieu import pca_gram, pca_svd  # noqa: E402
from models.kmeans import KMeansTuViet  # noqa: E402

THU_MUC_RESULTS = THU_MUC_GOC / "results"
TY_LE_MAU = [0.10, 0.25, 0.50, 1.00]
DANH_SACH_K_CO_DINH = [2, 5, 10, 20, 50, 100, 200]


def lay_tap_con_phan_tang(X: np.ndarray, y: np.ndarray, ty_le: float, seed: int):
    """Lấy tập con kích thước `ty_le` theo đúng phân bố lớp (stratified subsampling)."""
    if ty_le >= 1.0:
        idx_all = np.arange(len(y), dtype=np.int64)
        return X, y, idx_all

    rng = np.random.default_rng(seed)
    chon_idx = []
    for cls in np.unique(y):
        idx_cls = np.flatnonzero(y == cls)
        so_lay = max(1, int(round(len(idx_cls) * ty_le)))
        so_lay = min(so_lay, len(idx_cls))
        perm = idx_cls[rng.permutation(len(idx_cls))]
        chon_idx.append(perm[:so_lay])

    idx_gop = np.sort(np.concatenate(chon_idx).astype(np.int64))
    return X[idx_gop], y[idx_gop], idx_gop


def dem_so_pc_phuong_sai_khac_khong(X: np.ndarray, dung_gram: bool = True):
    """
    Tính hạng ma trận đã căn giữa, số thành phần chính có phương sai > 0,
    và đối chiếu với trần lý thuyết min(n - 1, p).
    """
    n, p = X.shape
    tran_ly_thuyet = min(n - 1, p)
    if tran_ly_thuyet <= 0:
        return {
            "n": n,
            "p": p,
            "tran_ly_thuyet": tran_ly_thuyet,
            "hang_thuc_te": 0,
            "so_pc_var_duong": 0,
            "khop_tran": False,
        }

    res = pca_gram(X, n_components=tran_ly_thuyet) if dung_gram else pca_svd(X, n_components=tran_ly_thuyet)
    var = res["explained_variance_"]
    # Ngưỡng phương sai khác không thực tế tránh nhiễu số học ~ 1e-16
    eps_var = max(1e-12, float(np.max(var)) * 1e-11) if len(var) > 0 else 1e-12
    so_pc_duong = int(np.sum(var > eps_var))
    hang_thuc_te = int(res["rank_"])
    del res
    gc.collect()

    return {
        "n": n,
        "p": p,
        "tran_ly_thuyet": tran_ly_thuyet,
        "hang_thuc_te": hang_thuc_te,
        "so_pc_var_duong": so_pc_duong,
        "khop_tran": (hang_thuc_te == tran_ly_thuyet) and (so_pc_duong == tran_ly_thuyet),
    }


def thi_nghiem_tran_chieu(X: np.ndarray, y: np.ndarray, seed: int = 42, out_csv: Path = THU_MUC_RESULTS / "tran_chieu.csv"):
    """(a) & (b): Kiểm tra trần số chiều trên 10%, 25%, 50%, 100% dữ liệu và lưu CSV."""
    print("=" * 78)
    print(f"THÍ NGHIỆM TRẦN SỐ CHIỀU PCA (seed={seed}, p={X.shape[1]})")
    print("=" * 78)
    print(f"{'Tỉ lệ':>8} {'n':>6} {'p':>7} {'min(n-1,p)':>12} {'Hạng thực':>11} {'PC var>0':>10} {'Khớp trần':>11}")
    print("-" * 78)

    rows = []
    for ty_le in TY_LE_MAU:
        X_sub, y_sub, _ = lay_tap_con_phan_tang(X, y, ty_le=ty_le, seed=seed)
        info = dem_so_pc_phuong_sai_khac_khong(X_sub, dung_gram=True)
        row = {
            "ty_le": ty_le,
            "ty_le_pct": f"{ty_le * 100:.0f}%",
            "seed": seed,
            "n": info["n"],
            "p": info["p"],
            "tran_ly_thuyet": info["tran_ly_thuyet"],
            "hang_thuc_te": info["hang_thuc_te"],
            "so_pc_var_duong": info["so_pc_var_duong"],
            "khop_tran": int(info["khop_tran"]),
        }
        rows.append(row)
        print(
            f"{row['ty_le_pct']:>8} {row['n']:>6} {row['p']:>7} "
            f"{row['tran_ly_thuyet']:>12} {row['hang_thuc_te']:>11} "
            f"{row['so_pc_var_duong']:>10} {('CÓ' if info['khop_tran'] else 'KHÔNG'):>11}"
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    tat_ca_khop = all(bool(r["khop_tran"]) for r in rows)
    print("-" * 78)
    print(
        "Kết luận trần số chiều: Hạng ma trận đã căn giữa và số thành phần chính có phương sai "
        f"khác không {'LUÔN KHỚP' if tat_ca_khop else 'CÓ CHÊNH LỆCH VỚI'} công thức min(n - 1, p) "
        "khi quy mô mẫu n thay đổi."
    )
    print(f"Đã lưu: {out_csv}\n")
    return rows


def thi_nghiem_quet_k(
    X: np.ndarray,
    y: np.ndarray,
    seed_goc: int = 42,
    n_runs: int = 10,
    n_init: int = 10,
    out_csv: Path = THU_MUC_RESULTS / "quet_k.csv",
):
    """
    (c): Với k in {2, 5, 10, 20, 50, 100, 200, n-1}, đo ARI, NMI, hệ số bóng
    và thời gian chạy k-means; mỗi cấu hình chạy `n_runs` lần với hạt giống khác nhau.
    """
    n, p = X.shape
    tran_k = min(n - 1, p)
    ds_k = [k for k in DANH_SACH_K_CO_DINH if 1 <= k < tran_k] + [tran_k]
    ds_k = sorted(set(ds_k))

    # Tính trước toàn bộ không gian PCA tối đa (tran_k chiều) một lần để cắt nhanh k chiều
    pca_full = pca_gram(X, n_components=tran_k)
    Xc_full = (np.asarray(X, dtype=np.float64) - pca_full["mean_"]) @ pca_full["components_"].T

    del pca_full
    gc.collect()

    print("=" * 96)
    print(f"THÍ NGHIỆM QUÉT k (n={n}, p={p}, trần n-1={tran_k}, số lần chạy/k={n_runs}, n_init={n_init})")
    print("=" * 96)
    print(
        f"{'k':>6} {'ARI (mean±std)':>18} {'NMI (mean±std)':>18} "
        f"{'Silhouette (mean±std)':>22} {'Thời gian (s)':>15}"
    )
    print("-" * 96)

    tong_hop_rows = []
    for k in ds_k:
        Z_k = Xc_full[:, :k]
        ari_list, nmi_list, sil_list, time_list = [], [], [], []

        for run_idx in range(n_runs):
            seed_run = seed_goc + k * 100 + run_idx
            t0 = time.perf_counter()
            km = KMeansTuViet(n_clusters=k, n_init=n_init, max_iter=300, tol=1e-6, random_state=seed_run)
            labels = km.fit_predict(Z_k)
            dt = time.perf_counter() - t0

            ari_val = ari_tu_viet(labels, y)
            nmi_val = float(normalized_mutual_info_score(y, labels))
            sil_val = silhouette_tu_viet(Z_k, labels, metric="euclidean")

            ari_list.append(ari_val)
            nmi_list.append(nmi_val)
            sil_list.append(sil_val)
            time_list.append(dt)

        row = {
            "k": k,
            "n_runs": n_runs,
            "n_init": n_init,
            "ari_mean": float(np.mean(ari_list)),
            "ari_std": float(np.std(ari_list, ddof=1)) if n_runs > 1 else 0.0,
            "nmi_mean": float(np.mean(nmi_list)),
            "nmi_std": float(np.std(nmi_list, ddof=1)) if n_runs > 1 else 0.0,
            "silhouette_mean": float(np.mean(sil_list)),
            "silhouette_std": float(np.std(sil_list, ddof=1)) if n_runs > 1 else 0.0,
            "time_mean_s": float(np.mean(time_list)),
            "time_std_s": float(np.std(time_list, ddof=1)) if n_runs > 1 else 0.0,
        }
        tong_hop_rows.append(row)
        print(
            f"{k:>6} "
            f"{row['ari_mean']:>8.4f}±{row['ari_std']:<8.4f} "
            f"{row['nmi_mean']:>8.4f}±{row['nmi_std']:<8.4f} "
            f"{row['silhouette_mean']:>10.4f}±{row['silhouette_std']:<10.4f} "
            f"{row['time_mean_s']:>7.3f}±{row['time_std_s']:<6.3f}"
        )
        gc.collect()

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(tong_hop_rows[0].keys()))
        writer.writeheader()
        writer.writerows(tong_hop_rows)

    best_row = max(tong_hop_rows, key=lambda r: r["ari_mean"])
    last_row = tong_hop_rows[-1]
    print("-" * 96)
    print(
        f"Đỉnh ARI trung bình nằm ở k = {best_row['k']} (ARI = {best_row['ari_mean']:.4f}), "
        f"trong khi ở k lớn nhất (k = {last_row['k']}) ARI = {last_row['ari_mean']:.4f}."
    )
    print(f"Đã lưu: {out_csv}\n")
    return tong_hop_rows


def main():
    ap = argparse.ArgumentParser(description="Bước 6: Thí nghiệm trần số chiều và quét k")
    ap.add_argument("--tran-chieu", action="store_true",
                    help="Chạy thí nghiệm trần số chiều (10%, 25%, 50%, 100%) và quét k")
    ap.add_argument("--chi-quet-k", action="store_true",
                    help="Chỉ chạy thí nghiệm quét k (bỏ qua tran_chieu.csv nếu đã có)")
    ap.add_argument("--data", type=Path, default=None, help="Thư mục dataset (mặc định data/raw)")
    ap.add_argument("--size", type=int, default=64, help="Kích thước ảnh (mặc định 64)")
    ap.add_argument("--trung", choices=["giu", "bo_trung"], default="giu", help="Chế độ xử lý ảnh trùng")
    ap.add_argument("--seed", type=int, default=42, help="Hạt giống gốc (mặc định 42)")
    ap.add_argument("--runs", type=int, default=10, help="Số lần lặp mỗi mức k với hạt giống khác nhau (mặc định 10)")
    ap.add_argument("--n-init", type=int, default=10, help="Số lần khởi tạo k-means++ mỗi lần chạy (mặc định 10)")
    ap.add_argument("--out-dir", type=Path, default=THU_MUC_RESULTS, help="Thư mục lưu file CSV kết quả")
    args = ap.parse_args()

    # Nếu người dùng gọi chạy file nhưng quên ghi cờ thì mặc định vẫn chạy cả --tran-chieu
    chay_tc = args.tran_chieu or True

    dl = chuan_bi(thu_muc_raw=args.data, kich_thuoc=args.size, che_do_trung=args.trung)
    X, y = dl["X"], dl["y"]
    del dl
    gc.collect()

    # Kiểm tra nhanh sự nhất quán của bộ chia phân tầng 5 phần với hạt giống đã ghi
    _ = chia_stratified_kfold_indices(y, n_splits=5, seed=args.seed)

    if not args.chi_quet_k:
        thi_nghiem_tran_chieu(
            X, y, seed=args.seed, out_csv=args.out_dir / "tran_chieu.csv"
        )

    thi_nghiem_quet_k(
        X, y, seed_goc=args.seed, n_runs=args.runs, n_init=args.n_init,
        out_csv=args.out_dir / "quet_k.csv"
    )


if __name__ == "__main__":
    main()
