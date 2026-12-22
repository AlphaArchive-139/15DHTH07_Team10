#!/usr/bin/env python3
"""
File chạy riêng thí nghiệm quét k cho k-means trên không gian PCA (Bước 6c).
Đặt tại: experiments/quet_k.py

Chạy đầy đủ từ thư mục gốc dự án:
    python experiments/quet_k.py

Nếu bị ngắt giữa chừng (ví dụ ở k lớn), chạy tiếp các mức k chưa có trong CSV:
    python experiments/quet_k.py --tiep-tuc
"""

import argparse
import csv
import gc
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import normalized_mutual_info_score

THU_MUC_GOC = Path(__file__).resolve().parents[1]
if str(THU_MUC_GOC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_GOC))

from data.tien_xu_ly import chuan_bi  # noqa: E402
from models.do_do import ari_tu_viet, silhouette_tu_viet  # noqa: E402
from models.giam_chieu import pca_gram  # noqa: E402
from models.kmeans import KMeansTuViet, _tinh_khoang_cach_binh_phuong, kmeans_pp, lloyd  # noqa: E402

THU_MUC_RESULTS = THU_MUC_GOC / "results"
CSV_MAC_DINH = THU_MUC_RESULTS / "quet_k.csv"
DANH_SACH_K_CO_DINH = [2, 5, 10, 20, 50, 100, 200]
FIELDNAMES_CSV = [
    "k",
    "n_runs",
    "n_init",
    "ari_mean",
    "ari_std",
    "nmi_mean",
    "nmi_std",
    "silhouette_mean",
    "silhouette_std",
    "time_mean_s",
    "time_std_s",
]


def _khoang_cach_an_toan_bo_nho(X: np.ndarray, tam: np.ndarray) -> np.ndarray:
    """
    Tính ma trận khoảng cách bình phương ||x_i - mu_j||^2 kích thước (n, k)
    qua khai triển ||x||^2 + ||mu||^2 - 2 * (X @ mu.T) dùng BLAS tốc độ cao,
    vừa nhanh gấp ~40 lần vừa không cấp phát mảng 3 chiều (buoc, k, d).
    """
    X64 = np.asarray(X, dtype=np.float64)
    T64 = np.asarray(tam, dtype=np.float64)
    x_norm2 = np.sum(X64 * X64, axis=1)[:, None]   # (n, 1)
    t_norm2 = np.sum(T64 * T64, axis=1)[None, :]   # (1, k)
    d2 = x_norm2 + t_norm2 - 2.0 * (X64 @ T64.T)
    np.maximum(d2, 0.0, out=d2)
    return d2


class KMeansTietKiemRam(KMeansTuViet):
    """KMeansTuViet giữ nguyên thuật toán k-means++ & Lloyd, tối ưu bộ nhớ tạm khi k lớn."""

    def fit(self, X: np.ndarray):
        rng_chinh = np.random.default_rng(self.random_state)
        best_inertia = np.inf
        best_labels = None
        best_centers = None
        best_history = []
        all_inertias = []

        # Tạm thay hàm tính khoảng cách khối nhỏ trong phạm vi fit
        import models.kmeans as km_mod
        ham_cu = km_mod._tinh_khoang_cach_binh_phuong
        km_mod._tinh_khoang_cach_binh_phuong = _khoang_cach_an_toan_bo_nho
        try:
            for _ in range(self.n_init):
                seed_con = int(rng_chinh.integers(0, 2**31 - 1))
                rng_lan = np.random.default_rng(seed_con)
                tam_khoi_tao = kmeans_pp(X, self.n_clusters, rng_lan)
                nhan, qt, tam_cuoi, lich_su = lloyd(
                    X, tam_khoi_tao, so_vong=self.max_iter, eps=self.tol
                )
                all_inertias.append(qt)
                if qt < best_inertia:
                    best_inertia = qt
                    best_labels = nhan
                    best_centers = tam_cuoi
                    best_history = lich_su
                del tam_khoi_tao, tam_cuoi, lich_su
                gc.collect()
        finally:
            km_mod._tinh_khoang_cach_binh_phuong = ham_cu

        self.inertia_ = float(best_inertia)
        self.labels_ = best_labels
        self.cluster_centers_ = best_centers
        self.lich_su_quan_tinh_tot_nhat_ = best_history
        self.tat_ca_quan_tinh_ = all_inertias
        return self


def _doc_cac_k_da_co(csv_path: Path) -> set[int]:
    if not csv_path.exists():
        return set()
    da_co = set()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            try:
                da_co.add(int(r["k"]))
            except (KeyError, ValueError, TypeError):
                continue
    return da_co


def _ghi_mot_dong_csv(csv_path: Path, row: dict, ghi_header: bool):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if ghi_header else "a"
    with csv_path.open(mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES_CSV)
        if ghi_header:
            writer.writeheader()
        writer.writerow(row)


def chay_quet_k(
    X: np.ndarray,
    y: np.ndarray,
    seed_goc: int = 42,
    n_runs: int = 10,
    n_init: int = 10,
    out_csv: Path = CSV_MAC_DINH,
    tiep_tuc: bool = False,
):
    n, p = X.shape
    tran_k = min(n - 1, p)
    ds_k = sorted(set([k for k in DANH_SACH_K_CO_DINH if 1 <= k < tran_k] + [tran_k]))

    da_xong = _doc_cac_k_da_co(out_csv) if tiep_tuc else set()
    ghi_header = not (tiep_tuc and out_csv.exists() and out_csv.stat().st_size > 0)

    # Tính trước không gian PCA tối đa (tran_k chiều) một lần rồi giải phóng X
    pca_full = pca_gram(X, n_components=tran_k)
    Xc_full = (np.asarray(X, dtype=np.float64) - pca_full["mean_"]) @ pca_full["components_"].T
    del pca_full
    gc.collect()

    print("=" * 96)
    print(
        f"QUÉT k RIÊNG BIỆT (n={n}, p={p}, trần n-1={tran_k}, "
        f"runs={n_runs}, n_init={n_init}, seed={seed_goc})"
    )
    print(f"File đích: {out_csv}")
    print("=" * 96)
    print(
        f"{'k':>6} {'ARI (mean±std)':>18} {'NMI (mean±std)':>18} "
        f"{'Silhouette (mean±std)':>22} {'Thời gian (s)':>15}"
    )
    print("-" * 96)

    for k in ds_k:
        if k in da_xong:
            print(f"{k:>6} [đã có trong {out_csv.name}, bỏ qua]")
            continue

        Z_k = np.array(Xc_full[:, :k], copy=True)
        ari_list, nmi_list, sil_list, time_list = [], [], [], []

        for run_idx in range(n_runs):
            seed_run = seed_goc + k * 100 + run_idx
            t0 = time.perf_counter()
            km = KMeansTietKiemRam(
                n_clusters=k, n_init=n_init, max_iter=300, tol=1e-6, random_state=seed_run
            )
            labels = km.fit_predict(Z_k)
            dt = time.perf_counter() - t0

            ari_list.append(ari_tu_viet(labels, y))
            nmi_list.append(float(normalized_mutual_info_score(y, labels)))
            sil_list.append(silhouette_tu_viet(Z_k, labels, metric="euclidean"))
            time_list.append(dt)

            del km, labels
            gc.collect()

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
        _ghi_mot_dong_csv(out_csv, row, ghi_header=ghi_header)
        ghi_header = False

        print(
            f"{k:>6} "
            f"{row['ari_mean']:>8.4f}±{row['ari_std']:<8.4f} "
            f"{row['nmi_mean']:>8.4f}±{row['nmi_std']:<8.4f} "
            f"{row['silhouette_mean']:>10.4f}±{row['silhouette_std']:<10.4f} "
            f"{row['time_mean_s']:>7.3f}±{row['time_std_s']:<6.3f}",
            flush=True,
        )

        del Z_k, ari_list, nmi_list, sil_list, time_list
        gc.collect()

    print("-" * 96)
    print(f"Hoàn tất lưu kết quả vào: {out_csv}")


def main():
    ap = argparse.ArgumentParser(description="Chạy riêng thí nghiệm quét k ra results/quet_k.csv")
    ap.add_argument("--data", type=Path, default=None, help="Thư mục dataset (mặc định data/raw)")
    ap.add_argument("--size", type=int, default=64, help="Kích thước ảnh (mặc định 64)")
    ap.add_argument("--trung", choices=["giu", "bo_trung"], default="giu", help="Chế độ xử lý ảnh trùng")
    ap.add_argument("--seed", type=int, default=42, help="Hạt giống gốc (mặc định 42)")
    ap.add_argument("--runs", type=int, default=10, help="Số lần lặp mỗi mức k (mặc định 10)")
    ap.add_argument("--n-init", type=int, default=10, help="Số lần khởi tạo k-means++ (mặc định 10)")
    ap.add_argument("--out", type=Path, default=CSV_MAC_DINH, help="Đường dẫn file CSV đầu ra")
    ap.add_argument("--tiep-tuc", action="store_true", help="Bỏ qua các mức k đã có sẵn trong file CSV")
    args = ap.parse_args()

    dl = chuan_bi(thu_muc_raw=args.data, kich_thuoc=args.size, che_do_trung=args.trung)
    X, y = dl["X"], dl["y"]
    del dl
    gc.collect()

    chay_quet_k(
        X=X,
        y=y,
        seed_goc=args.seed,
        n_runs=args.runs,
        n_init=args.n_init,
        out_csv=args.out,
        tiep_tuc=args.tiep_tuc,
    )


if __name__ == "__main__":
    main()
