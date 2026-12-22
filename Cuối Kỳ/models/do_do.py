#!/usr/bin/env python3
"""
Bước 5b: Hệ số bóng (Silhouette Score) và Chỉ số Rand hiệu chỉnh (ARI) tự viết.
ARI tính trực tiếp từ bảng chéo cụm × nhãn và công thức tổ hợp C(n, 2).
Đặt tại: models/do_do.py

Chạy kiểm thử khớp scikit-learn tới 1e-9:
    python models/do_do.py
"""

import argparse
import gc
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score as sk_ari
from sklearn.metrics import silhouette_score as sk_silhouette

THU_MUC_GOC = Path(__file__).resolve().parents[1]
if str(THU_MUC_GOC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_GOC))


def _to_hop_chap_2(x: np.ndarray | float | int) -> np.ndarray:
    """Công thức tổ hợp chập 2: C(x, 2) = x * (x - 1) / 2."""
    arr = np.asarray(x, dtype=np.float64)
    return arr * (arr - 1.0) / 2.0


def bang_cheo_cum_nhan(labels_cluster: np.ndarray, labels_true: np.ndarray):
    """
    Lập bảng chéo (contingency matrix) kích thước (n_clusters_unique, n_true_unique):
    M[i, j] là số mẫu thuộc cụm thứ i và có nhãn thật thứ j.
    """
    c_arr = np.asarray(labels_cluster)
    t_arr = np.asarray(labels_true)
    if c_arr.shape != t_arr.shape or c_arr.ndim != 1:
        raise ValueError("labels_cluster và labels_true phải là mảng 1 chiều cùng độ dài.")
    if len(c_arr) == 0:
        raise ValueError("Mảng nhãn rỗng.")

    c_vals, c_inv = np.unique(c_arr, return_inverse=True)
    t_vals, t_inv = np.unique(t_arr, return_inverse=True)

    M = np.zeros((len(c_vals), len(t_vals)), dtype=np.int64)
    np.add.at(M, (c_inv, t_inv), 1)
    return M, c_vals, t_vals


def ari_tu_viet(labels_cluster: np.ndarray, labels_true: np.ndarray) -> float:
    """
    Tính Adjusted Rand Index (ARI) tự viết bằng NumPy qua:
      - Bảng chéo cụm × nhãn (M)
      - Công thức tổ hợp C(x, 2) = x * (x - 1) / 2
    """
    n = len(labels_cluster)
    if n < 2:
        return 0.0

    M, _, _ = bang_cheo_cum_nhan(labels_cluster, labels_true)
    M64 = M.astype(np.float64)

    a = M64.sum(axis=1)
    b = M64.sum(axis=0)

    tong_c_m = float(np.sum(_to_hop_chap_2(M64)))
    tong_c_a = float(np.sum(_to_hop_chap_2(a)))
    tong_c_b = float(np.sum(_to_hop_chap_2(b)))
    c_n_2 = float(_to_hop_chap_2(n))

    if c_n_2 == 0.0:
        return 0.0

    ky_vong = (tong_c_a * tong_c_b) / c_n_2
    trung_binh_max = 0.5 * (tong_c_a + tong_c_b)
    mau_so = trung_binh_max - ky_vong

    if mau_so == 0.0:
        return 1.0 if tong_c_m == ky_vong else 0.0

    tu_so = tong_c_m - ky_vong
    return float(tu_so / mau_so)


def _tinh_ma_tran_khoang_cach_euclidean(X64: np.ndarray, buoc: int = 128) -> np.ndarray:
    """
    Tính ma trận khoảng cách Euclidean (n x n) kiểu float64 theo từng khối dòng
    để hạn chế cấp phát bộ nhớ tạm lớn cùng lúc.
    """
    n = len(X64)
    dist_mat = np.empty((n, n), dtype=np.float64)
    norm2 = np.sum(X64 * X64, axis=1)

    for i0 in range(0, n, buoc):
        i1 = min(i0 + buoc, n)
        # ||x_i - x_j||^2 = ||x_i||^2 + ||x_j||^2 - 2 * <x_i, x_j>
        d2 = norm2[i0:i1, None] + norm2[None, :] - 2.0 * (X64[i0:i1] @ X64.T)
        np.maximum(d2, 0.0, out=d2)
        dist_mat[i0:i1] = np.sqrt(d2)
        del d2

    # Đường chéo bằng 0 tuyệt đối
    np.fill_diagonal(dist_mat, 0.0)
    return dist_mat


def silhouette_tu_viet(X: np.ndarray, labels: np.ndarray, metric: str = "euclidean") -> float:
    """
    Tính hệ số bóng trung bình (Mean Silhouette Score) tự viết bằng NumPy (float64).
    Dùng ma trận chỉ báo cụm (n x k) để tính a(i) và b(i) gọn và tránh lặp k*k.
    """
    if metric != "euclidean":
        raise ValueError("Hiện hỗ trợ metric='euclidean'.")

    X64 = np.asarray(X, dtype=np.float64)
    lbl = np.asarray(labels)
    if X64.ndim != 2 or len(X64) != len(lbl):
        raise ValueError("Kích thước X và labels không tương thích.")

    n = len(X64)
    unique_labels, inv = np.unique(lbl, return_inverse=True)
    k = len(unique_labels)
    if k <= 1 or k >= n:
        raise ValueError(
            f"Hệ số bóng yêu cầu 2 <= số cụm <= n - 1 (nhận k={k}, n={n})."
        )

    dist_mat = _tinh_ma_tran_khoang_cach_euclidean(X64, buoc=128)
    del X64

    H = np.zeros((n, k), dtype=np.float64)
    H[np.arange(n), inv] = 1.0

    counts = H.sum(axis=0)
    sum_dist_to_cluster = dist_mat @ H
    del dist_mat

    sum_same = np.sum(sum_dist_to_cluster * H, axis=1)
    cnt_same = counts[inv]
    a_vals = np.where(cnt_same > 1.0, sum_same / np.maximum(cnt_same - 1.0, 1.0), 0.0)

    with np.errstate(divide="ignore", invalid="ignore"):
        mean_to_clusters = np.where(
            counts[None, :] > 0.0, sum_dist_to_cluster / counts[None, :], np.inf
        )
    del sum_dist_to_cluster

    mean_other = np.where(H > 0.0, np.inf, mean_to_clusters)
    b_vals = np.min(mean_other, axis=1)
    del mean_to_clusters, mean_other, H

    denom = np.maximum(a_vals, b_vals)
    s_vals = np.where(
        (cnt_same > 1.0) & (denom > 0.0) & np.isfinite(b_vals),
        (b_vals - a_vals) / denom,
        0.0,
    )
    score = float(np.mean(s_vals))
    del a_vals, b_vals, denom, s_vals
    gc.collect()
    return score


def kiem_thu_do_do(X: np.ndarray, y_true: np.ndarray, n_clusters: int = 5, seed: int = 42):
    """Kiểm thử hệ số bóng và ARI tự viết khớp scikit-learn tới sai số < 1e-9."""
    from models.kmeans import KMeansTuViet

    km = KMeansTuViet(n_clusters=n_clusters, n_init=10, random_state=seed).fit(X)
    y_pred = km.labels_
    del km
    gc.collect()

    s_self = silhouette_tu_viet(X, y_pred)
    s_sk = float(sk_silhouette(X, y_pred, metric="euclidean"))
    diff_sil = abs(s_self - s_sk)

    ari_self = ari_tu_viet(y_pred, y_true)
    ari_sk = float(sk_ari(y_true, y_pred))
    diff_ari = abs(ari_self - ari_sk)

    ari_exact = ari_tu_viet(y_true, y_true)
    diff_exact = abs(ari_exact - 1.0)

    dat = (diff_sil < 1e-9) and (diff_ari < 1e-9) and (diff_exact < 1e-9)

    print("=" * 74)
    print(f"KIỂM THỬ HỆ SỐ BÓNG & ARI TỰ VIẾT vs SKLEARN (n={len(X)}, k={n_clusters})")
    print("=" * 74)
    print(f"Silhouette tự viết    : {s_self:.12f}")
    print(f"Silhouette sklearn    : {s_sk:.12f}")
    print(f"|Sai lệch Silhouette|  : {diff_sil:.2e}  (< 1e-9)")
    print("-" * 74)
    print(f"ARI tự viết           : {ari_self:.12f}")
    print(f"ARI sklearn           : {ari_sk:.12f}")
    print(f"|Sai lệch ARI|        : {diff_ari:.2e}  (< 1e-9)")
    print(f"ARI trường hợp khớp   : {ari_exact:.12f} (sai lệch 1.0: {diff_exact:.2e})")
    print("-" * 74)
    print(f"Kết luận kiểm thử độ đo: {'ĐẠT' if dat else 'KHÔNG ĐẠT'}")
    return dat


def main():
    ap = argparse.ArgumentParser(description="Bước 5b: Hệ số bóng & ARI tự viết")
    ap.add_argument("--k", type=int, default=5, help="Số cụm khi kiểm thử")
    ap.add_argument("--max-n", type=int, default=300,
                    help="Số mẫu tối đa dùng cho kiểm thử silhouette nhanh (mặc định 300)")
    ap.add_argument("--seed", type=int, default=42, help="Hạt giống ngẫu nhiên")
    args = ap.parse_args()

    try:
        from data.tien_xu_ly import chuan_bi

        dl = chuan_bi()
        X, y = dl["X"], dl["y"]
        del dl
        gc.collect()

        if len(X) > args.max_n:
            rng = np.random.default_rng(args.seed)
            idx = np.sort(rng.choice(len(X), size=args.max_n, replace=False))
            X = np.array(X[idx], dtype=np.float64, copy=True)
            y = np.array(y[idx], copy=True)
            del idx
            gc.collect()
        else:
            X = np.array(X, dtype=np.float64, copy=True)
            y = np.array(y, copy=True)
        print(f"Đã nạp dữ liệu kiểm thử: shape={X.shape}")
    except Exception as exc:
        print(f"Chưa nạp được dữ liệu thật ({exc}). Chạy trên dữ liệu tổng hợp...")
        rng = np.random.default_rng(args.seed)
        X = rng.standard_normal((250, 16))
        y = rng.integers(0, args.k, size=250)

    kiem_thu_do_do(X, y, n_clusters=args.k, seed=args.seed)


if __name__ == "__main__":
    main()
