#!/usr/bin/env python3
"""
Bước 5a: PCA tự viết qua SVD và thủ thuật ma trận Gram cho trường hợp n << p.
Đặt tại: models/giam_chieu.py

Chạy kiểm thử & đo thời gian:
    python models/giam_chieu.py
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA as SklearnPCA

THU_MUC_GOC = Path(__file__).resolve().parents[1]
if str(THU_MUC_GOC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_GOC))


def _chuan_hoa_dau_cot(components: np.ndarray) -> np.ndarray:
    """
    Quy ước dấu duy nhất cho từng hàng/cột thành phần chính (shape: (k, p) hoặc (p, k))
    để so sánh trị tuyệt đối giữa các cài đặt không bị lệch dấu ±1.
    """
    comp = components.copy()
    if comp.ndim == 1:
        idx_max = int(np.argmax(np.abs(comp)))
        if comp[idx_max] < 0:
            comp = -comp
        return comp
    # Nếu dạng (k, p): chuẩn hóa theo từng thành phần (hàng i)
    for i in range(comp.shape[0]):
        idx_max = int(np.argmax(np.abs(comp[i])))
        if comp[i, idx_max] < 0:
            comp[i] = -comp[i]
    return comp


def pca_svd(X: np.ndarray, n_components: int | None = None):
    """
    PCA tự viết qua SVD trực tiếp trên ma trận đã căn giữa X_c (n, p).
    Trả về dict chứa:
      - components_: (k, p) các véc-tơ thành phần chính hàng
      - explained_variance_: (k,) phương sai giải thích mỗi thành phần
      - explained_variance_ratio_: (k,) tỉ lệ phương sai
      - singular_values_: (k,) giá trị kỳ dị
      - mean_: (p,) trung bình từng cột
      - rank_: hạng số học của X_c
    """
    X64 = np.asarray(X, dtype=np.float64)
    n, p = X64.shape
    mean = X64.mean(axis=0)
    Xc = X64 - mean

    # Xc = U @ diag(S) @ Vt
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    max_rank = min(n - 1, p)
    tol = np.finfo(np.float64).eps * max(n, p) * (S[0] if len(S) > 0 else 1.0)
    rank = int(np.sum(S > tol))

    if n_components is None:
        k = max_rank
    else:
        if not (1 <= n_components <= max_rank):
            raise ValueError(f"n_components phải nằm trong [1, {max_rank}], nhận {n_components}.")
        k = int(n_components)

    S_k = S[:k]
    Vt_k = Vt[:k]
    # Phương sai mẫu với mẫu số (n - 1) khớp chuẩn PCA
    var_all = (S ** 2) / max(n - 1, 1)
    var_k = (S_k ** 2) / max(n - 1, 1)
    total_var = float(np.sum(var_all)) if np.sum(var_all) > 0 else 1.0

    return {
        "components_": Vt_k,
        "explained_variance_": var_k,
        "explained_variance_ratio_": var_k / total_var,
        "singular_values_": S_k,
        "mean_": mean,
        "rank_": rank,
        "max_rank_theory_": max_rank,
    }


def pca_gram(X: np.ndarray, n_components: int | None = None):
    """
    PCA qua thủ thuật ma trận Gram (khi n << p):
      1. Tính ma trận Gram G = Xc @ Xc.T kích thước (n, n) thay vì Xc.T @ Xc (p, p).
      2. Phân tích trị riêng G = U @ diag(eigvals) @ U.T.
      3. Giá trị kỳ dị sigma_i = sqrt(max(eigvals_i, 0)), suy ngược:
           v_i = (Xc.T @ u_i) / sigma_i
    """
    X64 = np.asarray(X, dtype=np.float64)
    n, p = X64.shape
    mean = X64.mean(axis=0)
    Xc = X64 - mean

    # Bước 1 & 2: Ma trận Gram (n x n)
    G = Xc @ Xc.T
    eigvals, U = np.linalg.eigh(G)

    # Sắp xếp giảm dần theo trị riêng
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    U = U[:, order]

    S_all = np.sqrt(eigvals)
    max_rank = min(n - 1, p)
    tol = np.finfo(np.float64).eps * max(n, p) * (S_all[0] if S_all.size > 0 else 0.0)
    rank = min(int(np.sum(S_all > tol)), min(n - 1, p))

    if n_components is None:
        k = max_rank
    else:
        if not (1 <= n_components <= max_rank):
            raise ValueError(f"n_components phải nằm trong [1, {max_rank}], nhận {n_components}.")
        k = int(n_components)

    S_k = S_all[:k]
    U_k = U[:, :k]

    # Bước 3: Suy ngược v_i = (Xc.T @ u_i) / sigma_i cho các thành phần có sigma_i > tol
    V_k = np.zeros((p, k), dtype=np.float64)
    valid = S_k > tol
    if np.any(valid):
        V_k[:, valid] = (Xc.T @ U_k[:, valid]) / S_k[valid][None, :]

    # Chuẩn hóa trực giao cột để triệt tiêu sai số số học nhỏ khi suy ngược
    if k > 0 and np.any(valid):
        V_valid, _ = np.linalg.qr(V_k[:, valid], mode="reduced")
        # Đảm bảo hướng dấu khớp với (Xc.T @ U_k) / S_k
        raw_valid = V_k[:, valid]
        for j in range(V_valid.shape[1]):
            if np.dot(V_valid[:, j], raw_valid[:, j]) < 0:
                V_valid[:, j] = -V_valid[:, j]
        V_k[:, valid] = V_valid

    components_k = V_k.T  # (k, p)
    var_all = (S_all ** 2) / max(n - 1, 1)
    var_k = (S_k ** 2) / max(n - 1, 1)
    total_var = float(np.sum(var_all)) if np.sum(var_all) > 0 else 1.0

    return {
        "components_": components_k,
        "explained_variance_": var_k,
        "explained_variance_ratio_": var_k / total_var,
        "singular_values_": S_k,
        "mean_": mean,
        "rank_": rank,
        "max_rank_theory_": max_rank,
    }


def pca_cov_thong_thuong(X: np.ndarray, n_components: int | None = None):
    """
    Cách thông thường qua ma trận hiệp phương sai / tích Xc.T @ Xc kích thước (p, p).
    Dùng để đo thời gian đối chiếu khi p lớn (n << p).
    """
    X64 = np.asarray(X, dtype=np.float64)
    n, p = X64.shape
    mean = X64.mean(axis=0)
    Xc = X64 - mean

    C = (Xc.T @ Xc) / max(n - 1, 1)  # (p x p)
    eigvals, V = np.linalg.eigh(C)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    V = V[:, order]

    max_rank = min(n - 1, p)
    k = max_rank if n_components is None else int(n_components)
    if not (1 <= k <= max_rank):
        raise ValueError(f"n_components phải nằm trong [1, {max_rank}], nhận {k}.")

    var_all = eigvals
    var_k = eigvals[:k]
    total_var = float(np.sum(var_all)) if np.sum(var_all) > 0 else 1.0

    return {
        "components_": V[:, :k].T,
        "explained_variance_": var_k,
        "explained_variance_ratio_": var_k / total_var,
        "singular_values_": np.sqrt(np.maximum(var_k * max(n - 1, 1), 0.0)),
        "mean_": mean,
        "max_rank_theory_": max_rank,
    }


class PCATuViet:
    """Bộ biến đổi PCA tự viết (mặc định dùng Gram khi n < p, hoặc chọn phương pháp rõ ràng)."""

    def __init__(self, n_components: int | None = None, method: str = "gram"):
        if method not in ("gram", "svd", "cov"):
            raise ValueError("method phải là 'gram', 'svd', hoặc 'cov'.")
        self.n_components = n_components
        self.method = method
        self.components_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None
        self.singular_values_ = None
        self.mean_ = None
        self.rank_ = None

    def fit(self, X: np.ndarray):
        if self.method == "gram":
            res = pca_gram(X, self.n_components)
        elif self.method == "svd":
            res = pca_svd(X, self.n_components)
        else:
            res = pca_cov_thong_thuong(X, self.n_components)

        self.components_ = res["components_"]
        self.explained_variance_ = res["explained_variance_"]
        self.explained_variance_ratio_ = res["explained_variance_ratio_"]
        self.singular_values_ = res["singular_values_"]
        self.mean_ = res["mean_"]
        self.rank_ = res.get("rank_")
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.components_ is None:
            raise RuntimeError("PCA chưa được fit.")
        X64 = np.asarray(X, dtype=np.float64)
        return (X64 - self.mean_) @ self.components_.T

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def kiem_thu_va_do_thoi_gian(X: np.ndarray, k: int = 50, n_repeat: int = 3):
    """Kiểm thử sai lệch giữa các cách PCA (< 1e-6) và in bảng đo thời gian."""
    n, p = X.shape
    k_eff = min(k, max(1, min(n - 1, p)))

    # Đo thời gian cách thông thường (p x p)
    t_cov_list = []
    res_cov = None
    for _ in range(n_repeat):
        t0 = time.perf_counter()
        res_cov = pca_cov_thong_thuong(X, n_components=k_eff)
        t_cov_list.append(time.perf_counter() - t0)

    # Đo thời gian cách Gram (n x n) + suy ngược
    t_gram_list = []
    res_gram = None
    for _ in range(n_repeat):
        t0 = time.perf_counter()
        res_gram = pca_gram(X, n_components=k_eff)
        t_gram_list.append(time.perf_counter() - t0)

    # Đo thời gian SVD trực tiếp
    t_svd_list = []
    res_svd = None
    for _ in range(n_repeat):
        t0 = time.perf_counter()
        res_svd = pca_svd(X, n_components=k_eff)
        t_svd_list.append(time.perf_counter() - t0)

    # Đối chiếu sklearn PCA
    sk = SklearnPCA(n_components=k_eff, svd_solver="full", random_state=42).fit(X)

    c_cov = _chuan_hoa_dau_cot(res_cov["components_"])
    c_gram = _chuan_hoa_dau_cot(res_gram["components_"])
    c_svd = _chuan_hoa_dau_cot(res_svd["components_"])
    c_sk = _chuan_hoa_dau_cot(sk.components_)

    diff_gram_cov = float(np.max(np.abs(c_gram - c_cov)))
    diff_gram_svd = float(np.max(np.abs(c_gram - c_svd)))
    diff_gram_sk = float(np.max(np.abs(c_gram - c_sk)))

    t_cov = float(np.mean(t_cov_list))
    t_gram = float(np.mean(t_gram_list))
    t_svd = float(np.mean(t_svd_list))
    speedup = t_cov / max(t_gram, 1e-12)

    print("=" * 74)
    print(f"KIỂM THỬ PCA & THỦ THUẬT MA TRẬN GRAM (n={n}, p={p}, k={k_eff}, lặp={n_repeat})")
    print("=" * 74)
    print(f"Hạng thực tế của Xc          : {res_gram['rank_']} / trần lý thuyết min(n-1, p) = {res_gram['max_rank_theory_']}")
    print(f"Max |V_gram - V_cov(pxp)|    : {diff_gram_cov:.2e}  (< 1e-6 là khớp)")
    print(f"Max |V_gram - V_svd|         : {diff_gram_svd:.2e}")
    print(f"Max |V_gram - V_sklearn|     : {diff_gram_sk:.2e}")
    print("\nBẢNG THỜI GIAN CHẠY TRUNG BÌNH:")
    print(f"{'Phương pháp':<32} {'Ma trận':<14} {'Thời gian (s)':>14} {'Tốc độ so với p×p':>18}")
    print("-" * 80)
    print(f"{'Thông thường (Xc.T @ Xc)':<32} {f'{p}×{p}':<14} {t_cov:>14.4f} {'1.00x (chuẩn)':>18}")
    print(f"{'Ma trận Gram + suy ngược':<32} {f'{n}×{n}':<14} {t_gram:>14.4f} {f'{speedup:.2f}x':>18}")
    print(f"{'SVD trực tiếp (Xc)':<32} {f'{n}×{min(n,p)}':<14} {t_svd:>14.4f} {f'{t_cov / max(t_svd, 1e-12):.2f}x':>18}")

    dat = (diff_gram_cov < 1e-6) and (diff_gram_svd < 1e-6)
    print(f"\nKết luận kiểm thử PCA: {'ĐẠT' if dat else 'KHÔNG ĐẠT'}")
    return dat


def main():
    ap = argparse.ArgumentParser(description="Bước 5a: PCA qua SVD & Thủ thuật ma trận Gram")
    ap.add_argument("--k", type=int, default=50, help="Số thành phần chính để kiểm thử")
    ap.add_argument("--repeat", type=int, default=3, help="Số lần lặp đo thời gian")
    ap.add_argument("--seed", type=int, default=42, help="Hạt giống khi dùng dữ liệu tổng hợp")
    args = ap.parse_args()

    try:
        from data.tien_xu_ly import chuan_bi
        dl = chuan_bi()
        X = dl["X"]
        print(f"Đã nạp dữ liệu thật: shape={X.shape}")
    except Exception as exc:
        print(f"Chưa nạp được dữ liệu thật ({exc}). Chạy trên dữ liệu tổng hợp n=400, p=2000...")
        rng = np.random.default_rng(args.seed)
        X = rng.standard_normal((400, 2000))

    kiem_thu_va_do_thoi_gian(X, k=args.k, n_repeat=args.repeat)


if __name__ == "__main__":
    main()
