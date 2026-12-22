#!/usr/bin/env python3
"""
Bước 4: Thuật toán k-means với khởi tạo k-means++ tự viết bằng NumPy.
Đặt tại: models/kmeans.py

Chạy kiểm thử & đối chiếu sklearn + vẽ biểu đồ quán tính giảm đơn điệu:
    python models/kmeans.py
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans as SklearnKMeans

THU_MUC_GOC = Path(__file__).resolve().parents[1]
if str(THU_MUC_GOC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_GOC))

THU_MUC_HINH = THU_MUC_GOC / "results" / "hinh"


def _tinh_khoang_cach_binh_phuong(X: np.ndarray, tam: np.ndarray) -> np.ndarray:
    """
    Tính ma trận khoảng cách bình phương ||x_i - mu_j||^2 có kích thước (n, k).
    Chia theo từng khối dòng để tiết kiệm bộ nhớ khi n hoặc k lớn.
    """
    X64 = np.asarray(X, dtype=np.float64)
    T64 = np.asarray(tam, dtype=np.float64)
    n = len(X64)
    k = len(T64)
    out = np.empty((n, k), dtype=np.float64)
    buoc = 256
    for start in range(0, n, buoc):
        end = min(start + buoc, n)
        diff = X64[start:end, None, :] - T64[None, :, :]
        out[start:end] = np.einsum("nkd,nkd->nk", diff, diff)
    return out


def tinh_quan_tinh(X: np.ndarray, tam: np.ndarray, nhan: np.ndarray) -> float:
    """Tính tổng bình phương khoảng cách từ mỗi điểm tới tâm cụm được gán."""
    X64 = np.asarray(X, dtype=np.float64)
    T64 = np.asarray(tam, dtype=np.float64)
    diff = X64 - T64[nhan]
    return float(np.sum(diff * diff))


def kmeans_pp(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """
    Khởi tạo k tâm ban đầu theo thuật toán k-means++:
    1. Chọn ngẫu nhiên đều 1 điểm làm tâm đầu tiên.
    2. Với mỗi tâm tiếp theo, tính D(x)^2 là bình phương khoảng cách tới tâm gần nhất
       đã chọn, rồi chọn điểm mới với xác suất tỉ lệ với D(x)^2.
    """
    X64 = np.asarray(X, dtype=np.float64)
    n, p = X64.shape
    if not (1 <= k <= n):
        raise ValueError(f"k phải nằm trong [1, {n}], nhận được k={k}.")

    tam = np.empty((k, p), dtype=np.float64)
    idx_dau = int(rng.integers(n))
    tam[0] = X64[idx_dau]

    # Khoảng cách bình phương nhỏ nhất hiện tại của từng điểm tới các tâm đã chọn
    min_d2 = np.sum((X64 - tam[0]) ** 2, axis=1)

    for j in range(1, k):
        d2_moi = np.sum((X64 - tam[j - 1]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2_moi)
        tong_d2 = float(np.sum(min_d2))

        if tong_d2 <= 0.0 or not np.isfinite(tong_d2):
            # Mọi điểm trùng vị trí với tâm đã có -> chọn ngẫu nhiên đều
            idx_ke = int(rng.integers(n))
        else:
            xac_suat = min_d2 / tong_d2
            idx_ke = int(rng.choice(n, p=xac_suat))
        tam[j] = X64[idx_ke]

    return tam


def lloyd(X: np.ndarray, tam: np.ndarray, so_vong: int = 300, eps: float = 1e-6):
    """
    Chạy vòng lặp Lloyd từ bộ tâm khởi tạo `tam`.
    Mỗi vòng:
      1. Gán mỗi điểm về tâm gần nhất.
      2. Cập nhật từng tâm bằng trung bình cộng các điểm trong cụm (xử lý nếu cụm rỗng).
      3. Ghi nhận quán tính và dừng khi dịch chuyển tâm lớn nhất <= eps.

    Trả về:
      - nhan: mảng nhãn cụm (n,) kiểu int64
      - quan_tinh: giá trị quán tính cuối cùng (float)
      - tam_cuoi: mảng tâm cụm cuối cùng (k, p) kiểu float64
      - lich_su_quan_tinh: danh sách quán tính sau từng vòng lặp
    """
    X64 = np.asarray(X, dtype=np.float64)
    tam_ht = np.array(tam, dtype=np.float64, copy=True)
    n, p = X64.shape
    k = len(tam_ht)
    lich_su_quan_tinh = []

    nhan = np.zeros(n, dtype=np.int64)
    for _ in range(so_vong):
        # Bước 1: Gán nhãn theo tâm gần nhất
        d2 = _tinh_khoang_cach_binh_phuong(X64, tam_ht)
        nhan = np.argmin(d2, axis=1)

        # Bước 2: Cập nhật tâm cụm
        tam_moi = np.empty_like(tam_ht)
        cum_rong = []
        for j in range(k):
            mask = nhan == j
            if np.any(mask):
                tam_moi[j] = X64[mask].mean(axis=0)
            else:
                cum_rong.append(j)

        if cum_rong:
            # Gán tâm mới cho cụm rỗng bằng các điểm có khoảng cách lớn nhất tới tâm hiện tại
            d2_gan = d2[np.arange(n), nhan]
            thu_tu_xa = np.argsort(d2_gan)[::-1]
            con_tro = 0
            for j in cum_rong:
                while con_tro < n and int(thu_tu_xa[con_tro]) in set(
                    np.flatnonzero(np.all(np.isclose(X64[thu_tu_xa[con_tro]], tam_moi), axis=1))
                ):
                    con_tro += 1
                idx_chon = int(thu_tu_xa[min(con_tro, n - 1)])
                tam_moi[j] = X64[idx_chon]
                con_tro += 1

            # Gán lại nhãn sau khi bổ sung tâm cụm rỗng
            d2 = _tinh_khoang_cach_binh_phuong(X64, tam_moi)
            nhan = np.argmin(d2, axis=1)

        quan_tinh_ht = tinh_quan_tinh(X64, tam_moi, nhan)
        lich_su_quan_tinh.append(quan_tinh_ht)

        # Bước 3: Kiểm tra hội tụ theo độ dịch chuyển cực đại của các tâm
        dich_chuyen_max = float(np.max(np.linalg.norm(tam_moi - tam_ht, axis=1)))
        tam_ht = tam_moi
        if dich_chuyen_max <= eps:
            break

    return nhan, lich_su_quan_tinh[-1], tam_ht, lich_su_quan_tinh


class KMeansTuViet:
    """Bộ gom cụm k-means tự viết hỗ trợ chạy nhiều lần khởi tạo k-means++ (n_init)."""

    def __init__(self, n_clusters: int = 5, n_init: int = 10, max_iter: int = 300,
                 tol: float = 1e-6, random_state: int | None = 42):
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

        self.cluster_centers_ = None
        self.labels_ = None
        self.inertia_ = np.inf
        self.lich_su_quan_tinh_tot_nhat_ = []
        self.tat_ca_quan_tinh_ = []

    def fit(self, X: np.ndarray):
        rng_chinh = np.random.default_rng(self.random_state)
        best_inertia = np.inf
        best_labels = None
        best_centers = None
        best_history = []
        all_inertias = []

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

        self.inertia_ = float(best_inertia)
        self.labels_ = best_labels
        self.cluster_centers_ = best_centers
        self.lich_su_quan_tinh_tot_nhat_ = best_history
        self.tat_ca_quan_tinh_ = all_inertias
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.cluster_centers_ is None:
            raise RuntimeError("Mô hình chưa được khớp: gọi fit(X) trước.")
        d2 = _tinh_khoang_cach_binh_phuong(X, self.cluster_centers_)
        return np.argmin(d2, axis=1)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).labels_


# --------------------------------------------------------------------------- #
# Vẽ hình chứng minh quán tính giảm đơn điệu & Kiểm thử đối chiếu sklearn
# --------------------------------------------------------------------------- #
def ve_quan_tinh_giam_don_dieu(lich_su_quan_tinh: list[float], k: int,
                               n_init: int, out_path: Path):
    """Vẽ đường biến thiên quán tính qua từng vòng lặp Lloyd để chứng minh giảm đơn điệu."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vong = np.arange(1, len(lich_su_quan_tinh) + 1)
    qt = np.asarray(lich_su_quan_tinh, dtype=np.float64)

    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    ax.plot(vong, qt, marker="o", markersize=4.5, linewidth=1.8, color="#1565c0",
            label="Quán tính (Inertia) lần chạy tốt nhất")

    ax.set_xlabel("Vòng lặp Lloyd (lần cập nhật)")
    ax.set_ylabel("Quán tính — Tổng bình phương khoảng cách")
    ax.set_title(
        f"Quán tính giảm đơn điệu qua các vòng lặp Lloyd (k={k}, n_init={n_init})",
        fontweight="bold",
    )
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=True, loc="upper right")

    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Đã lưu biểu đồ quán tính: {out_path}")


def kiem_thu_va_doi_chieu(X: np.ndarray, k: int = 5, n_init: int = 10,
                          seed: int = 42, ve_hinh: bool = True):
    """Kiểm thử tính đơn điệu của quán tính và so sánh kết quả với sklearn.cluster.KMeans."""
    model = KMeansTuViet(n_clusters=k, n_init=n_init, max_iter=300, tol=1e-6, random_state=seed)
    model.fit(X)

    # 1. Kiểm tra quán tính giảm đơn điệu (cho phép sai số làm tròn dấu phẩy động rất nhỏ 1e-9)
    hs = np.asarray(model.lich_su_quan_tinh_tot_nhat_, dtype=np.float64)
    hieu = np.diff(hs)
    giam_don_dieu = bool(np.all(hieu <= 1e-9))

    # 2. Kiểm tra trên mọi lần khởi tạo riêng lẻ
    rng_check = np.random.default_rng(seed + 100)
    don_dieu_moi_lan = True
    for _ in range(5):
        tam0 = kmeans_pp(X, k, rng_check)
        _, _, _, ls_lan = lloyd(X, tam0, so_vong=300, eps=1e-6)
        if not np.all(np.diff(ls_lan) <= 1e-9):
            don_dieu_moi_lan = False
            break

    # 3. Đối chiếu với sklearn.cluster.KMeans
    sk = SklearnKMeans(n_clusters=k, init="k-means++", n_init=n_init, max_iter=300,
                       tol=1e-6, random_state=seed)
    sk.fit(X)

    print("=" * 72)
    print(f"KIỂM THỬ K-MEANS TỰ VIẾT vs SKLEARN (n={len(X)}, p={X.shape[1]}, k={k}, n_init={n_init})")
    print("=" * 72)
    print(f"Số vòng lặp của lần khởi tạo tốt nhất : {len(hs)} vòng")
    print(f"Quán tính đầu -> cuối (tốt nhất)     : {hs[0]:.6f} -> {hs[-1]:.6f}")
    print(f"Hiệu lớn nhất giữa 2 vòng liên tiếp : {np.max(hieu):.2e} (<= 1e-9 là giảm đơn điệu)")
    print(f"Kiểm tra quán tính giảm đơn điệu     : {'ĐẠT' if (giam_don_dieu and don_dieu_moi_lan) else 'KHÔNG ĐẠT'}")
    print(f"Quán tính k-means tự viết (n_init={n_init}) : {model.inertia_:.6f}")
    print(f"Quán tính sklearn KMeans (n_init={n_init})   : {sk.inertia_:.6f}")
    chenh_lech_pct = (model.inertia_ - sk.inertia_) / sk.inertia_ * 100.0
    print(f"Chênh lệch so với sklearn            : {model.inertia_ - sk.inertia_:+.6f} ({chenh_lech_pct:+.3f}%)")

    if ve_hinh:
        ve_quan_tinh_giam_don_dieu(
            model.lich_su_quan_tinh_tot_nhat_,
            k=k,
            n_init=n_init,
            out_path=THU_MUC_HINH / "b4_quan_tinh_giam_don_dieu.png",
        )

    return model, sk


def main():
    ap = argparse.ArgumentParser(description="Bước 4: k-means++ tự viết và kiểm thử")
    ap.add_argument("--k", type=int, default=5, help="Số cụm k (mặc định 5)")
    ap.add_argument("--n-init", type=int, default=10, help="Số lần khởi tạo k-means++ (mặc định 10)")
    ap.add_argument("--seed", type=int, default=42, help="Hạt giống ngẫu nhiên (mặc định 42)")
    ap.add_argument("--khong-ve-hinh", action="store_true", help="Bỏ qua lưu biểu đồ quán tính")
    args = ap.parse_args()

    # Thử nạp dữ liệu tiền xử lý thật; nếu chưa có dữ liệu thô trên máy thì chạy trên bộ dữ liệu mẫu
    try:
        from data.tien_xu_ly import chuan_bi
        dl = chuan_bi()
        X = dl["X"]
        print(f"Đã nạp dữ liệu thật từ tiền xử lý: shape={X.shape}")
    except Exception as exc:
        print(f"Chưa dùng được dữ liệu thật ({exc}). Chạy kiểm thử trên dữ liệu tổng hợp...")
        rng = np.random.default_rng(args.seed)
        X = rng.standard_normal((600, 16))

    kiem_thu_va_doi_chieu(
        X, k=args.k, n_init=args.n_init, seed=args.seed, ve_hinh=not args.khong_ve_hinh
    )


if __name__ == "__main__":
    main()