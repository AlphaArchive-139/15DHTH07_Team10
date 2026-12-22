#!/usr/bin/env python3
"""
Bộ kiểm thử xác minh toàn bộ các thuật toán tự viết bằng NumPy khớp với scikit-learn:
  1. PCA qua SVD & Thủ thuật ma trận Gram (sai lệch < 1e-6, khớp sklearn.decomposition.PCA).
  2. Hệ số bóng (Silhouette) & ARI tự viết (sai lệch < 1e-9 so với sklearn.metrics).
  3. k-means++ & vòng lặp Lloyd (quán tính giảm đơn điệu, quán tính <= hoặc xấp xỉ sklearn KMeans).
  4. Chia Stratified K-Fold & chuẩn hóa không rò rỉ dữ liệu.

Chạy từ thư mục gốc dự án:
    python tests/test_thuat_toan.py
hoặc:
    pytest -v tests/test_thuat_toan.py
"""

import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans as SklearnKMeans
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.metrics import adjusted_rand_score as sk_ari
from sklearn.metrics import silhouette_score as sk_silhouette

THU_MUC_GOC = Path(__file__).resolve().parents[1]
if str(THU_MUC_GOC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_GOC))

from data.tien_xu_ly import kiem_tra_khong_ro_ri  # noqa: E402
from experiments.cau_hinh import MAX_ITER_LLOYD, SEED_KIEM_THU, SO_LAN_KHOI_TAO_KMEANS, TOL_LLOYD  # noqa: E402
from models.do_do import ari_tu_viet, bang_cheo_cum_nhan, silhouette_tu_viet  # noqa: E402
from models.giam_chieu import PCATuViet, _chuan_hoa_dau_cot, pca_cov_thong_thuong, pca_gram, pca_svd  # noqa: E402
from models.kmeans import KMeansTuViet, kmeans_pp, lloyd  # noqa: E402


class TestThuatToanTuViet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(SEED_KIEM_THU)
        # Bộ dữ liệu giả lập có cấu trúc cụm rõ ràng và p > n để kiểm thử cả Gram trick
        n_moi_cum = 36
        p = 450  # p > n (450 > 180)
        tam_that = rng.normal(0.0, 2.5, size=(5, p))
        X_list, y_list = [], []
        for c in range(5):
            X_list.append(tam_that[c] + rng.normal(0.0, 0.8, size=(n_moi_cum, p)))
            y_list.append(np.full(n_moi_cum, c, dtype=np.int64))
        cls.X = np.vstack(X_list)
        cls.y = np.concatenate(y_list)

    def test_01_pca_svd_gram_khop_sklearn(self):
        """Kiểm chứng PCA SVD, PCA Gram và PCA cov khớp nhau và khớp sklearn (< 1e-6)."""
        k = 20
        res_svd = pca_svd(self.X, n_components=k)
        res_gram = pca_gram(self.X, n_components=k)
        res_cov = pca_cov_thong_thuong(self.X, n_components=k)
        sk = SklearnPCA(n_components=k, svd_solver="full", random_state=SEED_KIEM_THU).fit(self.X)

        # Kiểm tra hạng ma trận và trần min(n - 1, p)
        tran = min(self.X.shape[0] - 1, self.X.shape[1])
        self.assertEqual(res_svd["rank_"], tran)
        self.assertEqual(res_gram["rank_"], tran)

        c_svd = _chuan_hoa_dau_cot(res_svd["components_"])
        c_gram = _chuan_hoa_dau_cot(res_gram["components_"])
        c_cov = _chuan_hoa_dau_cot(res_cov["components_"])
        c_sk = _chuan_hoa_dau_cot(sk.components_)

        self.assertLess(np.max(np.abs(c_gram - c_svd)), 1e-6)
        self.assertLess(np.max(np.abs(c_gram - c_cov)), 1e-6)
        self.assertLess(np.max(np.abs(c_gram - c_sk)), 1e-6)
        self.assertLess(np.max(np.abs(res_gram["explained_variance_"] - sk.explained_variance_)), 1e-6)

        # Kiểm tra phép chiếu transform khớp sklearn
        pca_tv = PCATuViet(n_components=k, method="gram").fit(self.X)
        Z_tv = np.abs(pca_tv.transform(self.X))
        Z_sk = np.abs(sk.transform(self.X))
        self.assertLess(np.max(np.abs(Z_tv - Z_sk)), 1e-5)

    def test_02_ari_va_silhouette_khop_sklearn_1e_9(self):
        """Kiểm chứng ARI (bảng chéo + tổ hợp C(n,2)) và Silhouette khớp sklearn tới < 1e-9."""
        Z = PCATuViet(n_components=15, method="gram").fit_transform(self.X)
        km = KMeansTuViet(
            n_clusters=5,
            n_init=SO_LAN_KHOI_TAO_KMEANS,
            max_iter=MAX_ITER_LLOYD,
            tol=TOL_LLOYD,
            random_state=SEED_KIEM_THU,
        ).fit(Z)
        y_pred = km.labels_

        # Kiểm tra bảng chéo có tổng bằng đúng n
        M, _, _ = bang_cheo_cum_nhan(y_pred, self.y)
        self.assertEqual(int(M.sum()), len(self.y))

        # ARI tự viết vs sklearn
        ari_self = ari_tu_viet(y_pred, self.y)
        ari_ref = float(sk_ari(self.y, y_pred))
        self.assertLess(abs(ari_self - ari_ref), 1e-9)
        self.assertLess(abs(ari_tu_viet(self.y, self.y) - 1.0), 1e-9)

        # Silhouette tự viết vs sklearn
        sil_self = silhouette_tu_viet(Z, y_pred, metric="euclidean")
        sil_ref = float(sk_silhouette(Z, y_pred, metric="euclidean"))
        self.assertLess(abs(sil_self - sil_ref), 1e-9)

    def test_03_kmeans_giam_don_dieu_va_doi_chieu_sklearn(self):
        """Kiểm chứng quán tính giảm đơn điệu qua từng vòng Lloyd và ngang bằng/tốt hơn sklearn."""
        Z = PCATuViet(n_components=15, method="gram").fit_transform(self.X)
        rng = np.random.default_rng(SEED_KIEM_THU)
        tam0 = kmeans_pp(Z, k=5, rng=rng)
        _, _, _, lich_su = lloyd(Z, tam0, so_vong=MAX_ITER_LLOYD, eps=TOL_LLOYD)

        # Quán tính không bao giờ tăng qua các vòng lặp
        hieu = np.diff(lich_su)
        self.assertTrue(np.all(hieu <= 1e-9), f"Quán tính tăng ở một vòng lặp: max_diff={np.max(hieu)}")

        km_tv = KMeansTuViet(
            n_clusters=5,
            n_init=SO_LAN_KHOI_TAO_KMEANS,
            max_iter=MAX_ITER_LLOYD,
            tol=TOL_LLOYD,
            random_state=SEED_KIEM_THU,
        ).fit(Z)
        km_sk = SklearnKMeans(
            n_clusters=5,
            init="k-means++",
            n_init=SO_LAN_KHOI_TAO_KMEANS,
            max_iter=MAX_ITER_LLOYD,
            tol=TOL_LLOYD,
            random_state=SEED_KIEM_THU,
        ).fit(Z)

        # Cho phép sai lệch cực nhỏ nếu rơi vào cực tiểu địa phương tương đương
        self.assertLessEqual(km_tv.inertia_, km_sk.inertia_ * 1.01)

    def test_04_stratified_kfold_khong_ro_ri(self):
        """Kiểm chứng chia phân tầng 5 phần và phép chuẩn hóa hoàn toàn không rò rỉ dữ liệu test."""
        dat, _ = kiem_tra_khong_ro_ri(self.X, self.y, n_splits=5, seed=SEED_KIEM_THU)
        self.assertTrue(dat)


if __name__ == "__main__":
    unittest.main(verbosity=2)
