"""
Yêu cầu B – Đề D63 (UCI HIGGS): hồi quy, biến mục tiêu m_bb.

Các bước:
    1. Đọc dữ liệu, bỏ bản ghi trùng; biến độc lập = mọi cột trừ `nhan` và m_bb.
    2. Chia 80/20 (random_state = SEED).
    3. Pipeline: điền khuyết (trung vị) -> chuẩn hoá -> mô hình. Cả điền khuyết và
       chuẩn hoá chỉ khớp trên tập huấn luyện.
    4. Hồi quy tuyến tính thường, Ridge và Lasso với nhiều alpha.
    5. Bảng MSE, RMSE, MAE, R2 trên tập kiểm tra; biểu đồ dự đoán–thật và phần dư.

Chạy:  python3 partB.py   (chạy từ thư mục sao cho "../Cá Nhân/" trỏ đúng)
"""
import os
import sys

import matplotlib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge, RidgeCV, LassoCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# Cấu hình
# ----------------------------------------------------------------------------
DATA_DIR = "../Cá Nhân/models/"     # thư mục chứa file dữ liệu
OUT = "../Cá Nhân/results/"         # thư mục chứa kết quả
INPUT = DATA_DIR + "BTCN_2033210424.csv"
TARGET = "m_bb"                     # biến mục tiêu (theo phụ lục)
LABEL = "nhan"                      # bị loại khỏi biến độc lập
SEED = 424                          # bốn chữ số cuối MSSV; thầy có thể đổi mã khác
TEST_SIZE = 0.2
RIDGE_ALPHAS = [0.01, 1, 10, 100, 1000]
LASSO_ALPHAS = [0.0001, 0.001, 0.01, 0.1, 1]

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def title(text):
    print(f"\n{'=' * 78}\n{text}\n{'=' * 78}")


# ----------------------------------------------------------------------------
# 1–2. Dữ liệu và chia tập
# ----------------------------------------------------------------------------
def load_split():
    df = pd.read_csv(INPUT).drop_duplicates().reset_index(drop=True)
    features = [c for c in df.columns if c not in (TARGET, LABEL)]
    X, y = df[features], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED)
    title("1–2. DỮ LIỆU VÀ CHIA TẬP 80/20")
    print(f"Biến mục tiêu: {TARGET}; số biến độc lập: {len(features)} (đã loại '{LABEL}' và '{TARGET}')")
    print(f"random_state = {SEED}; huấn luyện: {len(X_train)}; kiểm tra: {len(X_test)}")
    print(f"Ô khuyết trong tập huấn luyện: {int(X_train.isna().sum().sum())}; kiểm tra: {int(X_test.isna().sum().sum())}")
    return features, X_train, X_test, y_train, y_test


# ----------------------------------------------------------------------------
# 3–4. Mô hình
# ----------------------------------------------------------------------------
def make_model(estimator):
    """Điền khuyết -> chuẩn hoá -> mô hình; mọi bước khớp CHỈ trên tập huấn luyện."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), estimator)


def evaluate(model, X_test, y_test):
    pred = model.predict(X_test)
    mse = mean_squared_error(y_test, pred)
    return dict(MSE=mse, RMSE=np.sqrt(mse), MAE=mean_absolute_error(y_test, pred),
                R2=r2_score(y_test, pred)), pred


def fit_all(X_train, X_test, y_train, y_test):
    specs = [("Tuyến tính thường", None, LinearRegression())]
    specs += [("Ridge", a, Ridge(alpha=a)) for a in RIDGE_ALPHAS]
    specs += [("Lasso", a, Lasso(alpha=a, max_iter=100000)) for a in LASSO_ALPHAS]
    rows, models, preds = [], {}, {}
    for name, alpha, est in specs:
        model = make_model(est).fit(X_train, y_train)
        metrics, pred = evaluate(model, X_test, y_test)
        coef = model[-1].coef_
        rows.append(dict(mo_hinh=name, alpha=alpha, **metrics,
                         so_he_so_bang_0=int((np.abs(coef) < 1e-12).sum())))
        models[(name, alpha)], preds[(name, alpha)] = model, pred
    table = pd.DataFrame(rows)
    return table, models, preds


def cv_choice(X_train, y_train):
    """Chọn alpha bằng 5-fold CV TRÊN TẬP HUẤN LUYỆN (không nhìn tập kiểm tra)."""
    ridge = make_model(RidgeCV(alphas=RIDGE_ALPHAS, cv=5)).fit(X_train, y_train)
    lasso = make_model(LassoCV(alphas=LASSO_ALPHAS, cv=5, max_iter=100000)).fit(X_train, y_train)
    return ridge[-1].alpha_, lasso[-1].alpha_


# ----------------------------------------------------------------------------
# 5. Biểu đồ
# ----------------------------------------------------------------------------
def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT + name, dpi=130)
    plt.close(fig)


def plot_pred_vs_true(y_test, preds, labels):
    fig, axes = plt.subplots(1, len(preds), figsize=(5.2 * len(preds), 4.8), sharex=True, sharey=True)
    lim = [min(y_test.min(), *(p.min() for p in preds)), max(y_test.max(), *(p.max() for p in preds))]
    for ax, pred, label in zip(axes, preds, labels):
        ax.scatter(y_test, pred, s=8, alpha=0.5, color="#4c72b0")
        ax.plot(lim, lim, "r--", lw=1, label="Dự đoán = thật")
        ax.set(xlabel="m_bb thật (không đơn vị)", title=label)
        ax.legend()
    axes[0].set_ylabel("m_bb dự đoán (không đơn vị)")
    save(fig, "b1_du_doan_theo_that.png")


def plot_residuals(y_test, preds, labels):
    fig, axes = plt.subplots(2, len(preds), figsize=(5.2 * len(preds), 8))
    for j, (pred, label) in enumerate(zip(preds, labels)):
        res = y_test - pred
        axes[0, j].scatter(pred, res, s=8, alpha=0.5, color="#dd8452")
        axes[0, j].axhline(0, color="r", ls="--", lw=1)
        axes[0, j].set(xlabel="m_bb dự đoán (không đơn vị)", ylabel="Phần dư = thật − dự đoán (không đơn vị)",
                       title=label)
        axes[1, j].hist(res, bins=40, color="#55a868", edgecolor="w")
        axes[1, j].set(xlabel="Phần dư (không đơn vị)", ylabel="Số bản ghi (bản ghi)",
                       title=f"Phân phối phần dư (trung bình {res.mean():.3f})")
    save(fig, "b2_phan_du.png")


def plot_alpha_curves(table):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, color in [("Ridge", "#8172b2"), ("Lasso", "#c44e52")]:
        t = table[table.mo_hinh == name]
        ax.plot(t["alpha"], t["R2"], "o-", color=color, label=name)
    base = table.loc[table.mo_hinh == "Tuyến tính thường", "R2"].iloc[0]
    ax.axhline(base, color="k", ls="--", lw=1, label="Tuyến tính thường")
    ax.set_xscale("log")
    ax.set(xlabel="alpha (thang log, không đơn vị)", ylabel="R² trên tập kiểm tra (không đơn vị)",
           title="R² theo alpha")
    ax.legend()
    ax.grid(alpha=0.3)
    save(fig, "b3_r2_theo_alpha.png")


# ----------------------------------------------------------------------------
def main():
    os.makedirs(OUT, exist_ok=True)
    features, X_train, X_test, y_train, y_test = load_split()

    table, models, preds = fit_all(X_train, X_test, y_train, y_test)
    a_ridge, a_lasso = cv_choice(X_train, y_train)
    table["chon_boi_CV_train"] = [
        (r.mo_hinh == "Ridge" and r.alpha == a_ridge) or (r.mo_hinh == "Lasso" and r.alpha == a_lasso)
        for r in table.itertuples()]
    table.round(6).to_csv(OUT + "bang_ket_qua_hoi_quy.csv", index=False, encoding="utf-8-sig")

    title("3–4. KẾT QUẢ TRÊN TẬP KIỂM TRA")
    print(table.round(5).to_string(index=False))
    print(f"\nAlpha chọn bằng 5-fold CV trên tập huấn luyện: Ridge = {a_ridge}, Lasso = {a_lasso}")

    # hệ số tập trung vào mô hình tuyến tính và Lasso được CV chọn
    ols = models[("Tuyến tính thường", None)][-1]
    las = models[("Lasso", a_lasso)][-1]
    coefs = pd.DataFrame({"dac_trung": features, "OLS": ols.coef_, f"Lasso_alpha={a_lasso}": las.coef_})
    coefs["|OLS|"] = coefs["OLS"].abs()
    coefs = coefs.sort_values("|OLS|", ascending=False).drop(columns="|OLS|").round(4)
    coefs.to_csv(OUT + "he_so_mo_hinh.csv", index=False, encoding="utf-8-sig")
    title("HỆ SỐ (sau chuẩn hoá) – 8 đặc trưng ảnh hưởng nhất theo OLS")
    print(coefs.head(8).to_string(index=False))

    # biểu đồ: OLS, Ridge và Lasso được CV chọn
    chosen = [("Tuyến tính thường", None), ("Ridge", a_ridge), ("Lasso", a_lasso)]
    labels = ["Tuyến tính thường", f"Ridge (alpha = {a_ridge})", f"Lasso (alpha = {a_lasso})"]
    plot_pred_vs_true(y_test, [preds[k] for k in chosen], labels)
    plot_residuals(y_test, [preds[k] for k in chosen], labels)
    plot_alpha_curves(table)

    title("SỐ LIỆU PHỤ CHO PHẦN NHẬN XÉT")
    ols_res = y_test - preds[chosen[0]]
    print(f"std(y_test) = {y_test.std():.4f}; RMSE OLS = {np.sqrt((ols_res ** 2).mean()):.4f}")
    print(f"Chênh R2 Ridge(CV) − OLS = {table.R2[(table.mo_hinh=='Ridge') & (table.alpha==a_ridge)].iloc[0] - table.R2[table.mo_hinh=='Tuyến tính thường'].iloc[0]:.6f}")
    print(f"Chênh R2 Lasso(CV) − OLS = {table.R2[(table.mo_hinh=='Lasso') & (table.alpha==a_lasso)].iloc[0] - table.R2[table.mo_hinh=='Tuyến tính thường'].iloc[0]:.6f}")


if __name__ == "__main__":
    main()
