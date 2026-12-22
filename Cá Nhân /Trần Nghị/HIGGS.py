"""
Đề D63 (UCI HIGGS)

Bao gồm:
    - Phần A: Chuẩn bị dữ liệu, kiểm kê chất lượng, phát hiện ngoại lai (3 cách),
              xử lý dữ liệu (bỏ trùng, điền khuyết trung vị, giữ ngoại lai), 6 biểu đồ.
    - Phần B: Hồi quy (biến mục tiêu `m_bb`) với OLS, Ridge, Lasso (kèm CV chọn alpha),
              đánh giá MSE/RMSE/MAE/R2 và 3 biểu đồ.
    - Phần C: Phân lớp (biến mục tiêu `nhan`) với 3 họ thuật toán (Logistic Regression,
              Random Forest, KNN), Stratified 5-Fold CV, đánh giá tập kiểm tra và 3 biểu đồ.

Chạy:
    python3 HIGGS.py        # chạy cả A, B và C
"""
import itertools
import os
import sys

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LassoCV, LinearRegression, LogisticRegression, Ridge, RidgeCV
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# Cấu hình dùng chung
# ----------------------------------------------------------------------------
DATA_DIR = "../Cá Nhân/models/"     # thư mục chứa file dữ liệu
OUT = "../Cá Nhân/results/"         # thư mục chứa kết quả (bảng, dữ liệu sạch, hình)
INPUT = DATA_DIR + "BTCN_2033210424.csv"

LABEL = "nhan"                      # nhãn phân lớp (Phần C) và loại khỏi Phần A, B
TARGET_REG = "m_bb"                 # biến mục tiêu hồi quy (Phần B)
HIGH_LEVEL = ["m_jj", "m_jjj", "m_lv", "m_bb", "m_wbb", "m_wwbb"]

# Tham số Phần A
IQR_K = 1.5      # hệ số của quy tắc IQR
Z_LIMIT = 3      # ngưỡng |z|
MZ_LIMIT = 3.5   # ngưỡng |z hiệu chỉnh| (Iglewicz & Hoaglin)
SEED_A = 0
COLORS = {0: "#4c72b0", 1: "#dd8452"}
NAMES = {0: "Nền (0)", 1: "Tín hiệu Higgs (1)"}

# Tham số Phần B & C
SEED = 424                          # bốn chữ số cuối MSSV; thầy có thể đổi mã khác
TEST_SIZE = 0.2
RIDGE_ALPHAS = [0.01, 1, 10, 100, 1000]
LASSO_ALPHAS = [0.0001, 0.001, 0.01, 0.1, 1]
N_FOLDS = 5
MAIN_METRIC = "f1"                  # độ đo chính: F1 của lớp tín hiệu (nhan = 1)
SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}

# Đảm bảo in tiếng Việt không lỗi trên Windows (khi chuyển hướng đầu ra ra file)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


# ----------------------------------------------------------------------------
# Hàm tiện ích dùng chung
# ----------------------------------------------------------------------------
def title(text):
    print(f"\n{'=' * 78}\n{text}\n{'=' * 78}")


def save_fig(fig, name):
    fig.tight_layout()
    fig.savefig(OUT + name, dpi=130)
    plt.close(fig)


def make_reg_pipeline(estimator):
    """Điền khuyết -> chuẩn hoá -> mô hình; mọi bước khớp CHỈ trên tập huấn luyện."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), estimator)


def make_clf_models():
    """Ba thuật toán phân lớp khác họ; điền khuyết + chuẩn hoá nằm trong pipeline."""
    def pipe(est):
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est)

    return {
        "Hồi quy logistic": pipe(LogisticRegression(max_iter=5000, random_state=SEED)),
        "Rừng ngẫu nhiên": pipe(RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)),
        "k láng giềng (k=15)": pipe(KNeighborsClassifier(n_neighbors=15)),
    }


# ============================================================================
# PHẦN A – CHUẨN BỊ DỮ LIỆU VÀ KHÁM PHÁ
# ============================================================================
def load_raw(path):
    df = pd.read_csv(path)
    features = [c for c in df.columns if c != LABEL]
    title("PHẦN A | 1. ĐỌC DỮ LIỆU")
    print(f"Số hàng, số cột: {df.shape}")
    print(df.dtypes.value_counts().to_string())
    return df, features


def quality_table(df):
    """Bảng kiểm kê: mỗi dòng một cột dữ liệu."""
    title("PHẦN A | 2. BẢNG KIỂM KÊ CHẤT LƯỢNG (dữ liệu gốc)")
    table = pd.DataFrame({
        "kieu": df.dtypes.astype(str),
        "so_o_khuyet": df.isna().sum(),
        "ti_le_khuyet_%": (df.isna().mean() * 100).round(2),
        "so_gia_tri_khac_nhau": df.nunique(),
        "min": df.min(),
        "max": df.max(),
        "mean": df.mean(),
        "median": df.median(),
        "std": df.std(),
    }).round(4)
    table.to_csv(OUT + "bang_kiem_ke.csv", encoding="utf-8-sig")
    print(table.to_string())
    print(f"\nBản ghi trùng lặp hoàn toàn : {df.duplicated().sum()}")
    print(f"Số hàng có ít nhất 1 ô khuyết: {df.isna().any(axis=1).sum()}")
    return table


def modified_z(s):
    """Z hiệu chỉnh = 0,6745 * (x - trung vị) / MAD.
    Nếu MAD = 0 (hơn nửa số giá trị trùng trung vị, như các cột b-tag) thì dùng
    độ lệch tuyệt đối trung bình: (x - trung vị) / (1,253314 * meanAD)."""
    med = s.median()
    dev = (s - med).abs()
    mad = dev.median()
    if mad > 0:
        return 0.6745 * (s - med) / mad, mad
    return (s - med) / (1.253314 * dev.mean()), mad


def outlier_masks(s):
    """Trả về (mặt nạ IQR, mặt nạ z, mặt nạ z hiệu chỉnh, MAD) cho một cột đã bỏ khuyết."""
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    by_iqr = (s < q1 - IQR_K * iqr) | (s > q3 + IQR_K * iqr)
    by_z = ((s - s.mean()) / s.std()).abs() > Z_LIMIT
    mz, mad = modified_z(s)
    by_mz = mz.abs() > MZ_LIMIT
    return by_iqr, by_z, by_mz, mad


def detect_outliers(df, features):
    title("PHẦN A | 3. NGOẠI LAI (sau khi bỏ trùng, chưa điền khuyết)")
    rows = []
    for col in features:
        s = df[col].dropna()
        by_iqr, by_z, by_mz, mad = outlier_masks(s)
        rows.append([
            col, int(by_iqr.sum()), int(by_z.sum()), int(by_mz.sum()),
            int((by_iqr & by_z).sum()), int((by_iqr & by_z & by_mz).sum()),
            round(mad, 4), round(s.skew(), 2),
        ])
    result = pd.DataFrame(
        rows,
        columns=[
            "cot", "IQR_1.5", "z_gt_3", "z_hieu_chinh_gt_3.5",
            "IQR_va_z", "ca_ba", "MAD", "do_lech_skew",
        ],
    )
    result.to_csv(OUT + "bang_ngoai_lai.csv", index=False, encoding="utf-8-sig")
    print(result.to_string(index=False))
    cols = ["IQR_1.5", "z_gt_3", "z_hieu_chinh_gt_3.5", "IQR_va_z", "ca_ba"]
    print(f"\nTổng theo cột: {result[cols].sum().to_dict()}")
    print(f"Số cột có MAD = 0 (dùng meanAD thay thế): {(result['MAD'] == 0).sum()}")
    return result


def clean_data(df):
    """Bỏ trùng -> điền khuyết bằng trung vị -> giữ nguyên ngoại lai."""
    title("PHẦN A | 4. XỬ LÝ")
    deduped = df.drop_duplicates().reset_index(drop=True)
    clean = deduped.copy()
    for col in clean.columns[clean.isna().any()]:
        median = clean[col].median()
        clean[col] = clean[col].fillna(median)
        print(f"Điền {col} bằng trung vị = {median:.4f}")
    assert clean.isna().sum().sum() == 0
    clean.to_csv(OUT + "du_lieu_sach.csv", index=False)
    print(f"Số hàng còn lại: {len(clean)}")
    return deduped, clean


def plot_class_balance(clean):
    counts = clean[LABEL].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([NAMES[k] for k in counts.index], counts.values,
           color=[COLORS[k] for k in counts.index])
    for x, y in enumerate(counts.values):
        ax.text(x, y + 15, f"{y} ({y / len(clean):.1%})", ha="center")
    ax.set(xlabel="Lớp (nhan)", ylabel="Số bản ghi (bản ghi)", title="Phân bố hai lớp")
    save_fig(fig, "h1_phan_bo_lop.png")
    return counts.to_dict()


def plot_histogram(clean):
    s = clean["lepton_pT"]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.hist(s, bins=50, color="#55a868", edgecolor="w")
    ax.set(xlabel="lepton_pT (đã chuẩn hoá, không đơn vị)",
           ylabel="Số bản ghi (bản ghi)", title="Phân phối lepton_pT")
    save_fig(fig, "h2_hist_lepton_pT.png")
    return dict(skew=round(s.skew(), 2), median=round(s.median(), 3), max=round(s.max(), 3))


def plot_boxplot(clean):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    pos = np.arange(len(HIGH_LEVEL))
    for k, offset in [(0, -0.18), (1, 0.18)]:
        data = [clean.loc[clean[LABEL] == k, c] for c in HIGH_LEVEL]
        box = ax.boxplot(data, positions=pos + offset, widths=0.3,
                         patch_artist=True, showfliers=False)
        for patch in box["boxes"]:
            patch.set_facecolor(COLORS[k])
    ax.set_xticks(pos)
    ax.set_xticklabels(HIGH_LEVEL)
    ax.set(xlabel="Đặc trưng khối lượng bất biến (đã chuẩn hoá, không đơn vị)",
           ylabel="Giá trị (không đơn vị)",
           title="Hộp 6 đặc trưng bậc cao theo lớp (xanh: nền, cam: tín hiệu; ẩn điểm ngoại lai)")
    save_fig(fig, "h3_box_dac_trung_bac_cao.png")
    return clean.groupby(LABEL)[HIGH_LEVEL].median().round(3).T


def plot_scatter(clean):
    sample = clean.sample(1500, random_state=SEED_A)
    r = clean["m_wbb"].corr(clean["m_wwbb"])
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for k in (0, 1):
        part = sample[sample[LABEL] == k]
        ax.scatter(part["m_wbb"], part["m_wwbb"], s=8, alpha=0.5,
                   c=COLORS[k], label=NAMES[k])
    ax.set(xlabel="m_wbb (không đơn vị)", ylabel="m_wwbb (không đơn vị)",
           title=f"m_wbb và m_wwbb (r = {r:.2f}, mẫu 1500 điểm)")
    ax.legend()
    save_fig(fig, "h4_scatter_wbb_wwbb.png")
    return round(r, 3)


def plot_heatmap(clean, features):
    corr = clean[features].corr()
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(features)))
    ax.set_yticks(range(len(features)))
    ax.set_xticklabels(features, rotation=90, fontsize=7)
    ax.set_yticklabels(features, fontsize=7)
    ax.grid(False)
    fig.colorbar(im, label="Hệ số tương quan Pearson (không đơn vị)")
    ax.set(xlabel="Đặc trưng", ylabel="Đặc trưng", title="Ma trận tương quan 27 đặc trưng")
    save_fig(fig, "h5_heatmap_tuong_quan.png")
    pairs = {(a, b): abs(corr.loc[a, b]) for a, b in itertools.combinations(features, 2)}
    top = sorted(pairs.items(), key=lambda kv: -kv[1])[:3]
    return {k: round(v, 3) for k, v in top}, sum(v > 0.5 for v in pairs.values()), len(pairs)


def plot_outlier_counts(outliers):
    fig, ax = plt.subplots(figsize=(12, 4.8))
    x = np.arange(len(outliers))
    bars = [
        ("IQR_1.5", "IQR 1,5×", "#8172b2"),
        ("z_gt_3", "|z| > 3", "#c44e52"),
        ("z_hieu_chinh_gt_3.5", "|z hiệu chỉnh| > 3,5", "#55a868"),
    ]
    for i, (col, label, color) in enumerate(bars):
        ax.bar(x + (i - 1) * 0.27, outliers[col], 0.27, label=label, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(outliers["cot"], rotation=90, fontsize=8)
    ax.set(xlabel="Cột đặc trưng", ylabel="Số ngoại lai (bản ghi)",
           title="Số ngoại lai theo ba phương pháp")
    ax.legend()
    save_fig(fig, "h6_ngoai_lai.png")


def run_part_a(df_raw, features):
    quality_table(df_raw)
    deduped, clean = clean_data(df_raw)
    outliers = detect_outliers(deduped, features)

    plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})
    title("PHẦN A | 5. BIỂU ĐỒ – số liệu để viết nhận xét")
    print("H1 số bản ghi mỗi lớp :", plot_class_balance(clean))
    print("H2 lepton_pT          :", plot_histogram(clean))
    print("H3 trung vị theo lớp  :\n", plot_boxplot(clean).to_string())
    print("H4 hệ số tương quan r :", plot_scatter(clean))
    top, n_high, n_pairs = plot_heatmap(clean, features)
    print(f"H5 cặp |r| lớn nhất   : {top}; số cặp |r|>0,5: {n_high}/{n_pairs}")
    plot_outlier_counts(outliers)
    print("H6 xem bảng ngoại lai ở mục 3")
    return deduped


# ============================================================================
# PHẦN B – HỒI QUY (biến mục tiêu: m_bb)
# ============================================================================
def evaluate_reg(model, X_test, y_test):
    pred = model.predict(X_test)
    mse = mean_squared_error(y_test, pred)
    return dict(
        MSE=mse,
        RMSE=np.sqrt(mse),
        MAE=mean_absolute_error(y_test, pred),
        R2=r2_score(y_test, pred),
    ), pred


def plot_pred_vs_true(y_test, preds, labels):
    fig, axes = plt.subplots(1, len(preds), figsize=(5.2 * len(preds), 4.8), sharex=True, sharey=True)
    lim = [min(y_test.min(), *(p.min() for p in preds)), max(y_test.max(), *(p.max() for p in preds))]
    for ax, pred, label in zip(axes, preds, labels):
        ax.scatter(y_test, pred, s=8, alpha=0.5, color="#4c72b0")
        ax.plot(lim, lim, "r--", lw=1, label="Dự đoán = thật")
        ax.set(xlabel="m_bb thật (không đơn vị)", title=label)
        ax.legend()
    axes[0].set_ylabel("m_bb dự đoán (không đơn vị)")
    save_fig(fig, "b1_du_doan_theo_that.png")


def plot_residuals(y_test, preds, labels):
    fig, axes = plt.subplots(2, len(preds), figsize=(5.2 * len(preds), 8))
    for j, (pred, label) in enumerate(zip(preds, labels)):
        res = y_test - pred
        axes[0, j].scatter(pred, res, s=8, alpha=0.5, color="#dd8452")
        axes[0, j].axhline(0, color="r", ls="--", lw=1)
        axes[0, j].set(xlabel="m_bb dự đoán (không đơn vị)",
                       ylabel="Phần dư = thật − dự đoán (không đơn vị)",
                       title=label)
        axes[1, j].hist(res, bins=40, color="#55a868", edgecolor="w")
        axes[1, j].set(xlabel="Phần dư (không đơn vị)", ylabel="Số bản ghi (bản ghi)",
                       title=f"Phân phối phần dư (trung bình {res.mean():.3f})")
    save_fig(fig, "b2_phan_du.png")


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
    save_fig(fig, "b3_r2_theo_alpha.png")


def run_part_b(deduped):
    features = [c for c in deduped.columns if c not in (TARGET_REG, LABEL)]
    X, y = deduped[features], deduped[TARGET_REG]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED
    )

    title("PHẦN B | 1–2. DỮ LIỆU VÀ CHIA TẬP 80/20")
    print(f"Biến mục tiêu: {TARGET_REG}; số biến độc lập: {len(features)} (đã loại '{LABEL}' và '{TARGET_REG}')")
    print(f"random_state = {SEED}; huấn luyện: {len(X_train)}; kiểm tra: {len(X_test)}")
    print(f"Ô khuyết trong tập huấn luyện: {int(X_train.isna().sum().sum())}; kiểm tra: {int(X_test.isna().sum().sum())}")

    specs = [("Tuyến tính thường", None, LinearRegression())]
    specs += [("Ridge", a, Ridge(alpha=a)) for a in RIDGE_ALPHAS]
    specs += [("Lasso", a, Lasso(alpha=a, max_iter=100000)) for a in LASSO_ALPHAS]
    rows, models_reg, preds = [], {}, {}
    for name, alpha, est in specs:
        model = make_reg_pipeline(est).fit(X_train, y_train)
        metrics, pred = evaluate_reg(model, X_test, y_test)
        coef = model[-1].coef_
        rows.append(dict(mo_hinh=name, alpha=alpha, **metrics,
                         so_he_so_bang_0=int((np.abs(coef) < 1e-12).sum())))
        models_reg[(name, alpha)], preds[(name, alpha)] = model, pred
    table = pd.DataFrame(rows)

    # Chọn alpha bằng 5-fold CV TRÊN TẬP HUẤN LUYỆN
    ridge_cv = make_reg_pipeline(RidgeCV(alphas=RIDGE_ALPHAS, cv=5)).fit(X_train, y_train)
    lasso_cv = make_reg_pipeline(LassoCV(alphas=LASSO_ALPHAS, cv=5, max_iter=100000)).fit(X_train, y_train)
    a_ridge, a_lasso = ridge_cv[-1].alpha_, lasso_cv[-1].alpha_

    table["chon_boi_CV_train"] = [
        (r.mo_hinh == "Ridge" and r.alpha == a_ridge) or (r.mo_hinh == "Lasso" and r.alpha == a_lasso)
        for r in table.itertuples()
    ]
    table.round(6).to_csv(OUT + "bang_ket_qua_hoi_quy.csv", index=False, encoding="utf-8-sig")

    title("PHẦN B | 3–4. KẾT QUẢ TRÊN TẬP KIỂM TRA")
    print(table.round(5).to_string(index=False))
    print(f"\nAlpha chọn bằng 5-fold CV trên tập huấn luyện: Ridge = {a_ridge}, Lasso = {a_lasso}")

    ols = models_reg[("Tuyến tính thường", None)][-1]
    las = models_reg[("Lasso", a_lasso)][-1]
    coefs = pd.DataFrame({"dac_trung": features, "OLS": ols.coef_, f"Lasso_alpha={a_lasso}": las.coef_})
    coefs["|OLS|"] = coefs["OLS"].abs()
    coefs = coefs.sort_values("|OLS|", ascending=False).drop(columns="|OLS|").round(4)
    coefs.to_csv(OUT + "he_so_mo_hinh.csv", index=False, encoding="utf-8-sig")
    title("PHẦN B | HỆ SỐ (sau chuẩn hoá) – 8 đặc trưng ảnh hưởng nhất theo OLS")
    print(coefs.head(8).to_string(index=False))

    chosen = [("Tuyến tính thường", None), ("Ridge", a_ridge), ("Lasso", a_lasso)]
    labels = ["Tuyến tính thường", f"Ridge (alpha = {a_ridge})", f"Lasso (alpha = {a_lasso})"]
    plot_pred_vs_true(y_test, [preds[k] for k in chosen], labels)
    plot_residuals(y_test, [preds[k] for k in chosen], labels)
    plot_alpha_curves(table)

    title("PHẦN B | SỐ LIỆU PHỤ CHO PHẦN NHẬN XÉT")
    ols_res = y_test - preds[chosen[0]]
    print(f"std(y_test) = {y_test.std():.4f}; RMSE OLS = {np.sqrt((ols_res ** 2).mean()):.4f}")
    print(f"Chênh R2 Ridge(CV) − OLS = {table.R2[(table.mo_hinh == 'Ridge') & (table.alpha == a_ridge)].iloc[0] - table.R2[table.mo_hinh == 'Tuyến tính thường'].iloc[0]:.6f}")
    print(f"Chênh R2 Lasso(CV) − OLS = {table.R2[(table.mo_hinh == 'Lasso') & (table.alpha == a_lasso)].iloc[0] - table.R2[table.mo_hinh == 'Tuyến tính thường'].iloc[0]:.6f}")


# ============================================================================
# PHẦN C – PHÂN LỚP (biến mục tiêu: nhan)
# ============================================================================
def plot_confusion(cms):
    fig, axes = plt.subplots(1, len(cms), figsize=(4.8 * len(cms), 4.4))
    for ax, (name, cm) in zip(axes, cms.items()):
        ConfusionMatrixDisplay(cm, display_labels=["Nền (0)", "Tín hiệu (1)"]).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d"
        )
        ax.set(title=name, xlabel="Lớp dự đoán", ylabel="Lớp thật")
        ax.grid(False)
    save_fig(fig, "c1_ma_tran_nham_lan.png")


def plot_roc(y_test, probas):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        ax.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(y_test, p):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Đoán ngẫu nhiên")
    ax.set(xlabel="Tỉ lệ dương giả (không đơn vị)", ylabel="Tỉ lệ dương thật (không đơn vị)",
           title="Đường cong ROC trên tập kiểm tra")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    save_fig(fig, "c2_roc.png")


def plot_cv(table):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(table))
    for i, (m, label) in enumerate([("accuracy", "Accuracy"), ("f1", "F1"), ("roc_auc", "ROC AUC")]):
        ax.bar(x + (i - 1) * 0.27, table[f"{m}_tb"], 0.27, yerr=table[f"{m}_std"], capsize=3, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(table["thuat_toan"])
    ax.set(xlabel="Thuật toán", ylabel="Giá trị (không đơn vị)",
           title=f"Kiểm định chéo {N_FOLDS} phần: trung bình ± độ lệch chuẩn", ylim=(0.4, 0.8))
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    save_fig(fig, "c3_cv.png")


def run_part_c(deduped):
    features = [c for c in deduped.columns if c != LABEL]
    X, y = deduped[features], deduped[LABEL]

    title("PHẦN C | 1. TỈ LỆ CÁC LỚP")
    counts = y.value_counts().sort_index()
    for k, v in counts.items():
        print(f"Lớp {k}: {v} bản ghi ({v / len(y):.2%})")
    print(f"Tỉ lệ lớp lớn / lớp nhỏ = {counts.max() / counts.min():.3f}")
    print(f"Độ chính xác của mô hình luôn đoán lớp đa số (cơ sở so sánh) = {counts.max() / len(y):.2%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )
    title("PHẦN C | 2. CHIA TẬP 80/20 PHÂN TẦNG")
    print(f"random_state = {SEED}; số đặc trưng = {len(features)}")
    print(f"Huấn luyện: {len(X_train)} (lớp 1: {y_train.mean():.2%}); kiểm tra: {len(X_test)} (lớp 1: {y_test.mean():.2%})")

    # 4. Kiểm định chéo phân tầng 5 phần
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    cv_rows = []
    for name, model in make_clf_models().items():
        res = cross_validate(model, X_train, y_train, cv=cv, scoring=SCORING)
        row = {"thuat_toan": name}
        for m in SCORING:
            scores = res[f"test_{m}"]
            row[f"{m}_tb"], row[f"{m}_std"] = scores.mean(), scores.std(ddof=1)
        cv_rows.append(row)
    cv_table = pd.DataFrame(cv_rows)
    cv_table.round(4).to_csv(OUT + "bang_cv_phan_lop.csv", index=False, encoding="utf-8-sig")
    title(f"PHẦN C | 4. KIỂM ĐỊNH CHÉO PHÂN TẦNG {N_FOLDS} PHẦN (trên tập huấn luyện): TB ± ĐLC")
    show = pd.DataFrame({"thuat_toan": cv_table["thuat_toan"]})
    for m in SCORING:
        show[m] = [f"{a:.4f} ± {b:.4f}" for a, b in zip(cv_table[f"{m}_tb"], cv_table[f"{m}_std"])]
    print(show.to_string(index=False))

    # 5. Đánh giá trên tập kiểm tra
    test_rows, fitted, probas, cms = [], {}, {}, {}
    for name, model in make_clf_models().items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        cms[name] = confusion_matrix(y_test, pred)
        test_rows.append({
            "thuat_toan": name,
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred),
            "roc_auc": roc_auc_score(y_test, proba),
        })
        fitted[name], probas[name] = model, proba
    test_table = pd.DataFrame(test_rows)
    test_table.round(4).to_csv(OUT + "bang_test_phan_lop.csv", index=False, encoding="utf-8-sig")
    title("PHẦN C | 5. KẾT QUẢ TRÊN TẬP KIỂM TRA")
    print(test_table.round(4).to_string(index=False))
    for name, cm in cms.items():
        tn, fp, fn, tp = cm.ravel()
        print(f"\nMa trận nhầm lẫn – {name}  (hàng: thật, cột: dự đoán)")
        print(f"            dự đoán 0   dự đoán 1\n  thật 0    {tn:8d}   {fp:8d}\n  thật 1    {fn:8d}   {tp:8d}")

    plot_confusion(cms)
    plot_roc(y_test, probas)
    plot_cv(cv_table)

    title("PHẦN C | ĐỘ QUAN TRỌNG ĐẶC TRƯNG – rừng ngẫu nhiên (top 6)")
    rf = fitted["Rừng ngẫu nhiên"][-1]
    imp = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=False)
    print(imp.head(6).round(4).to_string())
    imp.round(4).to_csv(OUT + "do_quan_trong_dac_trung.csv", header=["importance"], encoding="utf-8-sig")


# ============================================================================
def main():
    os.makedirs(OUT, exist_ok=True)
    df_raw, features = load_raw(INPUT)
    deduped = run_part_a(df_raw, features)
    run_part_b(deduped)
    run_part_c(deduped)
    print(f"\nHoàn tất! Toàn bộ bảng (.csv) và biểu đồ (.png) đã lưu tại: {OUT}")


if __name__ == "__main__":
    main()
