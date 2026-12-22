# -*- coding: utf-8 -*-
"""
BÀI TẬP CÁ NHÂN HỌC PHẦN HỌC MÁY - LỚP 15DHTH07 (HK1 2026-2027)
Sinh viên : Lại Minh Quân
MSSV      : 2001240387
Bộ dữ liệu: D46 (baseball) - File gốc: BTCN_2001240387.csv
Biến mục tiêu hồi quy (Phần B): Number_seasons
Biến mục tiêu phân lớp (Phần C): nhan
Hạt giống ngẫu nhiên: RANDOM_STATE = 387 (4 chữ số cuối MSSV: 0387)
"""

import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    confusion_matrix, ConfusionMatrixDisplay,
    f1_score, accuracy_score
)

# 1. Cố định hạt giống ngẫu nhiên theo 4 chữ số cuối MSSV (0387 -> 387)
RANDOM_STATE = 387
np.random.seed(RANDOM_STATE)

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_style("whitegrid")

os.makedirs("outputs_2001240387", exist_ok=True)

# ==============================================================================
# PHẦN A: CHUẨN BỊ DỮ LIỆU VÀ KHÁM PHÁ (EDA)
# ==============================================================================
df_raw = pd.read_csv("BTCN_2001240387.csv")
print("=" * 70)
print("PHẦN A: KHÁM PHÁ VÀ KIỂM KÊ CHẤT LƯỢNG DỮ LIỆU")
print("=" * 70)
print(f"Kích thước dữ liệu gốc: {df_raw.shape[0]} hàng x {df_raw.shape[1]} cột")
print("\nKiểu dữ liệu từng cột:")
print(df_raw.dtypes)

numeric_cols = df_raw.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df_raw.select_dtypes(exclude=[np.number]).columns.tolist()

print("\n--- BẢNG KIỂM KÊ CHẤT LƯỢNG DỮ LIỆU ---")
audit_rows = []
for col in df_raw.columns:
    s = df_raw[col]
    n_miss = int(s.isnull().sum())
    pct_miss = round(n_miss / len(df_raw) * 100, 2)
    n_unique = int(s.nunique(dropna=True))
    if col in numeric_cols:
        audit_rows.append({
            "Cột": col, "Kiểu": str(s.dtype), "Khuyết": n_miss, "Tỉ lệ (%)": pct_miss,
            "Khác nhau": n_unique, "Min": round(s.min(), 4), "Max": round(s.max(), 4),
            "Mean": round(s.mean(), 4), "Median": round(s.median(), 4), "Std": round(s.std(), 4)
        })
    else:
        audit_rows.append({
            "Cột": col, "Kiểu": str(s.dtype), "Khuyết": n_miss, "Tỉ lệ (%)": pct_miss,
            "Khác nhau": n_unique, "Min": "-", "Max": "-", "Mean": "-", "Median": "-", "Std": "-"
        })
print(pd.DataFrame(audit_rows).to_string(index=False))

n_dup = int(df_raw.duplicated().sum())
print(f"\nTổng số bản ghi trùng lặp hoàn toàn: {n_dup}")

print("\n--- PHÁT HIỆN NGOẠI LAI (1.5 x IQR vs Z-score |z| > 3) ---")
for col in numeric_cols:
    if col == "nhan":
        continue
    s = df_raw[col].dropna()
    Q1, Q3 = s.quantile(0.25), s.quantile(0.75)
    IQR = Q3 - Q1
    n_iqr = int(((s < Q1 - 1.5 * IQR) | (s > Q3 + 1.5 * IQR)).sum())
    z = (s - s.mean()) / s.std()
    n_z = int((z.abs() > 3).sum())
    print(f"  {col:16s} | IQR: {n_iqr:3d} | Z-score: {n_z:3d} | Giống nhau: {'Có' if n_iqr == n_z else 'Không'}")

# Tiền xử lý: xoá bản ghi trùng lặp, điền khuyết, xử lý giá trị nhiễu phi lý
df = df_raw.drop_duplicates().copy().reset_index(drop=True)
num_features_reg = [c for c in numeric_cols if c not in ["nhan", "Number_seasons"]]
for c in num_features_reg:
    if df[c].isnull().sum() > 0:
        df[c] = df[c].fillna(df[c].median())
for c in cat_cols:
    if df[c].isnull().sum() > 0:
        df[c] = df[c].fillna(df[c].mode()[0])

# Xử lý giá trị phi lý (RBIs > 2300 và Slugging_pct > 1.0) bằng trung vị của tập hợp lệ
rbi_med = df.loc[df["RBIs"] <= 2300, "RBIs"].median()
slg_med = df.loc[df["Slugging_pct"] <= 1.0, "Slugging_pct"].median()
df.loc[df["RBIs"] > 2300, "RBIs"] = rbi_med
df.loc[df["Slugging_pct"] > 1.0, "Slugging_pct"] = slg_med
print(f"\nSố hàng còn lại sau khi xử lý: {df.shape[0]} hàng, số ô khuyết còn lại: {int(df.isnull().sum().sum())}")

# Vẽ 4 biểu đồ EDA + 1 biểu đồ phân bố nhãn
fig, ax = plt.subplots(figsize=(7.5, 4.2))
sns.histplot(df["Number_seasons"], bins=17, kde=True, color="#1B365D", edgecolor="white", ax=ax)
ax.set_title("Phân bố số mùa thi đấu (Number_seasons)")
ax.set_xlabel("Số mùa thi đấu (mùa)")
ax.set_ylabel("Số lượng cầu thủ (người)")
plt.tight_layout()
plt.savefig("outputs_2001240387/chart1_histogram_seasons.png", dpi=180)
plt.close()

fig, ax = plt.subplots(figsize=(8.0, 4.5))
order_pos = df.groupby("Position")["Batting_average"].median().sort_values(ascending=False).index
sns.boxplot(data=df, x="Position", y="Batting_average", order=order_pos, palette="Blues_r", ax=ax)
ax.set_title("Phân bố tỉ lệ đánh trúng (Batting_average) theo vị trí thi đấu")
ax.set_xlabel("Vị trí thi đấu (Position)")
ax.set_ylabel("Tỉ lệ đánh trúng (tỉ lệ 0–1)")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("outputs_2001240387/chart2_boxplot_ba_position.png", dpi=180)
plt.close()

fig, ax = plt.subplots(figsize=(7.5, 4.5))
for lbl, color, name in [(0, "#64748B", "Lớp 0"), (1, "#D97706", "Lớp 1"), (2, "#0284C7", "Lớp 2")]:
    sub = df[df["nhan"] == lbl]
    ax.scatter(sub["Games_played"], sub["Number_seasons"], alpha=0.6, s=26, color=color, label=name)
ax.set_title("Mối quan hệ giữa số trận thi đấu và số mùa thi đấu")
ax.set_xlabel("Số trận thi đấu (trận)")
ax.set_ylabel("Số mùa thi đấu (mùa)")
ax.legend(title="Nhãn (nhan)")
plt.tight_layout()
plt.savefig("outputs_2001240387/chart3_scatter_games_seasons.png", dpi=180)
plt.close()

fig, ax = plt.subplots(figsize=(9.5, 7.2))
corr_clean = df[numeric_cols].drop(columns=["nhan"]).corr()
mask = np.triu(np.ones_like(corr_clean, dtype=bool))
sns.heatmap(corr_clean, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
            center=0, square=True, linewidths=0.5, annot_kws={"size": 7.5}, ax=ax)
ax.set_title("Ma trận tương quan Pearson giữa các đặc trưng số")
plt.tight_layout()
plt.savefig("outputs_2001240387/chart4_heatmap_corr.png", dpi=180)
plt.close()

fig, ax = plt.subplots(figsize=(6.8, 4.0))
vc = df["nhan"].value_counts().sort_index()
bars = ax.bar([f"Lớp {k}" for k in vc.index], vc.values, color=["#1B365D", "#D97706", "#0284C7"], width=0.55)
for b in bars:
    h = b.get_height()
    ax.text(b.get_x() + b.get_width() / 2, h + 18, f"{int(h)} ({h/len(df)*100:.1f}%)", ha="center", va="bottom")
ax.set_title("Phân bố số lượng mẫu theo từng lớp (nhan)")
ax.set_xlabel("Lớp mục tiêu (nhan)")
ax.set_ylabel("Số lượng cầu thủ (người)")
plt.tight_layout()
plt.savefig("outputs_2001240387/chart5_bar_nhan.png", dpi=180)
plt.close()

# ==============================================================================
# PHẦN B: HỒI QUY (Biến mục tiêu: Number_seasons, loại bỏ cột nhan)
# ==============================================================================
print("\n" + "=" * 70)
print("PHẦN B: MÔ HÌNH HỒI QUY (TARGET: Number_seasons)")
print("=" * 70)

X_reg = df.drop(columns=["Number_seasons", "nhan"])
y_reg = df["Number_seasons"]
X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=RANDOM_STATE
)

preprocessor_reg = ColumnTransformer([
    ("num", StandardScaler(), num_features_reg),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
])

reg_models = {
    "LinearRegression": LinearRegression(),
    "Ridge (alpha=0.1)": Ridge(alpha=0.1, random_state=RANDOM_STATE),
    "Ridge (alpha=1.0)": Ridge(alpha=1.0, random_state=RANDOM_STATE),
    "Ridge (alpha=10.0)": Ridge(alpha=10.0, random_state=RANDOM_STATE),
    "Ridge (alpha=100.0)": Ridge(alpha=100.0, random_state=RANDOM_STATE),
    "Lasso (alpha=0.01)": Lasso(alpha=0.01, max_iter=10000, random_state=RANDOM_STATE),
    "Lasso (alpha=0.1)": Lasso(alpha=0.1, max_iter=10000, random_state=RANDOM_STATE),
    "Lasso (alpha=0.5)": Lasso(alpha=0.5, max_iter=10000, random_state=RANDOM_STATE),
    "Lasso (alpha=1.0)": Lasso(alpha=1.0, max_iter=10000, random_state=RANDOM_STATE),
}

reg_results = []
best_reg_name, best_reg_r2, best_reg_pred = None, -1e9, None
for name, model in reg_models.items():
    pipe = Pipeline([("prep", preprocessor_reg), ("model", model)])
    t0 = time.perf_counter()
    pipe.fit(X_reg_train, y_reg_train)
    train_time = time.perf_counter() - t0
    y_pred = pipe.predict(X_reg_test)
    mse = mean_squared_error(y_reg_test, y_pred)
    rmse = float(np.sqrt(mse))
    mae = mean_absolute_error(y_reg_test, y_pred)
    r2 = r2_score(y_reg_test, y_pred)
    cv_r2 = cross_val_score(pipe, X_reg_train, y_reg_train, cv=5, scoring="r2")
    reg_results.append({
        "Model": name, "MSE": round(mse, 4), "RMSE": round(rmse, 4), "MAE": round(mae, 4),
        "R2": round(r2, 4), "CV_R2_mean": round(cv_r2.mean(), 4), "CV_R2_std": round(cv_r2.std(), 4),
        "Train_time_s": round(train_time, 4)
    })
    if r2 > best_reg_r2:
        best_reg_r2, best_reg_name, best_reg_pred = r2, name, y_pred

print(pd.DataFrame(reg_results).to_string(index=False))

residuals = y_reg_test - best_reg_pred
fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.5))
axes[0].scatter(y_reg_test, best_reg_pred, alpha=0.6, color="#1B365D", edgecolors="white", s=35)
mn, mx = min(y_reg_test.min(), best_reg_pred.min()), max(y_reg_test.max(), best_reg_pred.max())
axes[0].plot([mn, mx], [mn, mx], "r--", lw=1.8, label="Đường lý tưởng (y = ŷ)")
axes[0].set_title(f"Dự đoán vs thực tế ({best_reg_name})")
axes[0].set_xlabel("Giá trị thực tế (mùa)")
axes[0].set_ylabel("Giá trị dự đoán (mùa)")
axes[0].legend()

axes[1].scatter(best_reg_pred, residuals, alpha=0.6, color="#0284C7", edgecolors="white", s=35)
axes[1].axhline(0, color="r", linestyle="--", lw=1.8)
axes[1].set_title(f"Biểu đồ phần dư ({best_reg_name})")
axes[1].set_xlabel("Giá trị dự đoán (mùa)")
axes[1].set_ylabel("Phần dư (Thực tế - Dự đoán, mùa)")
plt.tight_layout()
plt.savefig("outputs_2001240387/chart6_reg_pred_residuals.png", dpi=180)
plt.close()

# ==============================================================================
# PHẦN C: PHÂN LỚP (Biến mục tiêu: nhan)
# ==============================================================================
print("\n" + "=" * 70)
print("PHẦN C: MÔ HÌNH PHÂN LỚP (TARGET: nhan)")
print("=" * 70)

X_cls = df.drop(columns=["nhan"])
y_cls = df["nhan"]
num_features_cls = [c for c in numeric_cols if c != "nhan"]

X_cls_train, X_cls_test, y_cls_train, y_cls_test = train_test_split(
    X_cls, y_cls, test_size=0.2, random_state=RANDOM_STATE, stratify=y_cls
)

preprocessor_cls = ColumnTransformer([
    ("num", StandardScaler(), num_features_cls),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
])

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cls_models = {
    "LogisticRegression (balanced)": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
    "RandomForest (n=200, balanced)": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE),
    "KNN (k=7)": KNeighborsClassifier(n_neighbors=7),
}

cls_results = []
cms = {}
for name, model in cls_models.items():
    pipe = Pipeline([("prep", preprocessor_cls), ("model", model)])
    t0 = time.perf_counter()
    pipe.fit(X_cls_train, y_cls_train)
    train_time = time.perf_counter() - t0
    y_pred = pipe.predict(X_cls_test)
    f1_mac = f1_score(y_cls_test, y_pred, average="macro")
    acc = accuracy_score(y_cls_test, y_pred)
    cv_f1 = cross_val_score(pipe, X_cls_train, y_cls_train, cv=skf, scoring="f1_macro")
    cv_acc = cross_val_score(pipe, X_cls_train, y_cls_train, cv=skf, scoring="accuracy")
    cms[name] = confusion_matrix(y_cls_test, y_pred, labels=[0, 1, 2])
    cls_results.append({
        "Model": name, "Test_F1_macro": round(f1_mac, 4), "Test_Accuracy": round(acc, 4),
        "CV_F1_mean": round(cv_f1.mean(), 4), "CV_F1_std": round(cv_f1.std(), 4),
        "CV_Acc_mean": round(cv_acc.mean(), 4), "CV_Acc_std": round(cv_acc.std(), 4),
        "Train_time_s": round(train_time, 4)
    })

print(pd.DataFrame(cls_results).to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
for ax, (name, cm) in zip(axes, cms.items()):
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1, 2])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(name)
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thực tế")
plt.tight_layout()
plt.savefig("outputs_2001240387/chart7_confusion_matrices.png", dpi=180)
plt.close()

# ==============================================================================
# PHẦN D: ĐƯỜNG CONG KIỂM CHỨNG (VALIDATION CURVE)
# ==============================================================================
print("\n" + "=" * 70)
print("PHẦN D: ĐƯỜNG CONG KIỂM CHỨNG RANDOM FOREST (max_depth)")
print("=" * 70)

depths = [2, 3, 4, 5, 6, 8, 10, 12, 16, 20]
train_scores, val_scores = [], []
for d in depths:
    pipe = Pipeline([
        ("prep", preprocessor_cls),
        ("model", RandomForestClassifier(n_estimators=150, max_depth=d, class_weight="balanced", random_state=RANDOM_STATE))
    ])
    pipe.fit(X_cls_train, y_cls_train)
    train_scores.append(f1_score(y_cls_train, pipe.predict(X_cls_train), average="macro"))
    val_scores.append(cross_val_score(pipe, X_cls_train, y_cls_train, cv=skf, scoring="f1_macro").mean())

best_idx = int(np.argmax(val_scores))
best_depth = depths[best_idx]
print(f"max_depth tốt nhất: {best_depth} | CV Macro-F1: {val_scores[best_idx]:.4f} | Train Macro-F1: {train_scores[best_idx]:.4f}")

fig, ax = plt.subplots(figsize=(8.0, 4.6))
ax.plot(depths, train_scores, marker="o", lw=2, color="#0284C7", label="Train Macro-F1")
ax.plot(depths, val_scores, marker="s", lw=2, color="#D97706", label="CV Macro-F1 (5-fold)")
ax.axvline(best_depth, color="#16A34A", linestyle="--", lw=1.6, label=f"Chọn max_depth = {best_depth}")
ax.axvspan(2, 4, color="#FEF3C7", alpha=0.45, label="Vùng dưới khớp (Underfitting)")
ax.axvspan(12, 20, color="#FEE2E2", alpha=0.45, label="Vùng quá khớp (Overfitting)")
ax.set_title("Đường cong kiểm chứng Random Forest theo max_depth")
ax.set_xlabel("Độ sâu tối đa của cây (max_depth)")
ax.set_ylabel("Macro-F1 (điểm 0–1)")
ax.set_xticks(depths)
ax.legend()
plt.tight_layout()
plt.savefig("outputs_2001240387/chart8_validation_curve.png", dpi=180)
plt.close()

# ==============================================================================
# PHẦN D.6: PHÂN TÍCH THÀNH PHẦN CHÍNH (PCA) — PHÂN TÍCH BỔ SUNG
# ==============================================================================
print("\n" + "=" * 70)
print("PHẦN D.6: PHÂN TÍCH THÀNH PHẦN CHÍNH (PCA)")
print("=" * 70)

# Phân tích PCA khám phá trên 14 đặc trưng số đã làm sạch (chuẩn hoá StandardScaler)
scaler_pca_eda = StandardScaler()
X_num_scaled_eda = scaler_pca_eda.fit_transform(df[num_features_cls])
pca_full = PCA(random_state=RANDOM_STATE)
X_pca_eda = pca_full.fit_transform(X_num_scaled_eda)

eigvals = pca_full.explained_variance_
evr = pca_full.explained_variance_ratio_
cum_evr = np.cumsum(evr)

pca_var_rows = []
for i in range(len(evr)):
    pca_var_rows.append({
        "PC": f"PC{i+1}",
        "Eigenvalue": round(float(eigvals[i]), 4),
        "Var_%": round(float(evr[i] * 100), 2),
        "Cum_Var_%": round(float(cum_evr[i] * 100), 2),
    })
print("\n--- BẢNG PHƯƠNG SAI GIẢI THÍCH (14 ĐẶC TRƯNG SỐ, n=1165) ---")
print(pd.DataFrame(pca_var_rows).to_string(index=False))

k_80 = int(np.argmax(cum_evr >= 0.80)) + 1
k_90 = int(np.argmax(cum_evr >= 0.90)) + 1
k_95 = int(np.argmax(cum_evr >= 0.95)) + 1
k_kaiser = int((eigvals >= 1.0).sum())
print(f"\nSố thành phần giữ >=80% phương sai: {k_80} ({cum_evr[k_80-1]*100:.2f}%)")
print(f"Số thành phần giữ >=90% phương sai: {k_90} ({cum_evr[k_90-1]*100:.2f}%)")
print(f"Số thành phần giữ >=95% phương sai: {k_95} ({cum_evr[k_95-1]*100:.2f}%)")
print(f"Số thành phần theo tiêu chuẩn Kaiser (eigenvalue >= 1): {k_kaiser} ({cum_evr[k_kaiser-1]*100:.2f}%)")

print("\n--- HỆ SỐ TẢI (LOADINGS) CỦA PC1, PC2, PC3 ---")
loadings_df = pd.DataFrame(
    pca_full.components_[:3].T,
    index=num_features_cls,
    columns=["PC1", "PC2", "PC3"]
)
print(loadings_df.round(4).to_string())

# Biểu đồ 9: Scree plot & phương sai giải thích tích lũy
pcs = np.arange(1, len(evr) + 1)
fig, ax = plt.subplots(figsize=(8.0, 4.4))
bars = ax.bar(pcs, evr * 100, color="#1B365D", alpha=0.88, edgecolor="white", label="Phương sai từng PC (%)")
ax.plot(pcs, cum_evr * 100, color="#D97706", marker="o", lw=2.0, markersize=5, label="Phương sai tích lũy (%)")
ax.axhline(90, color="#64748B", linestyle=":", lw=1.4, label=f"Ngưỡng 90% (k = {k_90})")
ax.axhline(95, color="#16A34A", linestyle="--", lw=1.5, label=f"Ngưỡng 95% (k = {k_95})")
for i in [0, 1, 2]:
    ax.text(pcs[i], evr[i] * 100 + 1.8, f"{evr[i]*100:.1f}%", ha="center", va="bottom", fontsize=7.8, color="#1B365D")
ax.annotate(f"{cum_evr[k_95-1]*100:.2f}%", xy=(k_95, cum_evr[k_95-1]*100),
            xytext=(k_95 + 0.6, cum_evr[k_95-1]*100 - 11.5),
            arrowprops=dict(arrowstyle="->", color="#16A34A", lw=1.0),
            fontsize=8.2, color="#16A34A", fontweight="bold")
ax.set_title("Biểu đồ Scree và phương sai giải thích tích lũy (PCA)")
ax.set_xlabel("Thành phần chính (PC)")
ax.set_ylabel("Tỉ lệ phương sai giải thích (%)")
ax.set_xticks(pcs)
ax.set_ylim(0, 108)
ax.legend(loc="center right", fontsize=8.5, frameon=True)
plt.tight_layout()
plt.savefig("outputs_2001240387/chart9_pca_scree.png", dpi=180)
plt.close()

# Biểu đồ 10: Phép chiếu 2D (PC1 vs PC2) theo nhãn nhan
fig, ax = plt.subplots(figsize=(7.8, 4.5))
for lbl, color, name, sz, al in [
    (0, "#64748B", "Lớp 0", 22, 0.50),
    (1, "#D97706", "Lớp 1", 34, 0.85),
    (2, "#0284C7", "Lớp 2", 34, 0.85),
]:
    mask_lbl = (df["nhan"].values == lbl)
    ax.scatter(X_pca_eda[mask_lbl, 0], X_pca_eda[mask_lbl, 1],
               alpha=al, s=sz, color=color, edgecolors="white", linewidth=0.3, label=name)
ax.axhline(0, color="#CBD5E1", lw=0.8, zorder=0)
ax.axvline(0, color="#CBD5E1", lw=0.8, zorder=0)
ax.set_title("Phép chiếu dữ liệu 2D bằng PCA (PC1 vs PC2) theo lớp nhan")
ax.set_xlabel(f"Thành phần chính 1 — PC1 ({evr[0]*100:.2f}% phương sai)")
ax.set_ylabel(f"Thành phần chính 2 — PC2 ({evr[1]*100:.2f}% phương sai)")
ax.legend(title="Nhãn (nhan)", loc="best")
plt.tight_layout()
plt.savefig("outputs_2001240387/chart10_pca_scatter_2d.png", dpi=180)
plt.close()

# Đánh giá tác động của PCA lên mô hình học máy (Pipeline chống rò rỉ dữ liệu)
print("\n--- SO SÁNH MÔ HÌNH HỒI QUY (PHẦN B) CÓ VÀ KHÔNG CÓ PCA ---")
pca_reg_rows = []
for cfg_name, n_comp in [("Không PCA (13 biến số)", None), ("PCA (95% var)", 0.95), ("PCA (90% var)", 0.90)]:
    num_step = StandardScaler() if n_comp is None else Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=n_comp, random_state=RANDOM_STATE))
    ])
    prep = ColumnTransformer([
        ("num", num_step, num_features_reg),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
    ])
    for m_name, model in [
        ("LinearRegression", LinearRegression()),
        ("Ridge (alpha=1.0)", Ridge(alpha=1.0, random_state=RANDOM_STATE)),
    ]:
        pipe = Pipeline([("prep", prep), ("model", model)])
        t0 = time.perf_counter()
        pipe.fit(X_reg_train, y_reg_train)
        train_t = time.perf_counter() - t0
        y_pred = pipe.predict(X_reg_test)
        rmse = float(np.sqrt(mean_squared_error(y_reg_test, y_pred)))
        mae = mean_absolute_error(y_reg_test, y_pred)
        r2 = r2_score(y_reg_test, y_pred)
        cv_r2 = cross_val_score(pipe, X_reg_train, y_reg_train, cv=5, scoring="r2")
        k_used = len(num_features_reg) if n_comp is None else int(pipe.named_steps["prep"].named_transformers_["num"].named_steps["pca"].n_components_)
        pca_reg_rows.append({
            "Cấu hình": cfg_name, "k_PC": k_used, "Mô hình": m_name,
            "RMSE": round(rmse, 4), "MAE": round(mae, 4), "R2": round(r2, 4),
            "CV_R2_mean": round(cv_r2.mean(), 4), "CV_R2_std": round(cv_r2.std(), 4),
            "Train_time_s": round(train_t, 4)
        })
print(pd.DataFrame(pca_reg_rows).to_string(index=False))

print("\n--- SO SÁNH MÔ HÌNH PHÂN LỚP (PHẦN C) CÓ VÀ KHÔNG CÓ PCA ---")
pca_cls_rows = []
for cfg_name, n_comp in [("Không PCA (14 biến số)", None), ("PCA (95% var)", 0.95), ("PCA (90% var)", 0.90), ("PCA (k=2)", 2)]:
    num_step = StandardScaler() if n_comp is None else Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=n_comp, random_state=RANDOM_STATE))
    ])
    prep = ColumnTransformer([
        ("num", num_step, num_features_cls),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
    ])
    for m_name, model in [
        ("LogisticRegression (balanced)", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)),
        ("RandomForest (max_depth=8)", RandomForestClassifier(n_estimators=150, max_depth=8, class_weight="balanced", random_state=RANDOM_STATE)),
        ("KNN (k=7)", KNeighborsClassifier(n_neighbors=7)),
    ]:
        pipe = Pipeline([("prep", prep), ("model", model)])
        t0 = time.perf_counter()
        pipe.fit(X_cls_train, y_cls_train)
        train_t = time.perf_counter() - t0
        y_pred = pipe.predict(X_cls_test)
        f1_mac = f1_score(y_cls_test, y_pred, average="macro")
        acc = accuracy_score(y_cls_test, y_pred)
        cv_f1 = cross_val_score(pipe, X_cls_train, y_cls_train, cv=skf, scoring="f1_macro")
        k_used = len(num_features_cls) if n_comp is None else int(pipe.named_steps["prep"].named_transformers_["num"].named_steps["pca"].n_components_)
        pca_cls_rows.append({
            "Cấu hình": cfg_name, "k_PC": k_used, "Mô hình": m_name,
            "Test_F1_macro": round(f1_mac, 4), "Test_Acc": round(acc, 4),
            "CV_F1_mean": round(cv_f1.mean(), 4), "CV_F1_std": round(cv_f1.std(), 4),
            "Train_time_s": round(train_t, 4)
        })
print(pd.DataFrame(pca_cls_rows).to_string(index=False))

print("\nHoàn tất toàn bộ chương trình!")
