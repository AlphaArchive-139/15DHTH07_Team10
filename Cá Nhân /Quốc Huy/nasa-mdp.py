"""
=============================================================================
 DO AN CA NHAN MON HOC MAY - Ma de D20 - Bo du lieu PC1 (NASA MDP)
 MSSV: 2001240169
=============================================================================
Script nay chay TOAN BO pipeline tu dau den cuoi:
  Phan A: Doc du lieu, kham pha, xu ly chat luong, ngoai lai, bieu do
  Phan B: Hoi quy (target = iv(G)): Linear / Ridge / Lasso
  Phan C: Phan lop (target = nhan): Logistic Regression / Random Forest
  Phan D: Validation curve + bang tong hop + ket luan

Cach chay:
    python doan_hocmay_pipeline.py

Yeu cau thu vien: pandas, numpy, scipy, matplotlib, scikit-learn
    pip install pandas numpy scipy matplotlib scikit-learn

Dau vao:
    File CSV cua ban duoc dat cung thu muc voi script nay va co ten
    "BTCN_2001240169.csv" (co the doi bien CSV_PATH ben duoi neu can).

Dau ra (duoc tao trong thu muc con "outputs/"):
    - data_clean.csv                : du lieu sau xu ly (887 hang)
    - *.csv                         : cac bang so lieu (chat luong, ngoai lai,
                                       ket qua hoi quy, phan lop, tong hop)
    - imgs/*.png                    : 12 hinh (bieu do kham pha, du doan/phan du,
                                       ma tran nham lan, validation curve)
Toan bo cac con so, bang, hinh trong bao cao Word deu duoc sinh ra chinh xac
tu script nay.
=============================================================================
"""

import os
import time
import pickle
import warnings

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")  # khong can man hinh, chi luu file
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from sklearn.model_selection import (
    train_test_split, StratifiedKFold, KFold, cross_val_score,
    cross_validate, validation_curve,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    confusion_matrix, f1_score, ConfusionMatrixDisplay,
)

warnings.filterwarnings("ignore")

# =============================================================================
# CAU HINH CHUNG
# =============================================================================
CSV_PATH = "BTCN_2001240169.csv"          # doi lai duong dan neu can
OUT_DIR = "outputs"
IMG_DIR = os.path.join(OUT_DIR, "imgs")
RS = 169                                   # 4 chu so cuoi MSSV 2001240169
TARGET_REG = "iv(G)"                       # bien muc tieu hoi quy (theo phu luc de D20)
TARGET_CLF = "nhan"                        # bien muc tieu phan lop

plt.rcParams["font.size"] = 11
os.makedirs(IMG_DIR, exist_ok=True)


def section(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# =============================================================================
# PHAN A.1 - DOC DU LIEU VA TONG QUAN
# =============================================================================
section("PHAN A.1 - TONG QUAN DU LIEU")

df_raw = pd.read_csv(CSV_PATH)
print("Kich thuoc du lieu goc (so hang, so cot):", df_raw.shape)
print("\nKieu du lieu tung cot:")
print(df_raw.dtypes)

dtype_table = pd.DataFrame(
    {"Cot": df_raw.columns, "Kieu_du_lieu": [str(t) for t in df_raw.dtypes]}
)
dtype_table.to_csv(os.path.join(OUT_DIR, "dtypes.csv"), index=False)


# =============================================================================
# PHAN A.2 - BANG KIEM KE CHAT LUONG DU LIEU
# =============================================================================
section("PHAN A.2 - BANG KIEM KE CHAT LUONG DU LIEU")

rows = []
for c in df_raw.columns:
    s = df_raw[c]
    n_missing = int(s.isna().sum())
    rate = n_missing / len(s) * 100
    n_unique = int(s.nunique(dropna=True))
    if c == TARGET_CLF:
        rows.append([c, n_missing, f"{rate:.2f}%", n_unique, "-", "-", "-", "-", "-"])
        continue
    rows.append([
        c, n_missing, f"{rate:.2f}%", n_unique,
        round(s.min(), 4), round(s.max(), 4), round(s.mean(), 4),
        round(s.median(), 4), round(s.std(), 4),
    ])

quality_table = pd.DataFrame(
    rows,
    columns=["Cot", "So_o_khuyet", "Ti_le_khuyet", "So_gia_tri_khac_nhau",
             "Min", "Max", "Trung_binh", "Trung_vi", "Do_lech_chuan"],
)
print(quality_table.to_string(index=False))
quality_table.to_csv(os.path.join(OUT_DIR, "data_quality.csv"), index=False)

n_duplicates = int(df_raw.duplicated().sum())
print(f"\nTong so ban ghi trung lap hoan toan: {n_duplicates}")
print(f"Ty le nhan True trong cac ban ghi trung lap:")
print(df_raw[df_raw.duplicated(keep='first')][TARGET_CLF].value_counts())


# =============================================================================
# PHAN A.3 - PHAT HIEN NGOAI LAI (IQR va Z-SCORE)
# =============================================================================
section("PHAN A.3 - PHAT HIEN NGOAI LAI (IQR 1.5x VA Z-SCORE)")

num_cols = [c for c in df_raw.columns if c != TARGET_CLF]
outlier_rows = []
for c in num_cols:
    s = df_raw[c].dropna()
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_iqr = int(((s < low) | (s > high)).sum())

    z = np.abs(stats.zscore(s))
    n_z = int((z > 3).sum())

    outlier_rows.append([
        c, n_iqr, round(n_iqr / len(s) * 100, 2),
        n_z, round(n_z / len(s) * 100, 2),
    ])

outlier_table = pd.DataFrame(
    outlier_rows,
    columns=["Cot", "So_ngoai_lai_IQR", "Ti_le_IQR(%)", "So_ngoai_lai_Zscore", "Ti_le_Z(%)"],
)
print(outlier_table.to_string(index=False))
outlier_table.to_csv(os.path.join(OUT_DIR, "outliers.csv"), index=False)
print(f"\nTong luot ngoai lai theo IQR: {outlier_table['So_ngoai_lai_IQR'].sum()}")
print(f"Tong luot ngoai lai theo Z-score: {outlier_table['So_ngoai_lai_Zscore'].sum()}")
print(">> Hai phuong phap KHONG cho cung ket luan: IQR nhay hon voi du lieu")
print("   lech phai manh (dac trung cua cac do do McCabe/Halstead).")


# =============================================================================
# PHAN A.4 - XU LY DU LIEU (QUYET DINH: DIEN MEDIAN + XOA TRUNG LAP)
# =============================================================================
section("PHAN A.4 - XU LY DU LIEU")

df_clean = df_raw.drop_duplicates(keep="first").copy()
print(f"Sau khi xoa {n_duplicates} ban ghi trung lap: {df_clean.shape[0]} hang")

for c in num_cols:
    if df_clean[c].isna().sum() > 0:
        median_val = df_clean[c].median()
        df_clean[c] = df_clean[c].fillna(median_val)
        print(f"  - Da dien {c} bang trung vi = {median_val}")

assert df_clean.isna().sum().sum() == 0, "Van con gia tri khuyet sau xu ly!"
print(f"\nSo hang con lai sau xu ly: {df_clean.shape[0]}")
print("Phan bo nhan sau xu ly:")
print(df_clean[TARGET_CLF].value_counts())

df_clean.to_csv(os.path.join(OUT_DIR, "data_clean.csv"), index=False)


# =============================================================================
# PHAN A.5 - BIEU DO KHAM PHA DU LIEU (5 BIEU DO KHAC LOAI)
# =============================================================================
section("PHAN A.5 - VE BIEU DO KHAM PHA DU LIEU")

df = df_clean  # tu day dung du lieu da xu ly

# --- Bieu do 1: Cot - phan bo lop nhan ---
fig, ax = plt.subplots(figsize=(6, 4.5))
counts = df[TARGET_CLF].value_counts()
ax.bar(["Khong loi (False)", "Co loi (True)"], [counts[False], counts[True]],
       color=["#4C72B0", "#C44E52"])
ax.set_xlabel("Nhan lop (mo-dun co loi hay khong)")
ax.set_ylabel("So luong mo-dun (don vi: module)")
ax.set_title("Phan bo lop nhan (nhan) sau xu ly du lieu")
for i, v in enumerate([counts[False], counts[True]]):
    ax.text(i, v + 5, str(v), ha="center")
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "01_bar_class.png"), dpi=140)
plt.close()

# --- Bieu do 2: Histogram - phan phoi bien muc tieu hoi quy ---
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.hist(df[TARGET_REG], bins=40, color="#55A868", edgecolor="black")
ax.set_xlabel("iv(G) - Do phuc tap thiet ke (Design Complexity), don vi: so nhanh dieu kien")
ax.set_ylabel("Tan suat (so mo-dun)")
ax.set_title("Phan phoi bien muc tieu hoi quy iv(G)")
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "02_hist_ivg.png"), dpi=140)
plt.close()

# --- Bieu do 3: Boxplot - minh hoa ngoai lai ---
fig, ax = plt.subplots(figsize=(7, 4.5))
cols_box = ["v(g)", "ev(g)", "iv(G)", "D"]
ax.boxplot([df[c] for c in cols_box], tick_labels=cols_box, showfliers=True)
ax.set_xlabel("Do do ma nguon (McCabe)")
ax.set_ylabel("Gia tri do (don vi: so luong / ti le)")
ax.set_title("Boxplot minh hoa ngoai lai tren mot so cot McCabe")
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "03_box_outliers.png"), dpi=140)
plt.close()

# --- Bieu do 4: Scatter - quan he N va V, to mau theo nhan ---
fig, ax = plt.subplots(figsize=(6.5, 4.8))
colors = df[TARGET_CLF].map({False: "#4C72B0", True: "#C44E52"})
ax.scatter(df["N"], df["V"], c=colors, alpha=0.6, s=18)
ax.set_xlabel("N - Do dai chuong trinh (so toan tu + toan hang)")
ax.set_ylabel("V - Khoi luong Halstead (don vi: bit)")
ax.set_title("Quan he giua N va V, to mau theo nhan loi")
legend_elems = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor="#4C72B0", label="Khong loi", markersize=8),
    Line2D([0], [0], marker="o", color="w", markerfacecolor="#C44E52", label="Co loi", markersize=8),
]
ax.legend(handles=legend_elems)
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "04_scatter_N_V.png"), dpi=140)
plt.close()

# --- Bieu do 5: Heatmap - tuong quan Pearson ---
fig, ax = plt.subplots(figsize=(8, 7))
corr = df.drop(columns=[TARGET_CLF]).corr()
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr.columns)))
ax.set_xticklabels(corr.columns, rotation=90, fontsize=8)
ax.set_yticks(range(len(corr.columns)))
ax.set_yticklabels(corr.columns, fontsize=8)
ax.set_title("Ma tran tuong quan Pearson giua cac do do")
fig.colorbar(im, ax=ax, label="He so tuong quan Pearson (khong don vi)")
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "05_heatmap_corr.png"), dpi=140)
plt.close()

print("Da luu 5 bieu do kham pha vao thu muc:", IMG_DIR)


# =============================================================================
# PHAN B - HOI QUY (TARGET = iv(G))
# =============================================================================
section(f"PHAN B - HOI QUY (target = {TARGET_REG}, random_state = {RS})")

X_reg = df.drop(columns=[TARGET_CLF, TARGET_REG])
y_reg = df[TARGET_REG]

Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=RS
)
print(f"Train: {Xr_train.shape}  Test: {Xr_test.shape}")

scaler_reg = StandardScaler().fit(Xr_train)          # fit CHI tren train
Xr_train_s = scaler_reg.transform(Xr_train)
Xr_test_s = scaler_reg.transform(Xr_test)

reg_results = []
reg_models_store = {}


def eval_reg(name, model, X_tr_fit, X_te_fit, y_tr, y_te, train_time):
    pred = model.predict(X_te_fit)
    mse = mean_squared_error(y_te, pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_te, pred)
    r2 = r2_score(y_te, pred)
    reg_results.append([name, mse, rmse, mae, r2, train_time])
    reg_models_store[name] = (model, pred)
    return pred


# Linear Regression (OLS) - khong can chuan hoa
t0 = time.time()
lr = LinearRegression().fit(Xr_train, yr_train)
eval_reg("Linear Regression (OLS)", lr, Xr_train, Xr_test, yr_train, yr_test, time.time() - t0)

# Ridge va Lasso - dung du lieu DA CHUAN HOA (fit scaler tren train)
alphas = [0.01, 0.1, 1.0, 10.0]
for a in alphas:
    t0 = time.time()
    ridge = Ridge(alpha=a, random_state=RS).fit(Xr_train_s, yr_train)
    eval_reg(f"Ridge (alpha={a})", ridge, Xr_train_s, Xr_test_s, yr_train, yr_test, time.time() - t0)

for a in alphas:
    t0 = time.time()
    lasso = Lasso(alpha=a, random_state=RS, max_iter=20000).fit(Xr_train_s, yr_train)
    eval_reg(f"Lasso (alpha={a})", lasso, Xr_train_s, Xr_test_s, yr_train, yr_test, time.time() - t0)

reg_results_df = pd.DataFrame(
    reg_results, columns=["Mo_hinh", "MSE", "RMSE", "MAE", "R2", "Thoi_gian_huan_luyen(s)"]
)
print(reg_results_df.to_string(index=False))
reg_results_df.to_csv(os.path.join(OUT_DIR, "regression_results.csv"), index=False)

best_reg_name = reg_results_df.loc[reg_results_df["R2"].idxmax(), "Mo_hinh"]
print(f"\n>> Mo hinh hoi quy tot nhat theo R2 tren tap test: {best_reg_name}")

# Bieu do du doan vs thuc te + phan du (cho OLS va mo hinh tot nhat)
for name, tag in [("Linear Regression (OLS)", "linear"), (best_reg_name, "best")]:
    model, pred = reg_models_store[name]

    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.scatter(yr_test, pred, alpha=0.6, s=20, color="#4C72B0")
    lims = [min(yr_test.min(), pred.min()), max(yr_test.max(), pred.max())]
    ax.plot(lims, lims, "r--", label="Du doan = Thuc te")
    ax.set_xlabel("Gia tri thuc te iv(G) (don vi: so nhanh dieu kien)")
    ax.set_ylabel("Gia tri du doan iv(G)")
    ax.set_title(f"Du doan vs Thuc te - {name}")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, f"06_pred_actual_{tag}.png"), dpi=140)
    plt.close()

    resid = yr_test - pred
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.scatter(pred, resid, alpha=0.6, s=20, color="#C44E52")
    ax.axhline(0, color="black", linestyle="--")
    ax.set_xlabel("Gia tri du doan iv(G)")
    ax.set_ylabel("Phan du (Thuc te - Du doan)")
    ax.set_title(f"Bieu do phan du - {name}")
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, f"07_residual_{tag}.png"), dpi=140)
    plt.close()

print("Da luu bieu do du doan/phan du cho OLS va", best_reg_name)

# Kiem tra da cong tuyen (giai thich vi sao Lasso/Ridge giup ich)
corr_target = df.drop(columns=[TARGET_CLF]).corr()[TARGET_REG].sort_values(ascending=False)
print("\nTuong quan Pearson giua cac bien doc lap voi iv(G):")
print(corr_target)


# =============================================================================
# PHAN C - PHAN LOP (TARGET = nhan)
# =============================================================================
section(f"PHAN C - PHAN LOP (target = {TARGET_CLF}, random_state = {RS})")

X_clf = df.drop(columns=[TARGET_CLF])
y_clf = df[TARGET_CLF].astype(int)

print("Ty le cac lop:")
print(y_clf.value_counts(normalize=True))

Xc_train, Xc_test, yc_train, yc_test = train_test_split(
    X_clf, y_clf, test_size=0.2, random_state=RS, stratify=y_clf
)
scaler_clf = StandardScaler().fit(Xc_train)
Xc_train_s = scaler_clf.transform(Xc_train)
Xc_test_s = scaler_clf.transform(Xc_test)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)

clf_results = []
cm_store = {}

# 1. Logistic Regression (tren du lieu da chuan hoa)
t0 = time.time()
logreg = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RS)
cv_res = cross_validate(logreg, Xc_train_s, yc_train, cv=skf, scoring="f1")
logreg.fit(Xc_train_s, yc_train)
t_lr = time.time() - t0
pred_lr = logreg.predict(Xc_test_s)
cm_lr = confusion_matrix(yc_test, pred_lr)
clf_results.append([
    "Logistic Regression", cv_res["test_score"].mean(), cv_res["test_score"].std(),
    f1_score(yc_test, pred_lr), t_lr,
])
cm_store["Logistic Regression"] = cm_lr

# 2. Random Forest (khong can chuan hoa)
t0 = time.time()
rf = RandomForestClassifier(n_estimators=300, random_state=RS, class_weight="balanced")
cv_res = cross_validate(rf, Xc_train, yc_train, cv=skf, scoring="f1")
rf.fit(Xc_train, yc_train)
t_rf = time.time() - t0
pred_rf = rf.predict(Xc_test)
cm_rf = confusion_matrix(yc_test, pred_rf)
clf_results.append([
    "Random Forest", cv_res["test_score"].mean(), cv_res["test_score"].std(),
    f1_score(yc_test, pred_rf), t_rf,
])
cm_store["Random Forest"] = cm_rf

clf_results_df = pd.DataFrame(
    clf_results, columns=["Mo_hinh", "F1_CV_mean", "F1_CV_std", "F1_test", "Thoi_gian_huan_luyen(s)"]
)
print(clf_results_df.to_string(index=False))
clf_results_df.to_csv(os.path.join(OUT_DIR, "classification_results.csv"), index=False)

for name, cm in cm_store.items():
    fig, ax = plt.subplots(figsize=(5, 4.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Khong loi", "Co loi"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Ma tran nham lan - {name}")
    plt.tight_layout()
    fname = name.lower().replace(" ", "_")
    plt.savefig(os.path.join(IMG_DIR, f"08_cm_{fname}.png"), dpi=140)
    plt.close()
    print(f"{name} - Ma tran nham lan:\n{cm}")

print(f"\nTy le lop trong du lieu: Khong loi = {(y_clf==0).mean():.4f}, Co loi = {(y_clf==1).mean():.4f}")
print(">> Du lieu MAT CAN BANG -> dung F1/recall lam do do chinh, KHONG dung rieng accuracy.")


# =============================================================================
# PHAN D.1 - DUONG CONG KIEM CHUNG (VALIDATION CURVE)
# =============================================================================
section("PHAN D.1 - DUONG CONG KIEM CHUNG (max_depth cua Random Forest)")

depths = [1, 2, 3, 4, 5, 7, 10, 15, 20, None]
depths_x = [1, 2, 3, 4, 5, 7, 10, 15, 20, 25]  # None duoc ve o vi tri 25

train_scores, test_scores = validation_curve(
    RandomForestClassifier(n_estimators=200, random_state=RS, class_weight="balanced"),
    Xc_train, yc_train, param_name="max_depth", param_range=depths,
    cv=skf, scoring="f1", n_jobs=-1,
)
train_mean, train_std = train_scores.mean(axis=1), train_scores.std(axis=1)
test_mean, test_std = test_scores.mean(axis=1), test_scores.std(axis=1)

for d, trm, tsm in zip(depths_x, train_mean, test_mean):
    print(f"max_depth={d}: train F1={trm:.3f}  CV F1={tsm:.3f}")

best_depth_idx = int(np.argmax(test_mean))
best_depth = depths[best_depth_idx]
print(f"\n>> max_depth cho CV F1 cao nhat: {best_depth} (CV F1={test_mean[best_depth_idx]:.3f})")

fig, ax = plt.subplots(figsize=(7.5, 5.5))
ax.plot(depths_x, train_mean, "o-", color="#4C72B0", label="Diem tren tap huan luyen (train F1)")
ax.fill_between(depths_x, train_mean - train_std, train_mean + train_std, alpha=0.15, color="#4C72B0")
ax.plot(depths_x, test_mean, "o-", color="#C44E52", label="Diem kiem dinh cheo (CV F1)")
ax.fill_between(depths_x, test_mean - test_std, test_mean + test_std, alpha=0.15, color="#C44E52")
ax.set_xticks(depths_x)
ax.set_xticklabels(["1", "2", "3", "4", "5", "7", "10", "15", "20", "None\n(khong gioi han)"])
ax.set_xlabel("max_depth (do sau toi da cua cay trong Random Forest)")
ax.set_ylabel("Diem F1 tren lop co loi")
ax.set_title("Duong cong kiem chung (Validation Curve) - Random Forest")
ax.legend()
ax.axvspan(0.5, 2.5, color="yellow", alpha=0.15)
ax.axvspan(10, 26, color="orange", alpha=0.12)
ax.text(1.3, ax.get_ylim()[1] * 0.9, "Duoi khop", fontsize=9, color="#7f6000")
ax.text(16, ax.get_ylim()[1] * 0.9, "Qua khop", fontsize=9, color="#8a4b08")
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "09_validation_curve.png"), dpi=140)
plt.close()
print("Da luu duong cong kiem chung.")


# =============================================================================
# PHAN D.2 - BANG TONG HOP CUOI CUNG (PHAN B + PHAN C)
# =============================================================================
section("PHAN D.2 - BANG TONG HOP CUOI CUNG (MOI MO HINH PHAN B VA PHAN C)")

kf = KFold(n_splits=5, shuffle=True, random_state=RS)

summary_rows = []

reg_specs = {"Linear Regression (OLS)": LinearRegression()}
for a in alphas:
    reg_specs[f"Ridge (alpha={a})"] = Ridge(alpha=a, random_state=RS)
for a in alphas:
    reg_specs[f"Lasso (alpha={a})"] = Lasso(alpha=a, random_state=RS, max_iter=20000)

for name, est in reg_specs.items():
    pipe = make_pipeline(StandardScaler(), est)  # scaler duoc fit lai tren tung fold train
    scores = cross_val_score(pipe, X_reg, y_reg, cv=kf, scoring="r2")
    test_row = reg_results_df[reg_results_df["Mo_hinh"] == name].iloc[0]
    summary_rows.append([
        f"Hoi quy: {name}", "R2", round(test_row["R2"], 4),
        round(scores.mean(), 4), round(scores.std(), 4),
        round(test_row["Thoi_gian_huan_luyen(s)"], 5),
    ])

for _, row in clf_results_df.iterrows():
    summary_rows.append([
        f"Phan lop: {row['Mo_hinh']}", "F1", round(row["F1_test"], 4),
        round(row["F1_CV_mean"], 4), round(row["F1_CV_std"], 4),
        round(row["Thoi_gian_huan_luyen(s)"], 5),
    ])

summary_df = pd.DataFrame(
    summary_rows,
    columns=["Mo_hinh", "Do_do_chinh", "Diem_test", "CV_mean", "CV_std", "Thoi_gian_huan_luyen(s)"],
)
print(summary_df.to_string(index=False))
summary_df.to_csv(os.path.join(OUT_DIR, "summary_final.csv"), index=False)


# =============================================================================
# PHAN D.3 - KET LUAN (IN RA MAN HINH DUA TREN BANG SO LIEU THUC TE)
# =============================================================================
section("PHAN D.3 - KET LUAN")

best_reg_row = summary_df[summary_df["Mo_hinh"].str.startswith("Hoi quy")].sort_values(
    "Diem_test", ascending=False
).iloc[0]
best_clf_row = summary_df[summary_df["Mo_hinh"].str.startswith("Phan lop")].sort_values(
    "Diem_test", ascending=False
).iloc[0]

print(f"- Hoi quy tot nhat: {best_reg_row['Mo_hinh']} "
      f"(R2 test = {best_reg_row['Diem_test']}, CV mean = {best_reg_row['CV_mean']}, "
      f"CV std = {best_reg_row['CV_std']})")
print(f"- Phan lop tot nhat: {best_clf_row['Mo_hinh']} "
      f"(F1 test = {best_clf_row['Diem_test']}, CV mean = {best_clf_row['CV_mean']}, "
      f"CV std = {best_clf_row['CV_std']})")

print("""
Han che:
  1) Mat can bang lop cuc doan (chi ~7% mau loi) -> phuong sai uoc luong cao,
     can lap lai voi nhieu random_state de co ket luan chac chan hon.
  2) Chi 1 du an (PC1) -> khong chac tong quat sang cac du an NASA MDP khac.
  3) Dien khuyet bang median la lua chon don gian, co the thu KNNImputer.
  4) Neu co them thoi gian: thu SMOTE/threshold tuning, GridSearchCV, them
     thuat toan Gradient Boosting/XGBoost, kiem tra on dinh qua nhieu seed.
""")

section("HOAN TAT. Xem thu muc 'outputs/' de lay toan bo bang so lieu va hinh anh.")