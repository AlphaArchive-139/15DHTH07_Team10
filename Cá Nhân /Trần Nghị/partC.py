"""
Yêu cầu C – Đề D63 (UCI HIGGS): phân lớp, biến mục tiêu `nhan`.

Các bước:
    1. Đọc dữ liệu, bỏ bản ghi trùng, nêu tỉ lệ hai lớp.
    2. Chia 80/20 phân tầng (random_state = SEED).
    3. Ba thuật toán khác họ nhau: hồi quy logistic (tuyến tính), rừng ngẫu nhiên
       (tập hợp cây) và k láng giềng (dựa trên khoảng cách).
    4. Kiểm định chéo phân tầng 5 phần trên tập huấn luyện: trung bình và độ lệch chuẩn.
    5. Huấn luyện lại trên toàn bộ tập huấn luyện, đánh giá trên tập kiểm tra,
       ma trận nhầm lẫn và đường cong ROC.

Điền khuyết (trung vị) và chuẩn hoá nằm TRONG pipeline nên chỉ khớp trên dữ liệu huấn luyện
(trong CV thì chỉ khớp trên phần huấn luyện của từng lần chia).

Chạy:  python3 partC.py   (chạy từ thư mục sao cho "../Cá Nhân/" trỏ đúng)
"""
import os
import sys

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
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
TARGET = "nhan"
SEED = 424                          # bốn chữ số cuối MSSV; thầy có thể đổi mã khác
TEST_SIZE = 0.2
N_FOLDS = 5
MAIN_METRIC = "f1"                  # độ đo chính: F1 của lớp tín hiệu (nhan = 1)
SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall",
           "f1": "f1", "roc_auc": "roc_auc"}

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def title(text):
    print(f"\n{'=' * 78}\n{text}\n{'=' * 78}")


def models():
    """Ba thuật toán khác họ; điền khuyết + chuẩn hoá nằm trong pipeline."""
    def pipe(est):
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est)
    return {
        "Hồi quy logistic": pipe(LogisticRegression(max_iter=5000, random_state=SEED)),
        "Rừng ngẫu nhiên": pipe(RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)),
        "k láng giềng (k=15)": pipe(KNeighborsClassifier(n_neighbors=15)),
    }


# ----------------------------------------------------------------------------
# 1–2. Dữ liệu, tỉ lệ lớp, chia tập
# ----------------------------------------------------------------------------
def load_split():
    df = pd.read_csv(INPUT).drop_duplicates().reset_index(drop=True)
    features = [c for c in df.columns if c != TARGET]
    X, y = df[features], df[TARGET]

    title("1. TỈ LỆ CÁC LỚP")
    counts = y.value_counts().sort_index()
    for k, v in counts.items():
        print(f"Lớp {k}: {v} bản ghi ({v / len(y):.2%})")
    print(f"Tỉ lệ lớp lớn / lớp nhỏ = {counts.max() / counts.min():.3f}")
    print(f"Độ chính xác của mô hình luôn đoán lớp đa số (cơ sở so sánh) = {counts.max() / len(y):.2%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y)
    title("2. CHIA TẬP 80/20 PHÂN TẦNG")
    print(f"random_state = {SEED}; số đặc trưng = {len(features)}")
    print(f"Huấn luyện: {len(X_train)} (lớp 1: {y_train.mean():.2%}); kiểm tra: {len(X_test)} (lớp 1: {y_test.mean():.2%})")
    return features, X_train, X_test, y_train, y_test


# ----------------------------------------------------------------------------
# 4. Kiểm định chéo
# ----------------------------------------------------------------------------
def run_cv(X_train, y_train):
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    rows = []
    for name, model in models().items():
        res = cross_validate(model, X_train, y_train, cv=cv, scoring=SCORING)
        row = {"thuat_toan": name}
        for m in SCORING:
            scores = res[f"test_{m}"]
            row[f"{m}_tb"], row[f"{m}_std"] = scores.mean(), scores.std(ddof=1)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.round(4).to_csv(OUT + "bang_cv_phan_lop.csv", index=False, encoding="utf-8-sig")
    title(f"4. KIỂM ĐỊNH CHÉO PHÂN TẦNG {N_FOLDS} PHẦN (trên tập huấn luyện): trung bình ± độ lệch chuẩn")
    show = pd.DataFrame({"thuat_toan": table["thuat_toan"]})
    for m in SCORING:
        show[m] = [f"{a:.4f} ± {b:.4f}" for a, b in zip(table[f"{m}_tb"], table[f"{m}_std"])]
    print(show.to_string(index=False))
    return table


# ----------------------------------------------------------------------------
# 5. Đánh giá trên tập kiểm tra
# ----------------------------------------------------------------------------
def run_test(X_train, X_test, y_train, y_test):
    rows, fitted, probas, cms = [], {}, {}, {}
    for name, model in models().items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        cms[name] = confusion_matrix(y_test, pred)
        rows.append({"thuat_toan": name, "accuracy": accuracy_score(y_test, pred),
                     "precision": precision_score(y_test, pred), "recall": recall_score(y_test, pred),
                     "f1": f1_score(y_test, pred), "roc_auc": roc_auc_score(y_test, proba)})
        fitted[name], probas[name] = model, proba
    table = pd.DataFrame(rows)
    table.round(4).to_csv(OUT + "bang_test_phan_lop.csv", index=False, encoding="utf-8-sig")
    title("5. KẾT QUẢ TRÊN TẬP KIỂM TRA")
    print(table.round(4).to_string(index=False))
    for name, cm in cms.items():
        tn, fp, fn, tp = cm.ravel()
        print(f"\nMa trận nhầm lẫn – {name}  (hàng: thật, cột: dự đoán)")
        print(f"            dự đoán 0   dự đoán 1\n  thật 0    {tn:8d}   {fp:8d}\n  thật 1    {fn:8d}   {tp:8d}")
    return table, fitted, probas, cms


# ----------------------------------------------------------------------------
# Biểu đồ
# ----------------------------------------------------------------------------
def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT + name, dpi=130)
    plt.close(fig)


def plot_confusion(cms):
    fig, axes = plt.subplots(1, len(cms), figsize=(4.8 * len(cms), 4.4))
    for ax, (name, cm) in zip(axes, cms.items()):
        ConfusionMatrixDisplay(cm, display_labels=["Nền (0)", "Tín hiệu (1)"]).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set(title=name, xlabel="Lớp dự đoán", ylabel="Lớp thật")
        ax.grid(False)
    save(fig, "c1_ma_tran_nham_lan.png")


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
    save(fig, "c2_roc.png")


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
    save(fig, "c3_cv.png")


# ----------------------------------------------------------------------------
def main():
    os.makedirs(OUT, exist_ok=True)
    features, X_train, X_test, y_train, y_test = load_split()
    cv_table = run_cv(X_train, y_train)
    test_table, fitted, probas, cms = run_test(X_train, X_test, y_train, y_test)
    plot_confusion(cms)
    plot_roc(y_test, probas)
    plot_cv(cv_table)

    title("ĐỘ QUAN TRỌNG ĐẶC TRƯNG – rừng ngẫu nhiên (top 6)")
    rf = fitted["Rừng ngẫu nhiên"][-1]
    imp = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=False)
    print(imp.head(6).round(4).to_string())
    imp.round(4).to_csv(OUT + "do_quan_trong_dac_trung.csv", header=["importance"], encoding="utf-8-sig")


if __name__ == "__main__":
    main()

