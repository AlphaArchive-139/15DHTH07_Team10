# ==============================================================================
# ==============================================================================
# BÀI TẬP NHÓM HỌC MÁY - ĐỀ TÀI N01: NHẬN DẠNG CHỮ SỐ VIẾT BẰNG BÚT CẢM ỨNG
# Bộ dữ liệu: UCI Pen-Based Recognition of Handwritten Digits (pendigits)
#
# HƯỚNG DẪN CÀI ĐẶT & CHẠY TRÊN LINUX TERMINAL:
#   1. Cài đặt thư viện:
#      pip install -r requirements.txt
#   2. Chuyển sang Jupyter Notebook (.ipynb):
#      jupytext --to notebook N01_pendigits.py
#   3. Chạy ngầm toàn bộ notebook và lưu kết quả + biểu đồ:
#      jupyter nbconvert --to notebook --execute --inplace N01_pendigits.ipynb
#   4. Mở notebook xem kết quả:
#      jupyter notebook N01_pendigits.ipynb
# ==============================================================================
# ==============================================================================

# %% [markdown]
# # N01. Nhận dạng chữ số viết bằng bút cảm ứng (`pendigits`)
# Notebook này bao gồm trọn vẹn **Bước A** (Thu thập & Trực quan hóa dữ liệu) và **Bước B** (Tiền xử lý, Tương quan, Phân lớp, Gom cụm & Phân tích ma trận nhầm lẫn).

# %%
# ==============================================================================
# 0. IMPORT THƯ VIỆN
# ==============================================================================
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_openml
from sklearn.feature_selection import mutual_info_classif, f_classif
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict, validation_curve
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    silhouette_score, davies_bouldin_score, adjusted_rand_score
)
from sklearn.cluster import KMeans, AgglomerativeClustering

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
plt.rcParams['figure.dpi'] = 120

# %% [markdown]
# ---
# ## PHẦN A. THU THẬP VÀ TRỰC QUAN HÓA DỮ LIỆU (4.0 điểm)

# %%
# ==============================================================================
# A.1: TẢI DỮ LIỆU & ĐỐI CHIẾU KÍCH THƯỚC
# ==============================================================================
d = fetch_openml("pendigits", version=1, as_frame=True, parser="liac-arff")
df = d.frame.copy()
X = d.data.copy()
y = d.target.astype(int).copy()

print("=== A.1. THÔNG TIN KÍCH THƯỚC DỮ LIỆU ===")
print("Kích thước bảng dữ liệu (dòng, cột):", df.shape)
print("Số lượng đặc trưng (X):", X.shape[1])
print("Số lượng mẫu (dòng):", X.shape[0])
print("Các cột đặc trưng:", list(X.columns))
print("Cột nhãn:", d.target.name, "| Các lớp:", sorted(y.unique()))
print("\nLưu ý đối chiếu: Đề tài ghi '250 mẫu chữ số của 44 người viết'.")
print("Thực tế: 250 mẫu LÀ SỐ MẪU CỦA MỖI NGƯỜI VIẾT (44 × ~250 ≈ 10.992 mẫu).")

# %%
# ==============================================================================
# A.2: XEM MÔ TẢ GỐC CỦA BỘ DỮ LIỆU (d.DESCR)
# ==============================================================================
print("=== A.2. MÔ TẢ GỐC (d.DESCR) ===")
print(d.DESCR)

# %%
# ==============================================================================
# A.3: BẢNG KIỂM KÊ DỮ LIỆU & THỐNG KÊ MÔ TẢ
# ==============================================================================
print("=== A.3. BẢNG KIỂM KÊ ===")
inventory = pd.DataFrame({
    'Kiểu dữ liệu': df.dtypes.astype(str),
    'Số giá trị khác nhau': df.nunique(),
    'Số ô khuyết (NaN)': df.isna().sum(),
    'Tỉ lệ khuyết (%)': (df.isna().sum() / len(df) * 100).round(2)
})
print(inventory.to_string())

print("\n=== THỐNG KÊ MÔ TẢ 16 ĐẶC TRƯNG ===")
desc_stats = X.describe().T[['min', '25%', '50%', '75%', 'max', 'mean', 'std']].round(2)
print(desc_stats.to_string())

# %%
# ==============================================================================
# BIỂU ĐỒ 1: TỈ LỆ CÁC LỚP (BAR CHART)
# ==============================================================================
class_counts = y.value_counts().sort_index()
class_pct = (class_counts / len(y) * 100).round(2)

print("\nPhân phối số lượng và tỉ lệ từng chữ số:")
print(pd.DataFrame({'Số mẫu': class_counts, 'Tỉ lệ (%)': class_pct}).to_string())

plt.figure(figsize=(8.5, 4.5))
bars = plt.bar(class_counts.index, class_counts.values, color='steelblue', edgecolor='black')
plt.xticks(range(10))
plt.xlabel("Chữ số (nhãn lớp)")
plt.ylabel("Số lượng mẫu (mẫu)")
plt.title("Biểu đồ 1: Phân phối số lượng mẫu theo 10 chữ số")
for bar, pct in zip(bars, class_pct.values):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 15,
             f"{int(bar.get_height())}\n({pct}%)", ha='center', va='bottom', fontsize=8)
plt.ylim(0, max(class_counts.values) * 1.18)
plt.tight_layout()
plt.show()

# %%
# ==============================================================================
# BIỂU ĐỒ 2: TRỰC QUAN HÓA NÉT BÚT MẪU CỦA 10 CHỮ SỐ (LINE/TRAJECTORY PLOT)
# ==============================================================================
fig, axes = plt.subplots(2, 5, figsize=(12, 5.2))
for digit, ax in enumerate(axes.flat):
    sample = X[y == digit].iloc[0].values
    xs = sample[0::2]  # input1, input3, ..., input15
    ys = sample[1::2]  # input2, input4, ..., input16
    ax.plot(xs, ys, marker='o', color='darkorange', linewidth=2)
    ax.scatter(xs[0], ys[0], color='green', s=60, zorder=5, label='Điểm đầu' if digit == 0 else "")
    ax.scatter(xs[-1], ys[-1], color='red', s=60, zorder=5, label='Điểm cuối' if digit == 0 else "")
    ax.set_title(f"Chữ số {digit}")
    ax.set_xlim(-5, 105)
    ax.set_ylim(-5, 105)
    ax.set_xlabel("Tọa độ x (0-100)", fontsize=7)
    ax.set_ylabel("Tọa độ y (0-100)", fontsize=7)
    ax.tick_params(labelsize=7)
fig.suptitle("Biểu đồ 2: Hình dạng nét bút mẫu của 10 chữ số (nối 8 cặp tọa độ)", fontsize=12)
fig.legend(loc='upper right', fontsize=8)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.show()

# %%
# ==============================================================================
# BIỂU ĐỒ 3: PHÂN PHỐI GIÁ TRỊ CÁC ĐẶC TRƯNG (BOXPLOT)
# ==============================================================================
plt.figure(figsize=(12, 4.5))
sns.boxplot(data=X, palette="Set3")
plt.xticks(rotation=45)
plt.xlabel("Tên đặc trưng (input1,3,.. = x; input2,4,.. = y)")
plt.ylabel("Giá trị tọa độ (đơn vị chuẩn hóa 0-100)")
plt.title("Biểu đồ 3: Biểu đồ hộp (Boxplot) phân phối của 16 đặc trưng tọa độ")
plt.tight_layout()
plt.show()

# %%
# ==============================================================================
# BIỂU ĐỒ 4: MA TRẬN TƯƠNG QUAN (HEATMAP)
# ==============================================================================
corr = X.corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".1f", cmap="coolwarm", vmin=-1, vmax=1,
            square=True, cbar_kws={'label': 'Hệ số tương quan Pearson'})
plt.xlabel("Đặc trưng")
plt.ylabel("Đặc trưng")
plt.title("Biểu đồ 4: Ma trận tương quan giữa 16 đặc trưng tọa độ")
plt.tight_layout()
plt.show()

# %%
# ==============================================================================
# BIỂU ĐỒ 5: MẬT ĐỘ PHÂN PHỐI THEO LỚP (KDE PLOT)
# ==============================================================================
plt.figure(figsize=(10, 4.5))
for digit in range(10):
    sns.kdeplot(X.loc[y == digit, 'input16'], label=f"Số {digit}", linewidth=1.6)
plt.xlabel("Tọa độ y của điểm cuối nét bút - input16 (đơn vị chuẩn hóa 0-100)")
plt.ylabel("Mật độ xác suất")
plt.title("Biểu đồ 5: Phân phối mật độ (KDE) của đặc trưng input16 theo từng chữ số")
plt.legend(ncol=5, fontsize=8, loc='upper center')
plt.tight_layout()
plt.show()

# %%
# ==============================================================================
# BIỂU ĐỒ 6 (BẮT BUỘC): SCATTER PLOT 2D CỦA 2 ĐẶC TRƯNG TỐT NHẤT
# ==============================================================================
f_scores, _ = f_classif(X, y)
mi_scores = mutual_info_classif(X, y, random_state=42)

feat_rank = pd.DataFrame({
    'Đặc trưng': X.columns,
    'ANOVA F-score': np.round(f_scores, 1),
    'Mutual Info': np.round(mi_scores, 3)
}).sort_values(by='ANOVA F-score', ascending=False)

print("\nBảng xếp hạng mức độ phân biệt lớp của 16 đặc trưng (Top 6):")
print(feat_rank.head(6).to_string(index=False))

top1, top2 = feat_rank['Đặc trưng'].iloc[0], feat_rank['Đặc trưng'].iloc[1]
print(f"\n==> 2 đặc trưng có ANOVA F-score cao nhất: {top1} và {top2}")

plt.figure(figsize=(9, 6.5))
sample_idx = df.sample(n=2500, random_state=42).index
sns.scatterplot(
    x=X.loc[sample_idx, top1],
    y=X.loc[sample_idx, top2],
    hue=y.loc[sample_idx],
    palette="tab10",
    alpha=0.6,
    s=22,
    edgecolor=None
)
plt.xlabel(f"Đặc trưng {top1} (đơn vị chuẩn hóa 0-100)")
plt.ylabel(f"Đặc trưng {top2} (đơn vị chuẩn hóa 0-100)")
plt.title(f"Biểu đồ 6: Phân tán 2D của 2 đặc trưng phân biệt tốt nhất ({top1} vs {top2})")
plt.legend(title="Chữ số", bbox_to_anchor=(1.02, 1), loc='upper left')
plt.tight_layout()
plt.show()

# %% [markdown]
# ---
# ## PHẦN B. TIỀN XỬ LÝ, TƯƠNG QUAN VÀ CHỌN THUẬT TOÁN (3.0 điểm)

# %%
# ==============================================================================
# B.1: XỬ LÝ KHUYẾT, NGOẠI LAI & MÃ HÓA HẠNG MỤC
# ==============================================================================
print("\n=== B.1. TIỀN XỬ LÝ DỮ LIỆU ===")
missing_count = X.isna().sum().sum()
print(f"Tổng số ô khuyết trong X: {missing_count} (không xóa/điền bản ghi nào).")

Q1 = X.quantile(0.25)
Q3 = X.quantile(0.75)
IQR = Q3 - Q1
outlier_mask = ((X < (Q1 - 1.5 * IQR)) | (X > (Q3 + 1.5 * IQR))).any(axis=1)
print(f"Số bản ghi ngoài ngưỡng IQR: {outlier_mask.sum()} / {len(X)} ({outlier_mask.mean() * 100:.2f}%)")
print("Quyết định: GIỮ NGUYÊN toàn bộ 10.992 bản ghi vì giá trị chạm biên [0, 100] là hợp lệ đối với tọa độ nét bút.")

cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
print("Các cột hạng mục trong X:", cat_cols, "| Nhãn y đã ở dạng số nguyên (0-9).")

# %%
# ==============================================================================
# B.2: KIỂM TRA CÁC CẶP CỘT CÓ TƯƠNG QUAN |r| > 0.9
# ==============================================================================
print("\n=== B.2. PHÂN TÍCH TƯƠNG QUAN ===")
cols = corr.columns
high_corr_pairs = []
all_pairs = []
for i in range(len(cols)):
    for j in range(i + 1, len(cols)):
        r_val = corr.iloc[i, j]
        all_pairs.append((cols[i], cols[j], r_val))
        if abs(r_val) > 0.9:
            high_corr_pairs.append((cols[i], cols[j], round(r_val, 4)))

if high_corr_pairs:
    print("Các cặp cột có |r| > 0.9:")
    for c1, c2, r_val in high_corr_pairs:
        print(f"  - {c1} và {c2}: r = {r_val}")
else:
    print("Không có cặp cột nào có |r| > 0.9.")
    top5_pairs = sorted(all_pairs, key=lambda x: abs(x[2]), reverse=True)[:5]
    print("Top 5 cặp cột có |r| cao nhất:")
    for c1, c2, r_val in top5_pairs:
        print(f"  - {c1} và {c2}: r = {r_val:.4f}")

# %%
# ==============================================================================
# B.3, B.5, B.7: SO SÁNH 3 HỌ THUẬT TOÁN PHÂN LỚP + CV 5 PHẦN + THỜI GIAN
# ==============================================================================
print("\n=== B.3. SO SÁNH 3 HỌ THUẬT TOÁN PHÂN LỚP (CV PHÂN TẦNG 5 PHẦN) ===")
models = {
    "KNN (k=5)": Pipeline([('scaler', StandardScaler()), ('clf', KNeighborsClassifier(n_neighbors=5))]),
    "Random Forest (100 cây)": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "SVM (RBF, C=10)": Pipeline([('scaler', StandardScaler()), ('clf', SVC(kernel='rbf', C=10, random_state=42))])
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = []

for name, model in models.items():
    t0 = time.perf_counter()
    cv_res = cross_validate(model, X, y, cv=cv, scoring=['accuracy', 'f1_macro'], n_jobs=-1)
    elapsed = time.perf_counter() - t0
    results.append({
        'Mô hình': name,
        'Accuracy (TB ± ĐLC)': f"{cv_res['test_accuracy'].mean():.4f} ± {cv_res['test_accuracy'].std():.4f}",
        'F1-macro (TB ± ĐLC)': f"{cv_res['test_f1_macro'].mean():.4f} ± {cv_res['test_f1_macro'].std():.4f}",
        'Thời gian CV 5-fold (giây)': round(elapsed, 2),
        'acc_mean': cv_res['test_accuracy'].mean()
    })

res_df = pd.DataFrame(results).sort_values(by='acc_mean', ascending=False).drop(columns=['acc_mean'])
print(res_df.to_string(index=False))

# %%
# ==============================================================================
# B.6: ĐƯỜNG CONG KIỂM CHỨNG (VALIDATION CURVE) CHO KNN THEO k
# ==============================================================================
param_range = [1, 3, 5, 7, 11, 15, 21, 31, 51, 75]
knn_pipe = Pipeline([('scaler', StandardScaler()), ('clf', KNeighborsClassifier())])

train_scores, val_scores = validation_curve(
    knn_pipe, X, y,
    param_name="clf__n_neighbors",
    param_range=param_range,
    cv=cv,
    scoring="accuracy",
    n_jobs=-1
)

train_mean, train_std = train_scores.mean(axis=1), train_scores.std(axis=1)
val_mean, val_std = val_scores.mean(axis=1), val_scores.std(axis=1)

plt.figure(figsize=(8.5, 4.8))
plt.plot(param_range, train_mean, marker='o', color='blue', label='Điểm huấn luyện (Train)')
plt.fill_between(param_range, train_mean - train_std, train_mean + train_std, color='blue', alpha=0.1)
plt.plot(param_range, val_mean, marker='s', color='red', label='Điểm kiểm chứng (CV 5-fold)')
plt.fill_between(param_range, val_mean - val_std, val_mean + val_std, color='red', alpha=0.1)
plt.xlabel("Giá trị siêu tham số k (số láng giềng)")
plt.ylabel("Độ chính xác (Accuracy)")
plt.title("Đường cong kiểm chứng của KNN theo số láng giềng k")
plt.legend(loc='lower left')
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()

# %%
# ==============================================================================
# B.4: 2 THUẬT TOÁN GOM CỤM KHÁC NGUYÊN LÝ & ĐÁNH GIÁ NỘI TẠI
# ==============================================================================
print("\n=== B.4. GOM CỤM KHÔNG DÙNG NHÃN ===")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

k_values = range(6, 15)
sil_scores, db_scores = [], []
for k in k_values:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    sil_scores.append(silhouette_score(X_scaled, labels, sample_size=3000, random_state=42))
    db_scores.append(davies_bouldin_score(X_scaled, labels))

fig, ax1 = plt.subplots(figsize=(8.5, 4.5))
ax1.plot(k_values, sil_scores, marker='o', color='teal', label='Silhouette')
ax1.set_xlabel("Số cụm k")
ax1.set_ylabel("Hệ số bóng (Silhouette - càng cao càng tốt)", color='teal')
ax1.tick_params(axis='y', labelcolor='teal')

ax2 = ax1.twinx()
ax2.plot(k_values, db_scores, marker='s', color='coral', label='Davies-Bouldin')
ax2.set_ylabel("Davies-Bouldin (càng thấp càng tốt)", color='coral')
ax2.tick_params(axis='y', labelcolor='coral')
plt.title("Đánh giá nội tại của K-Means theo số cụm k")
fig.tight_layout()
plt.show()

t0 = time.perf_counter()
km10 = KMeans(n_clusters=10, random_state=42, n_init=10).fit(X_scaled)
t_km = time.perf_counter() - t0

idx_sub = df.sample(n=3000, random_state=42).index
X_sub = X_scaled[idx_sub]
y_sub = y.loc[idx_sub]

t0 = time.perf_counter()
agg10 = AgglomerativeClustering(n_clusters=10, linkage='ward').fit(X_sub)
t_agg = time.perf_counter() - t0

print(f"K-Means (k=10, 10.992 mẫu):      Silhouette={silhouette_score(X_scaled, km10.labels_, sample_size=3000, random_state=42):.4f} | DB={davies_bouldin_score(X_scaled, km10.labels_):.4f} | ARI={adjusted_rand_score(y, km10.labels_):.4f} | Thời gian={t_km:.2f}s")
print(f"Agglomerative (k=10, 3.000 mẫu): Silhouette={silhouette_score(X_sub, agg10.labels_):.4f} | DB={davies_bouldin_score(X_sub, agg10.labels_):.4f} | ARI={adjusted_rand_score(y_sub, agg10.labels_):.4f} | Thời gian={t_agg:.2f}s")

# Đối chiếu bảng chéo (crosstab) giữa cụm K-Means và nhãn thật
print("\nBảng chéo (Crosstab) giữa cụm K-Means (k=10) và chữ số thật:")
print(pd.crosstab(y, km10.labels_, rownames=['Chữ số thật'], colnames=['Cụm']).to_string())

# %%
# ==============================================================================
# B.8: MA TRẬN NHẦM LẪN (TRẢ LỜI CÂU HỎI NGHIÊN CỨU RIÊNG)
# ==============================================================================
print("\n=== B.8. PHÂN TÍCH MA TRẬN NHẦM LẪN (SVM RBF) ===")
best_model = models["SVM (RBF, C=10)"]
y_pred = cross_val_predict(best_model, X, y, cv=cv, n_jobs=-1)

cm = confusion_matrix(y, y_pred)
fig, ax = plt.subplots(figsize=(8, 6.5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=range(10))
disp.plot(ax=ax, cmap='Blues', values_format='d', colorbar=True)
plt.title("Ma trận nhầm lẫn - SVM (RBF, C=10) qua CV 5-fold")
plt.xlabel("Nhãn dự đoán")
plt.ylabel("Nhãn thật")
plt.tight_layout()
plt.show()

cm_off = cm.copy()
np.fill_diagonal(cm_off, 0)
errors = [(i, j, cm_off[i, j]) for i in range(10) for j in range(10) if cm_off[i, j] > 0]
errors_sorted = sorted(errors, key=lambda x: x[2], reverse=True)[:5]

print("Top 5 cặp (Nhãn thật -> Dự đoán nhầm) nhiều nhất:")
for true_d, pred_d, cnt in errors_sorted:
    print(f"  - Số {true_d} bị nhầm thành số {pred_d}: {cnt} lần")
