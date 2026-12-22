import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 3 họ thuật toán phân lớp khác nhau
from sklearn.ensemble import RandomForestClassifier # Họ Ensemble (Cây quyết định)
from sklearn.svm import SVC                         # Họ Support Vector Machine
from sklearn.neighbors import KNeighborsClassifier  # Họ Instance-based (Láng giềng)

# Thuật toán gom cụm
from sklearn.cluster import KMeans

import warnings
warnings.filterwarnings('ignore')

if __name__ == '__main__':
    # 1. Tải dữ liệu trực tiếp bằng fetch_openml như gợi ý trong ảnh
    print("Đang tải dữ liệu pendigits từ OpenML...")
    mnist_like = fetch_openml("pendigits", version=1, as_frame=True, parser="liac-arff")
    
    X = mnist_like.data
    y = mnist_like.target.astype(int)  # Đảm bảo nhãn ở dạng số nguyên từ 0-9

    # Chia tập dữ liệu Train / Test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # 2. KHẢO SÁT 3 HỌ THUẬT TOÁN PHÂN LỚP
    models = {
        "Random Forest (Ensemble)": RandomForestClassifier(n_estimators=100, random_state=42),
        "SVM (Kernel-based)": SVC(kernel='rbf', random_state=42),
        "K-Nearest Neighbors (KNN)": KNeighborsClassifier(n_neighbors=5)
    }

    print("\n--- ĐÁNH GIÁ ĐỘ CHÍNH XÁC CỦA ĐỒNG THỜI 3 HỌ THUẬT TOÁN ---")
    best_acc = 0
    best_model_name = ""
    best_model = None

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"|-- {name}: {acc*100:.2f}%")
        
        if acc > best_acc:
            best_acc = acc
            best_model_name = name
            best_model = model

    # 3. ĐỌC MA TRẬN NHẦM LẪN (Dành cho mô hình tốt nhất)
    print(f"\n--- MA TRẬN NHẦM LẪN CHO MÔ HÌNH TỐT NHẤT ({best_model_name}) ---")
    y_pred_best = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_best)
    
    # Hiển thị trực quan Ma trận nhầm lẫn
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', cbar=False)
    plt.title(f'Confusion Matrix - {best_model_name}')
    plt.xlabel('Dự đoán (Predicted)')
    plt.ylabel('Thực tế (Actual)')
    print("(Vui lòng đóng cửa sổ đồ thị Ma trận nhầm lẫn để code tiếp tục chạy phần Gom cụm)")
    plt.show()

    # 4. YÊU CẦU GOM CỤM KHÔNG DÙNG NHÃN (K-Means)
    print("\n--- TIẾN HÀNH GOM CỤM KHÔNG DÙNG NHÃN (K-Means K=10) ---")
    kmeans = KMeans(n_clusters=10, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X)

    # Đối chiếu phân bố giữa cụm tìm được và chữ số thật bằng Bảng chéo (Cross-tabulation)
    comparison_df = pd.DataFrame({'Cluster': cluster_labels, 'True_Digit': y})
    contingency_table = pd.crosstab(comparison_df['Cluster'], comparison_df['True_Digit'])
    
    print("\nBảng đối chiếu Ma trận Cụm (Dòng) vs Chữ số thật (Cột):")
    print(contingency_table)

    # Hiển thị trực quan bảng đối chiếu gom cụm
    plt.figure(figsize=(10, 8))
    sns.heatmap(contingency_table, annot=True, fmt='d', cmap='Greens')
    plt.title('Dự đoán Cụm (Unsupervised) vs Chữ số thật')
    plt.xlabel('Chữ số thật')
    plt.ylabel('Cụm được phân (Cluster ID)')
    plt.show()
