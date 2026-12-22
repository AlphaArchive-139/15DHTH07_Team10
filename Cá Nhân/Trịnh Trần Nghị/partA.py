"""
Yêu cầu A – Đề D63 (UCI HIGGS): chuẩn bị dữ liệu và khám phá.

Các bước:
    1. Đọc dữ liệu, báo cáo kích thước và kiểu cột.
    2. Bảng kiểm kê chất lượng + đếm bản ghi trùng.
    3. Phát hiện ngoại lai bằng 3 cách: IQR 1,5x, điểm z và z hiệu chỉnh (MAD).
    4. Xử lý: bỏ trùng, điền khuyết bằng trung vị, giữ ngoại lai.
    5. Vẽ 6 biểu đồ và in số liệu để viết nhận xét.

Chạy:  python3 partA.py   (chạy từ thư mục sao cho "../Cá Nhân/" trỏ đúng)
"""
import itertools
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# Cấu hình
# ----------------------------------------------------------------------------
DATA_DIR = "../Cá Nhân/models/"     # thư mục chứa file dữ liệu
OUT = "../Cá Nhân/results/"         # thư mục chứa kết quả (bảng, dữ liệu sạch, hình)
INPUT = DATA_DIR + "BTCN_2033210424.csv"
LABEL = "nhan"
HIGH_LEVEL = ["m_jj", "m_jjj", "m_lv", "m_bb", "m_wbb", "m_wwbb"]
IQR_K = 1.5      # hệ số của quy tắc IQR
Z_LIMIT = 3      # ngưỡng |z|
MZ_LIMIT = 3.5   # ngưỡng |z hiệu chỉnh| (Iglewicz & Hoaglin)
SEED = 0

COLORS = {0: "#4c72b0", 1: "#dd8452"}
NAMES = {0: "Nền (0)", 1: "Tín hiệu Higgs (1)"}


# Đảm bảo in tiếng Việt không lỗi trên Windows (khi chuyển hướng đầu ra ra file)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def title(text):
    print(f"\n{'=' * 78}\n{text}\n{'=' * 78}")


# ----------------------------------------------------------------------------
# 1–2. Đọc dữ liệu và kiểm kê chất lượng
# ----------------------------------------------------------------------------
def load(path):
    df = pd.read_csv(path)
    features = [c for c in df.columns if c != LABEL]
    title("1. ĐỌC DỮ LIỆU")
    print(f"Số hàng, số cột: {df.shape}")
    print(df.dtypes.value_counts().to_string())
    return df, features


def quality_table(df):
    """Bảng kiểm kê: mỗi dòng một cột dữ liệu."""
    title("2. BẢNG KIỂM KÊ CHẤT LƯỢNG (dữ liệu gốc)")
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


# ----------------------------------------------------------------------------
# 3. Phát hiện ngoại lai
# ----------------------------------------------------------------------------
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
    title("3. NGOẠI LAI (sau khi bỏ trùng, chưa điền khuyết)")
    rows = []
    for col in features:
        s = df[col].dropna()
        by_iqr, by_z, by_mz, mad = outlier_masks(s)
        rows.append([col, int(by_iqr.sum()), int(by_z.sum()), int(by_mz.sum()),
                     int((by_iqr & by_z).sum()), int((by_iqr & by_z & by_mz).sum()),
                     round(mad, 4), round(s.skew(), 2)])
    result = pd.DataFrame(rows, columns=["cot", "IQR_1.5", "z_gt_3", "z_hieu_chinh_gt_3.5",
                                         "IQR_va_z", "ca_ba", "MAD", "do_lech_skew"])
    result.to_csv(OUT + "bang_ngoai_lai.csv", index=False, encoding="utf-8-sig")
    print(result.to_string(index=False))
    cols = ["IQR_1.5", "z_gt_3", "z_hieu_chinh_gt_3.5", "IQR_va_z", "ca_ba"]
    print(f"\nTổng theo cột: {result[cols].sum().to_dict()}")
    print(f"Số cột có MAD = 0 (dùng meanAD thay thế): {(result['MAD'] == 0).sum()}")
    return result


# ----------------------------------------------------------------------------
# 4. Xử lý dữ liệu
# ----------------------------------------------------------------------------
def clean_data(df):
    """Bỏ trùng -> điền khuyết bằng trung vị -> giữ nguyên ngoại lai."""
    title("4. XỬ LÝ")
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


# ----------------------------------------------------------------------------
# 5. Biểu đồ
# ----------------------------------------------------------------------------
def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT + name, dpi=130)
    plt.close(fig)


def plot_class_balance(clean):
    counts = clean[LABEL].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([NAMES[k] for k in counts.index], counts.values,
           color=[COLORS[k] for k in counts.index])
    for x, y in enumerate(counts.values):
        ax.text(x, y + 15, f"{y} ({y / len(clean):.1%})", ha="center")
    ax.set(xlabel="Lớp (nhan)", ylabel="Số bản ghi (bản ghi)", title="Phân bố hai lớp")
    save(fig, "h1_phan_bo_lop.png")
    return counts.to_dict()


def plot_histogram(clean):
    s = clean["lepton_pT"]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.hist(s, bins=50, color="#55a868", edgecolor="w")
    ax.set(xlabel="lepton_pT (đã chuẩn hoá, không đơn vị)",
           ylabel="Số bản ghi (bản ghi)", title="Phân phối lepton_pT")
    save(fig, "h2_hist_lepton_pT.png")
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
    save(fig, "h3_box_dac_trung_bac_cao.png")
    return clean.groupby(LABEL)[HIGH_LEVEL].median().round(3).T


def plot_scatter(clean):
    sample = clean.sample(1500, random_state=SEED)
    r = clean["m_wbb"].corr(clean["m_wwbb"])
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for k in (0, 1):
        part = sample[sample[LABEL] == k]
        ax.scatter(part["m_wbb"], part["m_wwbb"], s=8, alpha=0.5,
                   c=COLORS[k], label=NAMES[k])
    ax.set(xlabel="m_wbb (không đơn vị)", ylabel="m_wwbb (không đơn vị)",
           title=f"m_wbb và m_wwbb (r = {r:.2f}, mẫu 1500 điểm)")
    ax.legend()
    save(fig, "h4_scatter_wbb_wwbb.png")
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
    save(fig, "h5_heatmap_tuong_quan.png")
    pairs = {(a, b): abs(corr.loc[a, b]) for a, b in itertools.combinations(features, 2)}
    top = sorted(pairs.items(), key=lambda kv: -kv[1])[:3]
    return {k: round(v, 3) for k, v in top}, sum(v > 0.5 for v in pairs.values()), len(pairs)


def plot_outlier_counts(outliers):
    fig, ax = plt.subplots(figsize=(12, 4.8))
    x = np.arange(len(outliers))
    bars = [("IQR_1.5", "IQR 1,5×", "#8172b2"), ("z_gt_3", "|z| > 3", "#c44e52"),
            ("z_hieu_chinh_gt_3.5", "|z hiệu chỉnh| > 3,5", "#55a868")]
    for i, (col, label, color) in enumerate(bars):
        ax.bar(x + (i - 1) * 0.27, outliers[col], 0.27, label=label, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(outliers["cot"], rotation=90, fontsize=8)
    ax.set(xlabel="Cột đặc trưng", ylabel="Số ngoại lai (bản ghi)",
           title="Số ngoại lai theo ba phương pháp")
    ax.legend()
    save(fig, "h6_ngoai_lai.png")


def make_figures(clean, features, outliers):
    plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})
    title("5. BIỂU ĐỒ – số liệu để viết nhận xét")
    print("H1 số bản ghi mỗi lớp :", plot_class_balance(clean))
    print("H2 lepton_pT          :", plot_histogram(clean))
    print("H3 trung vị theo lớp  :\n", plot_boxplot(clean).to_string())
    print("H4 hệ số tương quan r :", plot_scatter(clean))
    top, n_high, n_pairs = plot_heatmap(clean, features)
    print(f"H5 cặp |r| lớn nhất   : {top}; số cặp |r|>0,5: {n_high}/{n_pairs}")
    plot_outlier_counts(outliers)
    print("H6 xem bảng ngoại lai ở mục 3")


# ----------------------------------------------------------------------------
def main():
    os.makedirs(OUT, exist_ok=True)
    df, features = load(INPUT)
    quality_table(df)
    deduped = df.drop_duplicates().reset_index(drop=True)
    outliers = detect_outliers(deduped, features)
    _, clean = clean_data(df)
    make_figures(clean, features, outliers)


if __name__ == "__main__":
    main()
