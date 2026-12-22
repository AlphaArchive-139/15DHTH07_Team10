#!/usr/bin/env python3
"""
Thư viện các hàm vẽ biểu đồ dùng chung cho phân tích (EDA) và tổng hợp báo cáo (Bước 8).
Nằm tại: analysis/ve_hinh.py

Chạy trực tiếp để sinh toàn bộ biểu đồ từ thư mục `results/`:
    python analysis/ve_hinh.py
"""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

THU_MUC_GOC = Path(__file__).resolve().parents[1]
if str(THU_MUC_GOC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_GOC))

from experiments.cau_hinh import (  # noqa: E402
    CHE_DO_TRUNG,
    KICH_THUOC_ANH,
    SEED_EDA,
    THU_MUC_HINH,
    THU_MUC_RESULTS,
)

BANG_MAU = ["#5c6bc0", "#78909c", "#29b6f6", "#fbc02d", "#ef6c00"]


def cau_hinh_matplotlib():
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def _luu_va_dong(fig, out_path: Path | None):
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
        print(f"Đã lưu: {out_path}")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# PHẦN 1: CÁC HÀM VẼ EDA DÙNG CHUNG CHO analysis/kham_pha.py (BƯỚC 2)
# --------------------------------------------------------------------------- #
def hinh_1_luoi_anh_mau(anh: np.ndarray, y: np.ndarray, lop: list[str],
                        so_mau: int = 6, seed: int = 42,
                        out_path: Path | None = None) -> str:
    """Loại 1: Lưới ảnh mẫu (Image Grid) theo từng lớp."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(
        len(lop), so_mau,
        figsize=(so_mau * 1.75, len(lop) * 1.8),
        gridspec_kw={"wspace": 0.08, "hspace": 0.14},
    )
    for i, ten_lop in enumerate(lop):
        idx = np.flatnonzero(y == i)
        chon = rng.choice(idx, size=min(so_mau, len(idx)), replace=False)
        for j in range(so_mau):
            ax = axes[i, j]
            if j < len(chon):
                ax.imshow(anh[chon[j]])
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(f"{ten_lop}\n(n={len(idx)})", rotation=0,
                              labelpad=42, va="center", ha="right", fontweight="bold")

    fig.suptitle(f"Hình 1: Lưới ảnh mẫu 5 kiểu thời tiết sau chuẩn hóa 64×64 px (seed={seed})",
                 fontsize=12.5, fontweight="bold", y=0.99)
    _luu_va_dong(fig, out_path)
    return (
        "Hình 1 (Lưới ảnh mẫu): Các lớp thời tiết có sự giao thoa thị giác rõ rệt "
        "(nhiều ảnh `rainy` có nền trời xám giống `cloudy`/`foggy`, trong khi `sunrise` "
        "và `shine` có độ tương phản màu sắc mạnh hơn hẳn)."
    )


def hinh_2_bieu_do_cot_lop(y: np.ndarray, lop: list[str],
                           out_path: Path | None = None) -> str:
    """Loại 2: Biểu đồ cột (Bar Chart) phân bố số lượng ảnh theo lớp."""
    dem = np.bincount(y, minlength=len(lop))
    tong = len(y)
    tb_deu = tong / len(lop)

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    bars = ax.bar(lop, dem, color=BANG_MAU, edgecolor="#263238", linewidth=0.8, width=0.55)
    ax.axhline(tb_deu, color="#c62828", linestyle="--", linewidth=1.2,
               label=f"Mốc cân bằng đều ({tb_deu:.0f} ảnh/lớp)")

    for bar, sl in zip(bars, dem):
        ax.text(bar.get_x() + bar.get_width() / 2, sl + max(dem) * 0.02,
                f"{sl}\n({sl / tong:.1%})", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax.set_ylim(0, max(dem) * 1.18)
    ax.set_xlabel("Nhãn thời tiết (lớp)")
    ax.set_ylabel("Số lượng mẫu (ảnh)")
    ax.set_title(f"Hình 2: Phân bố số lượng ảnh theo lớp (Tổng N = {tong} ảnh)", fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(frameon=False, loc="upper right")

    _luu_va_dong(fig, out_path)
    lop_max, lop_min = lop[int(dem.argmax())], lop[int(dem.argmin())]
    ti_le_lech = dem.max() / dem.min()
    return (
        f"Hình 2 (Biểu đồ cột phân bố lớp): Dữ liệu mất cân bằng nhẹ với `{lop_max}` nhiều nhất "
        f"({dem.max()} ảnh) gấp {ti_le_lech:.2f} lần lớp ít nhất là `{lop_min}` ({dem.min()} ảnh), "
        f"do đó cần chia phân tầng (stratified) và dùng macro-F1 thay vì chỉ nhìn accuracy."
    )


def hinh_3_boxplot_do_sang(do_sang: np.ndarray, y: np.ndarray, lop: list[str],
                           out_path: Path | None = None) -> str:
    """Loại 3: Biểu đồ hộp (Boxplot) độ sáng trung bình theo lớp."""
    nhom = [do_sang[y == i] for i in range(len(lop))]
    trung_vi = [float(np.median(g)) for g in nhom]

    fig, ax = plt.subplots(figsize=(7.8, 4.5))
    bp = ax.boxplot(nhom, tick_labels=lop, patch_artist=True, widths=0.5,
                    medianprops={"color": "#111111", "linewidth": 1.8})
    for patch, color in zip(bp["boxes"], BANG_MAU):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)

    ax.set_xlabel("Nhãn thời tiết (lớp)")
    ax.set_ylabel("Độ sáng trung bình V (đơn vị chuẩn hóa [0, 1])")
    ax.set_title("Hình 3: Phân bố độ sáng trung bình theo từng kiểu thời tiết", fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    _luu_va_dong(fig, out_path)
    idx_foggy = lop.index("foggy")
    idx_sunrise = lop.index("sunrise")
    return (
        f"Hình 3 (Biểu đồ hộp độ sáng): `foggy` có trung vị độ sáng cao nhất ({trung_vi[idx_foggy]:.3f}) "
        f"do màn sương trắng khuếch tán ánh sáng, tách biệt rõ rệt với `sunrise` có trung vị độ sáng "
        f"thấp nhất ({trung_vi[idx_sunrise]:.3f}) vì chụp lúc mặt trời thấp và nhiều vùng tối ngược sáng."
    )


def hinh_4_violin_do_bao_hoa(do_bao_hoa: np.ndarray, y: np.ndarray, lop: list[str],
                           out_path: Path | None = None) -> str:
    """Loại 4: Biểu đồ Violin (Violin Plot) độ bão hòa màu theo lớp."""
    nhom = [do_bao_hoa[y == i] for i in range(len(lop))]
    trung_vi = [float(np.median(g)) for g in nhom]

    fig, ax = plt.subplots(figsize=(7.8, 4.5))
    vp = ax.violinplot(nhom, positions=range(1, len(lop) + 1), showmeans=False,
                       showmedians=True, widths=0.65)
    for body, color in zip(vp["bodies"], BANG_MAU):
        body.set_facecolor(color)
        body.set_edgecolor("#263238")
        body.set_alpha(0.78)
    vp["cmedians"].set_color("#111111")
    vp["cmedians"].set_linewidth(1.8)

    ax.set_xticks(range(1, len(lop) + 1))
    ax.set_xticklabels(lop)
    ax.set_xlabel("Nhãn thời tiết (lớp)")
    ax.set_ylabel("Độ bão hòa màu trung bình S (đơn vị chuẩn hóa [0, 1])")
    ax.set_title("Hình 4: Mật độ phân bố độ bão hòa màu (Saturation) theo lớp", fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    _luu_va_dong(fig, out_path)
    idx_foggy = lop.index("foggy")
    idx_sunrise = lop.index("sunrise")
    idx_shine = lop.index("shine")
    return (
        f"Hình 4 (Biểu đồ violin độ bão hòa): `foggy` bị nén chặt ở vùng bão hòa rất thấp "
        f"(trung vị {trung_vi[idx_foggy]:.3f}, sắc xám nhạt), trái ngược hoàn toàn với `sunrise` "
        f"(trung vị {trung_vi[idx_sunrise]:.3f}) và `shine` ({trung_vi[idx_shine]:.3f}) trải dài ở vùng "
        f"bão hòa cao — lý giải vì sao chỉ 2 đặc trưng (độ sáng, độ bão hòa) đã đủ tách nhóm đáng kể."
    )


def hinh_5_hexbin_kich_thuoc_goc(rong_goc: np.ndarray, cao_goc: np.ndarray,
                                 kich_thuoc_dich: int,
                                 out_path: Path | None = None) -> str:
    """Loại 5: Biểu đồ mật độ lục giác 2D (Hexbin Plot) kích thước ảnh gốc."""
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    w_max = float(np.percentile(rong_goc, 98))
    h_max = float(np.percentile(cao_goc, 98))
    mask = (rong_goc <= w_max) & (cao_goc <= h_max)

    hb = ax.hexbin(rong_goc[mask], cao_goc[mask], gridsize=28, cmap="YlGnBu", mincnt=1)
    cb = fig.colorbar(hb, ax=ax)
    cb.set_label("Mật độ số lượng ảnh (ảnh/ô)")

    gioi_han = max(w_max, h_max)
    ax.plot([0, gioi_han], [0, gioi_han], color="#d32f2f", linestyle="--",
            linewidth=1.2, label="Tỉ lệ vuông 1:1 (Rộng = Cao)")
    ax.axvline(kich_thuoc_dich, color="#ef6c00", linestyle=":", linewidth=1.2,
               label=f"Kích thước đích ({kich_thuoc_dich}×{kich_thuoc_dich} px)")
    ax.axhline(kich_thuoc_dich, color="#ef6c00", linestyle=":", linewidth=1.2)

    ax.set_xlim(0, w_max * 1.03)
    ax.set_ylim(0, h_max * 1.03)
    ax.set_xlabel("Chiều rộng ảnh gốc (pixel)")
    ax.set_ylabel("Chiều cao ảnh gốc (pixel)")
    ax.set_title("Hình 5: Phân bố kích thước ảnh gốc (hiển thị tới phân vị 98%)", fontweight="bold")
    ax.legend(frameon=True, loc="upper right", fontsize=9)

    _luu_va_dong(fig, out_path)
    ti_le_ngang = float((rong_goc > cao_goc).mean() * 100)
    so_kich_thuoc = len(set(zip(rong_goc.tolist(), cao_goc.tolist())))
    return (
        f"Hình 5 (Biểu đồ mật độ kích thước ảnh gốc): Dữ liệu có tới {so_kich_thuoc} kích thước "
        f"khác nhau và {ti_le_ngang:.1f}% là ảnh nằm ngang (Rộng > Cao), nên việc co thẳng về "
        f"{kich_thuoc_dich}×{kich_thuoc_dich} px làm thay đổi tỉ lệ khung hình nhưng giữ trọn bố cục bầu trời."
    )


def hinh_6_scatter_pca_2d(Z_2d: np.ndarray, ti_le_ps: np.ndarray, y: np.ndarray,
                          lop: list[str], out_path: Path | None = None) -> str:
    """Loại 6: Biểu đồ phân tán 2D (Scatter Plot) trên 2 thành phần chính đầu tiên."""
    fig, ax = plt.subplots(figsize=(7.8, 5.2))
    for i, ten_lop in enumerate(lop):
        mask = y == i
        ax.scatter(Z_2d[mask, 0], Z_2d[mask, 1], label=ten_lop, color=BANG_MAU[i],
                   s=22, alpha=0.72, edgecolors="none")

    ax.axhline(0, color="#9e9e9e", linewidth=0.7, linestyle=":")
    ax.axvline(0, color="#9e9e9e", linewidth=0.7, linestyle=":")
    ax.set_xlabel(f"Thành phần chính 1 — PC1 ({ti_le_ps[0]:.1%} phương sai)")
    ax.set_ylabel(f"Thành phần chính 2 — PC2 ({ti_le_ps[1]:.1%} phương sai)")
    ax.set_title(
        f"Hình 6: Phân tán dữ liệu trên mặt phẳng PC1–PC2 (tổng {ti_le_ps.sum():.1%} phương sai)",
        fontweight="bold",
    )
    ax.legend(title="Kiểu thời tiết", frameon=True, loc="best", fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.4)

    _luu_va_dong(fig, out_path)
    return (
        f"Hình 6 (Biểu đồ phân tán PC1–PC2): Hai trục chính đầu tiên đã giữ tới {ti_le_ps.sum():.1%} "
        f"tổng phương sai; các điểm trải thành dải liên tục theo độ sáng/tông màu (PC1) thay vì "
        f"tách thành 5 cụm rời rạc, báo hiệu gom cụm không giám sát sẽ bị trộn mạnh ở vùng giao thoa."
    )


# --------------------------------------------------------------------------- #
# PHẦN 2: CÁC HÀM VẼ TỔNG HỢP TỪ results/ (BƯỚC 8)
# --------------------------------------------------------------------------- #
def _doc_csv(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {path}. Hãy chạy thí nghiệm Bước 6 & 7 trước khi vẽ hình."
        )
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def bo_sung_hinh_eda_cho_web(out_dir: Path):
    """Nếu 4 ảnh EDA dùng cho Web App chưa tồn tại trong `results/hinh/`, tự sinh bằng các hàm EDA ở trên."""
    ten_4_hinh = [
        "eda_phan_bo_lop.png",
        "eda_luoi_anh_mau.png",
        "eda_pca_2d.png",
        "eda_do_sang_bao_hoa.png",
    ]
    if all((out_dir / ten).exists() for ten in ten_4_hinh):
        return

    print("Đang xuất bổ sung 4 biểu đồ EDA vào results/hinh/ để hiển thị trên Web App...")
    from data.tien_xu_ly import chuan_bi
    from models.giam_chieu import pca_gram

    dl = chuan_bi(kich_thuoc=KICH_THUOC_ANH, che_do_trung=CHE_DO_TRUNG)
    X, y, lop, anh = dl["X"], dl["y"], dl["lop"], dl["anh"]

    p_cot = out_dir / "eda_phan_bo_lop.png"
    if not p_cot.exists():
        hinh_2_bieu_do_cot_lop(y, lop, out_path=p_cot)

    p_luoi = out_dir / "eda_luoi_anh_mau.png"
    if not p_luoi.exists():
        hinh_1_luoi_anh_mau(anh, y, lop, so_mau=6, seed=SEED_EDA, out_path=p_luoi)

    p_pca = out_dir / "eda_pca_2d.png"
    if not p_pca.exists():
        pca_res = pca_gram(X, n_components=2)
        Z_2d = (np.asarray(X, dtype=np.float64) - pca_res["mean_"]) @ pca_res["components_"].T
        hinh_6_scatter_pca_2d(Z_2d, pca_res["explained_variance_ratio_"], y, lop, out_path=p_pca)

    p_ds_bh = out_dir / "eda_do_sang_bao_hoa.png"
    if not p_ds_bh.exists():
        rgb = anh.astype(np.float64) / 255.0
        c_max = np.max(rgb, axis=-1)
        c_min = np.min(rgb, axis=-1)
        v_mean = np.mean(c_max, axis=(1, 2))
        with np.errstate(divide="ignore", invalid="ignore"):
            sat = np.where(c_max > 1e-8, (c_max - c_min) / c_max, 0.0)
        s_mean = np.mean(sat, axis=(1, 2))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))
        bp = ax1.boxplot([v_mean[y == i] for i in range(len(lop))], tick_labels=lop, patch_artist=True)
        for patch, color in zip(bp["boxes"], BANG_MAU):
            patch.set_facecolor(color)
            patch.set_alpha(0.8)
        ax1.set_title("Độ sáng trung bình V", fontweight="bold")
        ax1.set_ylabel("Giá trị V [0, 1]")
        ax1.grid(axis="y", linestyle=":", alpha=0.5)

        vp = ax2.violinplot([s_mean[y == i] for i in range(len(lop))], positions=range(1, len(lop) + 1), showmedians=True)
        for body, color in zip(vp["bodies"], BANG_MAU):
            body.set_facecolor(color)
            body.set_alpha(0.78)
        ax2.set_xticks(range(1, len(lop) + 1))
        ax2.set_xticklabels(lop)
        ax2.set_title("Độ bão hòa màu trung bình S", fontweight="bold")
        ax2.set_ylabel("Giá trị S [0, 1]")
        ax2.grid(axis="y", linestyle=":", alpha=0.5)

        fig.tight_layout()
        _luu_va_dong(fig, p_ds_bh)


def ve_bieu_do_tran_chieu(rows: list[dict], out_path: Path):
    """Biểu đồ đối chiếu hạng ma trận đã căn giữa Xc và trần min(n-1, p) theo tỉ lệ mẫu."""
    nhan_x = [r["ty_le_pct"] + f"\n(n={r['n']})" for r in rows]
    tran_lt = [int(r["tran_ly_thuyet"]) for r in rows]
    hang_tt = [int(r["hang_thuc_te"]) for r in rows]
    pc_duong = [int(r["so_pc_var_duong"]) for r in rows]

    x = np.arange(len(rows))
    w = 0.26

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    b1 = ax.bar(x - w, tran_lt, width=w, label="Trần lý thuyết min(n - 1, p)", color="#263238")
    b2 = ax.bar(x, hang_tt, width=w, label="Hạng ma trận căn giữa Xc", color="#1565c0")
    b3 = ax.bar(x + w, pc_duong, width=w, label="Số PC có phương sai > 0", color="#2e7d32")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{int(h)}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(nhan_x)
    ax.set_ylabel("Số chiều / Hạng ma trận")
    ax.set_title(
        "Đối chiếu hạng ma trận đã căn giữa Xc và trần lý thuyết min(n - 1, p)",
        fontweight="bold",
    )
    ax.set_ylim(0, max(tran_lt) * 1.16)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(frameon=True, loc="upper left")

    fig.tight_layout()
    _luu_va_dong(fig, out_path)


def ve_duong_cong_ari_theo_k(rows: list[dict], out_path: Path):
    """Đường cong ARI, NMI và Hệ số bóng theo số chiều k (kèm ± std)."""
    rows_sorted = sorted(rows, key=lambda r: int(r["k"]))
    k_vals = [int(r["k"]) for r in rows_sorted]
    x_idx = np.arange(len(k_vals))

    ari_m = np.array([float(r["ari_mean"]) for r in rows_sorted])
    ari_s = np.array([float(r["ari_std"]) for r in rows_sorted])

    nmi_m = np.array([float(r["nmi_mean"]) for r in rows_sorted])
    nmi_s = np.array([float(r["nmi_std"]) for r in rows_sorted])

    sil_m = np.array([float(r["silhouette_mean"]) for r in rows_sorted])
    sil_s = np.array([float(r["silhouette_std"]) for r in rows_sorted])

    best_idx = int(np.argmax(ari_m))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.0, 7.2), sharex=True)

    ax1.plot(x_idx, ari_m, marker="o", linewidth=2.0, color="#c62828", label="ARI (trung bình ± std)")
    ax1.fill_between(x_idx, ari_m - ari_s, ari_m + ari_s, color="#c62828", alpha=0.16)

    ax1.plot(x_idx, nmi_m, marker="s", linewidth=1.8, linestyle="--", color="#1565c0", label="NMI (trung bình ± std)")
    ax1.fill_between(x_idx, nmi_m - nmi_s, nmi_m + nmi_s, color="#1565c0", alpha=0.14)

    ax1.scatter([best_idx], [ari_m[best_idx]], color="#b71c1c", s=85, zorder=5)
    ax1.annotate(
        f"Đỉnh ARI = {ari_m[best_idx]:.4f}\ntại k = {k_vals[best_idx]}",
        xy=(best_idx, ari_m[best_idx]),
        xytext=(min(best_idx + 0.6, len(k_vals) - 2.2), ari_m[best_idx] + 0.015),
        arrowprops=dict(arrowstyle="->", color="#b71c1c", lw=1.2),
        fontsize=9,
        fontweight="bold",
        color="#b71c1c",
    )

    ax1.set_ylabel("Độ đo khớp nhãn (ARI / NMI)")
    ax1.set_title(
        "Hiệu năng gom cụm k-means trên không gian PCA theo số chiều k (10 lần chạy/cấu hình)",
        fontweight="bold",
    )
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(frameon=True, loc="best")

    ax2.plot(x_idx, sil_m, marker="^", linewidth=2.0, color="#2e7d32", label="Hệ số bóng Silhouette (trung bình ± std)")
    ax2.fill_between(x_idx, sil_m - sil_s, sil_m + sil_s, color="#2e7d32", alpha=0.16)

    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([str(k) for k in k_vals])
    ax2.set_xlabel("Số thành phần chính giữ lại (k)")
    ax2.set_ylabel("Hệ số bóng (Silhouette)")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(frameon=True, loc="best")

    fig.tight_layout()
    _luu_va_dong(fig, out_path)


def ve_thoi_gian_theo_k(rows: list[dict], out_path: Path):
    """Biểu đồ thời gian chạy trung bình của k-means theo số chiều k."""
    rows_sorted = sorted(rows, key=lambda r: int(r["k"]))
    k_vals = [str(r["k"]) for r in rows_sorted]
    x_idx = np.arange(len(k_vals))
    t_m = np.array([float(r["time_mean_s"]) for r in rows_sorted])
    t_s = np.array([float(r["time_std_s"]) for r in rows_sorted])

    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    bars = ax.bar(x_idx, t_m, yerr=t_s, capsize=4, color="#455a64", edgecolor="#263238", alpha=0.9)
    for bar, val in zip(bars, t_m):
        ax.annotate(
            f"{val:.2f}s",
            xy=(bar.get_x() + bar.get_width() / 2, val),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    ax.set_xticks(x_idx)
    ax.set_xticklabels(k_vals)
    ax.set_xlabel("Số thành phần chính giữ lại (k)")
    ax.set_ylabel("Thời gian chạy trung bình (giây)")
    ax.set_title("Chi phí thời gian chạy k-means (n_init=10) theo số chiều PCA k", fontweight="bold")
    ax.set_ylim(0, max(t_m + t_s) * 1.18)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    _luu_va_dong(fig, out_path)


def ve_heatmap_bang_cheo(rows: list[dict], out_path: Path):
    """Heatmap Bảng chéo Cụm × Nhãn thật."""
    header = list(rows[0].keys())
    lop = [col for col in header if col not in ("Cum", "Tong_cum", "Nhan_chiem_uu_the", "Do_thuan_pct")]
    ten_cum = [r["Cum"] for r in rows]
    mat = np.array([[int(r[c]) for c in lop] for r in rows], dtype=np.int64)

    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    im = ax.imshow(mat, cmap="Blues", aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Số lượng ảnh")

    nguong_mau = mat.max() * 0.55
    for i in range(mat.shape[0]):
        tong_hang = max(int(mat[i].sum()), 1)
        for j in range(mat.shape[1]):
            val = mat[i, j]
            pct = val / tong_hang * 100.0
            mau_chu = "white" if val > nguong_mau else "black"
            ax.text(
                j,
                i,
                f"{val}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=mau_chu,
                fontsize=8.5,
                fontweight="bold" if val == mat[i].max() else "normal",
            )

    ax.set_xticks(np.arange(len(lop)))
    ax.set_xticklabels(lop, fontweight="bold")
    ax.set_yticks(np.arange(len(ten_cum)))
    ax.set_yticklabels(ten_cum, fontweight="bold")
    ax.set_xlabel("Nhãn thời tiết thật")
    ax.set_ylabel("Cụm phân hoạch bởi k-means")
    ax.set_title("Bảng chéo Cụm × Nhãn thật (số ảnh và tỷ lệ % theo từng cụm)", fontweight="bold")

    fig.tight_layout()
    _luu_va_dong(fig, out_path)


def main():
    cau_hinh_matplotlib()
    THU_MUC_HINH.mkdir(parents=True, exist_ok=True)

    # Bảo đảm 4 hình EDA cho Web App luôn sẵn sàng trong results/hinh/
    bo_sung_hinh_eda_cho_web(THU_MUC_HINH)

    p_tc = THU_MUC_RESULTS / "tran_chieu.csv"
    p_qk = THU_MUC_RESULTS / "quet_k.csv"
    p_bc = THU_MUC_RESULTS / "bang_cheo_cum_nhan.csv"

    if p_tc.exists():
        ve_bieu_do_tran_chieu(_doc_csv(p_tc), THU_MUC_HINH / "b8_tran_chieu.png")
    else:
        print(f"Bỏ qua b8_tran_chieu.png (chưa có {p_tc})")

    if p_qk.exists():
        rows_qk = _doc_csv(p_qk)
        ve_duong_cong_ari_theo_k(rows_qk, THU_MUC_HINH / "b8_ari_nmi_silhouette_theo_k.png")
        ve_thoi_gian_theo_k(rows_qk, THU_MUC_HINH / "b8_thoi_gian_theo_k.png")
    else:
        print(f"Bỏ qua biểu đồ quét k (chưa có {p_qk})")

    if p_bc.exists():
        ve_heatmap_bang_cheo(_doc_csv(p_bc), THU_MUC_HINH / "b8_heatmap_bang_cheo.png")
    else:
        print(f"Bỏ qua b8_heatmap_bang_cheo.png (chưa có {p_bc})")


if __name__ == "__main__":
    main()
