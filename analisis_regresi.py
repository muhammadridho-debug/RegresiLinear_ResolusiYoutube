"""
Analisis regresi linier sederhana
Resolusi video (x, piksel tinggi) -> konsumsi data per menit (y, MB/menit)

Cara pakai:
    pip install numpy scipy matplotlib
    python analisis_regresi.py data_pengukuran.csv hasil/

Kolom CSV yang dibutuhkan:
    resolusi_p    : tinggi resolusi dalam piksel (144, 240, 360, 480, 720, 1080)
    durasi_menit  : lama video diputar pada pengukuran itu (menit)
    data_mb       : konsumsi data hasil pengukuran (MB) = bacaan akhir - bacaan awal
(kolom lain, mis. ulangan dan urutan_uji, boleh ada dan akan diabaikan)

Keluaran (di folder hasil/):
    laporan.txt          ringkasan angka + langkah hitung manual (untuk bagian Hasil)
    hasil_regresi.json   semua angka dalam satu berkas
    tabel_ringkas.csv    rata-rata dan simpangan baku per resolusi (Tabel II)
    grafik_regresi.png   diagram pencar + garis regresi (Gambar 2)
    grafik_boxplot.png   boxplot per resolusi (Gambar 1)
    grafik_residual.png  plot residual (pemeriksaan asumsi, Gambar 3)
    tabel_prediksi.csv   terukur vs prediksi model per resolusi (Tabel V)

Pemeriksaan silang di Excel (untuk Y = kolom MB/menit, X = kolom resolusi):
    =SLOPE(Y; X)   =INTERCEPT(Y; X)   =RSQ(Y; X)   =CORREL(X; Y)   =STEYX(Y; X)
"""
import csv
import json
import os
import sys

import numpy as np
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def baca_data(path):
    """Baca CSV. Berhenti dengan pesan jelas jika ada sel kosong atau bukan angka."""
    x, y, baris_data = [], [], []
    with open(path, newline="", encoding="utf-8-sig") as f:
        pembaca = csv.DictReader(f)
        wajib = {"resolusi_p", "durasi_menit", "data_mb"}
        kurang = wajib - set(pembaca.fieldnames or [])
        if kurang:
            sys.exit(f"Kolom wajib tidak ditemukan: {sorted(kurang)}")
        for no, baris in enumerate(pembaca, start=2):  # baris 1 = header
            try:
                res = float(baris["resolusi_p"].strip().replace(",", "."))
                dur = float(baris["durasi_menit"].strip().replace(",", "."))
                mb = float(baris["data_mb"].strip().replace(",", "."))
            except ValueError:
                sys.exit(f"Baris {no}: ada sel kosong atau bukan angka -> {dict(baris)}")
            if dur <= 0:
                sys.exit(f"Baris {no}: durasi_menit harus > 0")
            x.append(res)
            y.append(mb / dur)
            baris_data.append((res, dur, mb))
    if len(x) < 5:
        sys.exit("Data terlalu sedikit (minimal 5 baris, disarankan 30).")
    return np.array(x), np.array(y), baris_data


def regresi(x, y):
    n = len(x)
    xb, yb = x.mean(), y.mean()
    sxx = np.sum((x - xb) ** 2)
    sxy = np.sum((x - xb) * (y - yb))
    syy = np.sum((y - yb) ** 2)
    b1 = sxy / sxx
    b0 = yb - b1 * xb
    yhat = b0 + b1 * x
    res = y - yhat
    sse = np.sum(res ** 2)
    r = sxy / np.sqrt(sxx * syy)
    r2 = 1 - sse / syy
    se = np.sqrt(sse / (n - 2))
    se_b1 = se / np.sqrt(sxx)
    se_b0 = se * np.sqrt(1 / n + xb ** 2 / sxx)
    t1 = b1 / se_b1
    t0 = b0 / se_b0
    p1 = 2 * stats.t.sf(abs(t1), n - 2)
    p0 = 2 * stats.t.sf(abs(t0), n - 2)
    tkrit = stats.t.ppf(0.975, n - 2)
    # pemeriksaan silang dengan SciPy
    lr = stats.linregress(x, y)
    assert np.isclose(lr.slope, b1) and np.isclose(lr.intercept, b0) and np.isclose(lr.rvalue, r)
    return dict(
        n=n, x_bar=xb, y_bar=yb, Sxx=sxx, Sxy=sxy, Syy=syy,
        b0=b0, b1=b1, se_b0=se_b0, se_b1=se_b1, t_b0=t0, t_b1=t1,
        p_b0=p0, p_b1=p1, t_krit=tkrit,
        ci_b1=(b1 - tkrit * se_b1, b1 + tkrit * se_b1),
        r=r, r2=r2, r2_adj=1 - (1 - r2) * (n - 1) / (n - 2),
        SSE=sse, SST=syy, s_e=se, df=n - 2,
        yhat=yhat, residual=res,
    )


def ringkas_per_resolusi(x, y):
    baris = []
    for nilai in sorted(set(x)):
        yy = y[x == nilai]
        sd = yy.std(ddof=1) if len(yy) > 1 else float("nan")
        baris.append((int(nilai), len(yy), yy.mean(), sd))
    return baris


def model_kuadratik(x, y):
    """Model pembanding y = a + b x + c x^2 (hanya untuk membahas kelinieran)."""
    n = len(x)
    koef = np.polyfit(x, y, 2)
    yhat = np.polyval(koef, x)
    sse = np.sum((y - yhat) ** 2)
    sst = np.sum((y - y.mean()) ** 2)
    r2 = 1 - sse / sst
    return dict(c=koef[0], b=koef[1], a=koef[2], r2=r2,
                r2_adj=1 - (1 - r2) * (n - 1) / (n - 3))


def uji_kekurangcocokan(x, y, sse):
    """Uji kekurangcocokan (lack-of-fit): butuh ulangan pada tiap nilai x. Persamaan (9) makalah."""
    n = len(x)
    nilai = sorted(set(x))
    k = len(nilai)
    if k < 3 or n <= k:
        return None
    sspe = sum(np.sum((y[x == v] - y[x == v].mean()) ** 2) for v in nilai)
    sslof = sse - sspe
    f = (sslof / (k - 2)) / (sspe / (n - k))
    p = stats.f.sf(f, k - 2, n - k)
    return dict(k=k, SS_PE=sspe, SS_LOF=sslof, df_LOF=k - 2, df_PE=n - k, F=f, p=p)


def tabel_manual(x, y, h):
    """Tabel III makalah: perhitungan manual memakai rata-rata tiap resolusi (desain seimbang)."""
    nilai = sorted(set(x))
    xg = np.array(nilai, dtype=float)
    yg = np.array([y[x == v].mean() for v in nilai])
    xb, yb = xg.mean(), yg.mean()
    baris = []
    for a, b in zip(xg, yg):
        baris.append((a, b, a - xb, b - yb, (a - xb) ** 2, (a - xb) * (b - yb)))
    sxx = sum(r[4] for r in baris)
    sxy = sum(r[5] for r in baris)
    seimbang = len({int(np.sum(x == v)) for v in nilai}) == 1
    return dict(baris=baris, x_bar=xb, y_bar=yb, Sxx=sxx, Sxy=sxy, b1=sxy / sxx,
                b0=yb - (sxy / sxx) * xb, seimbang=seimbang)


def gambar(x, y, h, ringkas, outdir):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.linewidth": 0.6,
    })
    ticks = [r[0] for r in ringkas]

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.scatter(x, y, s=14, facecolors="none", edgecolors="#555555", linewidths=0.8,
               label="Pengukuran", zorder=2)
    ax.scatter(ticks, [r[2] for r in ringkas], s=22, marker="s", color="#1f4e79",
               label="Rata-rata", zorder=3)
    xs = np.linspace(min(x), max(x), 100)
    ax.plot(xs, h["b0"] + h["b1"] * xs, color="#b03a2e", lw=1.2,
            label=f"Garis regresi ($R^2$ = {format(h['r2'], '.3f').replace('.', ',')})", zorder=1)
    ax.set_xlabel("Resolusi video (piksel tinggi)")
    ax.set_ylabel("Konsumsi data (MB/menit)")
    ax.set_xticks(ticks)
    ax.grid(True, lw=0.3, alpha=0.5)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "grafik_regresi.png"), dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    data_grup = [y[x == t] for t in ticks]
    ax.boxplot(data_grup, widths=0.55,
               medianprops=dict(color="#b03a2e", lw=1.2), flierprops=dict(markersize=3))
    ax.set_xticklabels([str(t) for t in ticks])
    ax.set_xlabel("Resolusi video (piksel tinggi)")
    ax.set_ylabel("Konsumsi data (MB/menit)")
    ax.grid(True, axis="y", lw=0.3, alpha=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "grafik_boxplot.png"), dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    ax.axhline(0, color="#b03a2e", lw=1.0)
    ax.scatter(x, h["residual"], s=14, facecolors="none", edgecolors="#555555", linewidths=0.8)
    ax.set_xlabel("Resolusi video (piksel tinggi)")
    ax.set_ylabel("Residual (MB/menit)")
    ax.set_xticks(ticks)
    ax.grid(True, lw=0.3, alpha=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "grafik_residual.png"), dpi=300)
    plt.close(fig)


def main():
    if len(sys.argv) != 3:
        sys.exit("Pemakaian: python analisis_regresi.py data_pengukuran.csv folder_hasil/")
    path_csv, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)

    x, y, _ = baca_data(path_csv)
    h = regresi(x, y)
    ringkas = ringkas_per_resolusi(x, y)
    kuad = model_kuadratik(x, y) if len(set(x)) >= 4 else None
    sw = stats.shapiro(h["residual"]) if h["n"] >= 3 else None
    lof = uji_kekurangcocokan(x, y, h["SSE"])
    man = tabel_manual(x, y, h)
    gambar(x, y, h, ringkas, outdir)

    # tabel ringkas
    with open(os.path.join(outdir, "tabel_ringkas.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["resolusi_p", "n", "rata_rata_MB_per_menit", "simpangan_baku"])
        for r in ringkas:
            w.writerow([r[0], r[1], f"{r[2]:.4f}", f"{r[3]:.4f}"])

    # tabel prediksi (Tabel V)
    with open(os.path.join(outdir, "tabel_prediksi.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["resolusi_p", "terukur_MB_per_menit", "prediksi_MB_per_menit", "selisih", "prediksi_MB_per_jam"])
        for r in ringkas:
            pred = h["b0"] + h["b1"] * r[0]
            w.writerow([r[0], f"{r[2]:.4f}", f"{pred:.4f}", f"{r[2] - pred:.4f}", f"{pred * 60:.2f}"])

    # json
    keluar = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in h.items()}
    keluar["per_resolusi"] = ringkas
    keluar["kuadratik"] = kuad
    keluar["shapiro_residual"] = {"W": sw.statistic, "p": sw.pvalue} if sw else None
    keluar["kekurangcocokan"] = lof
    keluar["tabel_manual"] = man
    keluar["kenaikan_per_100_piksel"] = 100 * h["b1"]
    with open(os.path.join(outdir, "hasil_regresi.json"), "w", encoding="utf-8") as f:
        json.dump(keluar, f, indent=2, default=float)

    # laporan teks
    L = []
    L.append("=== RINGKASAN DATA ===")
    L.append(f"n = {h['n']}   x_bar = {h['x_bar']:.4f}   y_bar = {h['y_bar']:.4f}")
    L.append("")
    L.append("Tabel II (rata-rata dan simpangan baku per resolusi, MB/menit):")
    for r in ringkas:
        L.append(f"  {r[0]:>5}p  n={r[1]}  rata-rata={r[2]:.4f}  SD={r[3]:.4f}")
    L.append("")
    L.append("=== LANGKAH HITUNG MANUAL (untuk Bagian Hasil) ===")
    L.append(f"Sxx = sum (x - x_bar)^2           = {h['Sxx']:.4f}")
    L.append(f"Sxy = sum (x - x_bar)(y - y_bar)  = {h['Sxy']:.4f}")
    L.append(f"Syy = sum (y - y_bar)^2           = {h['Syy']:.4f}")
    L.append(f"b1 = Sxy / Sxx                    = {h['b1']:.6f}")
    L.append(f"b0 = y_bar - b1 * x_bar           = {h['b0']:.6f}")
    L.append(f"SSE = sum residual^2              = {h['SSE']:.4f}")
    L.append("")
    L.append("Tabel III (hitung manual dengan rata-rata tiap resolusi):")
    L.append("   x_g     y_g    x_g-xb   y_g-yb   (x-xb)^2   (x-xb)(y-yb)")
    for r in man["baris"]:
        L.append("  " + "  ".join(f"{v:>8.3f}" for v in r))
    L.append(f"  x_bar = {man['x_bar']:.4f}  y_bar = {man['y_bar']:.4f}  "
             f"Sxx = {man['Sxx']:.4f}  Sxy = {man['Sxy']:.4f}")
    L.append(f"  b1 = {man['b1']:.6f}  b0 = {man['b0']:.6f}  "
             + ("(sama dengan regresi seluruh data: desain seimbang)" if man["seimbang"]
                else "(PERINGATAN: ulangan tidak sama -> hasil ini TIDAK sama dengan regresi seluruh data)"))
    L.append("")
    L.append("=== HASIL REGRESI ===")
    L.append(f"Model: y_hat = {h['b0']:.4f} + {h['b1']:.6f} x")
    L.append(f"Kenaikan per 100 piksel: {100 * h['b1']:.4f} MB/menit")
    L.append(f"r = {h['r']:.4f}   R^2 = {h['r2']:.4f}   R^2 adj = {h['r2_adj']:.4f}")
    L.append(f"s_e = {h['s_e']:.4f} (db = {h['df']})")
    L.append(f"b1: SE = {h['se_b1']:.6f}   t = {h['t_b1']:.3f}   p = {h['p_b1']:.3g}")
    L.append(f"b1: CI 95% = [{h['ci_b1'][0]:.6f}, {h['ci_b1'][1]:.6f}]  (t krit = {h['t_krit']:.3f})")
    L.append(f"b0: SE = {h['se_b0']:.4f}   t = {h['t_b0']:.3f}   p = {h['p_b0']:.3g}")
    L.append("")
    L.append("=== UJI KEKURANGCOCOKAN (Persamaan 9) ===")
    if lof:
        L.append(f"SS_PE = {lof['SS_PE']:.4f} (db {lof['df_PE']})   SS_LOF = {lof['SS_LOF']:.4f} (db {lof['df_LOF']})")
        L.append(f"F = {lof['F']:.3f}   p = {lof['p']:.3g}   "
                 "(p < 0,05: model linier TIDAK memadai; p >= 0,05: tidak ada bukti ketidaklinieran)")
    else:
        L.append("Tidak dapat dihitung (butuh >= 3 nilai resolusi berbeda dan ulangan pada tiap resolusi).")
    L.append("")
    L.append("=== PEMERIKSAAN ASUMSI ===")
    if sw:
        L.append(f"Shapiro-Wilk residual: W = {sw.statistic:.4f}, p = {sw.pvalue:.3g}  "
                 "(p > 0,05: tidak ada bukti residual menyimpang dari normal)")
    L.append("Lihat grafik_residual.png: residual acak di sekitar 0 (linier, ragam konstan)")
    L.append("atau berpola melengkung/mengembang (asumsi dilanggar -> bahas di keterbatasan).")
    if kuad:
        L.append("")
        L.append("=== MODEL PEMBANDING (kuadratik, hanya untuk pembahasan) ===")
        L.append(f"R^2 linier = {h['r2']:.4f} (adj {h['r2_adj']:.4f})   "
                 f"R^2 kuadratik = {kuad['r2']:.4f} (adj {kuad['r2_adj']:.4f})")
        L.append("Jika R^2 adj kuadratik jauh lebih besar, hubungan cenderung melengkung.")
    teks = "\n".join(L)
    with open(os.path.join(outdir, "laporan.txt"), "w", encoding="utf-8") as f:
        f.write(teks + "\n")
    print(teks)
    print(f"\nBerkas keluaran ada di: {os.path.abspath(outdir)}")


if __name__ == "__main__":
    main()