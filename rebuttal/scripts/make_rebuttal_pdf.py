"""Render the rebuttal supplementary PDF: Tables 1-8 and Figures 1-2, referenced by the
≤2000-word response text. Paper-style booktabs tables with a SHORT one-line title only
(interpretation lives in the response prose, not in long captions). One multi-page PDF."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
OUT = "/home/sjm/ttrec/custom_dlrm/FlowTT_879_response.pdf"


def add_table(ax, label, title, col_labels, rows, colw=None, fontsize=9.0,
              bold_cells=None, tbl_top=0.80, cap_y=0.96):
    """Booktabs table (horizontal rules only) with a short one-line title above:
    'Table N. <title>'. bold_cells = {(data_row, col)} to embolden."""
    ax.axis("off")
    bold_cells = bold_cells or set()
    ax.text(0, cap_y, label + ".", fontsize=10, fontweight="bold", transform=ax.transAxes,
            va="top", ha="left")
    # title placed at a fixed x-offset to clear the bold "Table N." label (keep titles short)
    ax.text(0.085, cap_y, title, fontsize=9.5, transform=ax.transAxes,
            va="top", ha="left", wrap=True)
    tbl = ax.table(cellText=rows, colLabels=col_labels, loc="upper left",
                   cellLoc="center", colLoc="center", bbox=[0, 0.0, 1, tbl_top])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fontsize)
    ncol, nrow = len(col_labels), len(rows)
    if colw is None:
        colw = [1.0 / ncol] * ncol
    for (r, c), cell in tbl.get_celld().items():
        cell.set_width(colw[c]); cell.set_height(0.95 / (nrow + 1))
        cell.set_facecolor("white"); cell.set_edgecolor("black")
        cell.visible_edges = "open"; cell.set_linewidth(0.0)
        if r == 0:
            cell.visible_edges = "TB"; cell.set_linewidth(1.1)
            cell.set_text_props(fontweight="bold")
        if r == nrow:
            cell.visible_edges = "B" if cell.visible_edges == "open" else "TB"
            cell.set_linewidth(1.1)
        if r >= 1 and (r - 1, c) in bold_cells:
            cell.set_text_props(fontweight="bold")


with PdfPages(OUT) as pdf:
    # ---------- Page 1 : Table 1 + Table 2 ----------
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.suptitle("FlowTT (Paper #879) — Author Response: Supplementary Tables & Figures",
                 fontsize=13, fontweight="bold", y=0.985)
    fig.text(0.5, 0.957, "RTX A6000, dim 32, rank 32, batch 8192 unless noted (Table 8 = RTX 4090). "
             "See the response text for what each table/figure shows.",
             ha="center", fontsize=8.5, style="italic")

    ax1 = fig.add_axes([0.07, 0.66, 0.86, 0.24])
    add_table(ax1, "Table 1",
              "FlowTT speedup over the best baseline (×) across embedding dim × TT-rank, Meta-240.",
              ["", "d16,r32", "d32,r8", "d32,r16", "d32,r32", "d32,r64", "d64,r32"],
              [["inference", "1.06×", "1.16×", "1.25×", "1.37×", "0.60×", "1.56×"],
               ["training", "1.86×", "2.46×", "2.16×", "1.58×", "0.65×", "1.82×"]],
              colw=[0.16, 0.14, 0.14, 0.14, 0.14, 0.14, 0.14])

    ax2 = fig.add_axes([0.07, 0.30, 0.86, 0.28])
    add_table(ax2, "Table 2",
              "Prefix-sharing statistics on full datasets (batch 8192).",
              ["dataset (vocab)", "reuse ratio (1−U/N)", "avg prefix-group", "prefix-saving"],
              [["Meta-240 (synthetic)", "0.51", "1.17", "0.58"],
               ["Meta-480 (synthetic)", "0.65", "1.19", "0.71"],
               ["Meta-788 (synthetic)", "0.68", "1.24", "0.74"],
               ["MovieLens (59k)", "0.98", "28.0", "0.96"],
               ["Video_Games (137k)", "0.48", "11.1", "0.89"],
               ["Amazon CDs (702k)", "0.22", "13.6", "0.89"]],
              colw=[0.30, 0.26, 0.22, 0.22])
    pdf.savefig(fig); plt.close(fig)

    # ---------- Page 2 : Table 3 + Table 4 ----------
    fig = plt.figure(figsize=(8.27, 11.69))
    ax3 = fig.add_axes([0.07, 0.62, 0.86, 0.30])
    add_table(ax3, "Table 3",
              "Single-GPU end-to-end DLRM training latency per iteration, Meta-788.",
              ["method", "end-to-end / iter", "vs FlowTT"],
              [["FlowTT", "977 ms", "—"], ["EcoRec", "1166 ms", "1.19×"],
               ["EL-Rec", "1338 ms", "1.37×"], ["FBTT", "2008 ms", "2.06×"]],
              colw=[0.30, 0.38, 0.32], bold_cells={(0, 1)})

    ax4 = fig.add_axes([0.07, 0.24, 0.86, 0.30])
    add_table(ax4, "Table 4",
              "4-GPU end-to-end DLRM training latency per iteration, table-wise overlap pipeline.",
              ["method", "tw-pipeline iter wall", "vs FlowTT"],
              [["FlowTT", "1141 ms", "—"], ["EcoRec", "1392 ms", "1.22×"],
               ["EL-Rec", "1674 ms", "1.47×"], ["FBTT", "2450 ms", "2.15×"]],
              colw=[0.30, 0.40, 0.30], bold_cells={(0, 1)})
    pdf.savefig(fig); plt.close(fig)

    # ---------- Page 3 : Table 5 + Table 6 ----------
    fig = plt.figure(figsize=(8.27, 11.69))
    ax5 = fig.add_axes([0.07, 0.62, 0.86, 0.30])
    add_table(ax5, "Table 5",
              "Embedding inference / training latency (ms) on full real traces.",
              ["dataset (vocab, bag)", "FlowTT", "EcoRec", "EL-Rec", "FT/Eco inf·train"],
              [["Amazon CDs (702k, 3.6)", "0.64 / 2.67", "0.88 / 5.38", "0.60 / 4.40", "1.38× · 2.02×"],
               ["Video_Games (137k, 2.2)", "0.57 / 1.33", "0.62 / 3.86", "0.43 / 2.85", "1.09× · 2.89×"],
               ["MovieLens (59k, 154)", "3.98 / 11.59", "2.43 / 8.90", "12.11 / 17.27", "0.61× · 0.77×"]],
              colw=[0.26, 0.165, 0.165, 0.165, 0.205], fontsize=8.5)

    ax6 = fig.add_axes([0.07, 0.26, 0.86, 0.30])
    add_table(ax6, "Table 6",
              "Test AUC on real Criteo: dense vs TT, and FlowTT vs reference TT, with embedding-parameter memory.",
              ["setting", "FlowTT", "ref. TT", "dense", "dense−TT", "emb params TT / dense"],
              [["Criteo Kaggle (10.1M)", "0.7496", "0.7501", "0.7687", "0.019", "21.8 MB / 4.32 GB (198×)"],
               ["Criteo Terabyte (20.6M, full)", "0.7379", "0.7375", "0.7913", "0.053", "28.1 MB / 9.03 GB (321×)"]],
              colw=[0.25, 0.11, 0.11, 0.11, 0.10, 0.32], fontsize=8.5)
    pdf.savefig(fig); plt.close(fig)

    # ---------- Page 4 : Figure 1 (zipf) + Table 7 ----------
    fig = plt.figure(figsize=(8.27, 11.69))
    axz = fig.add_axes([0.12, 0.60, 0.74, 0.30])
    skew = [1.1, 1.5, 2.0, 3.0]
    ft_inf = [10.80, 9.10, 8.54, 9.05]
    grp = [3.20, 3.65, 5.67, 9.82]
    l1, = axz.plot(skew, ft_inf, "o-", color="#c0392b", lw=2, label="FlowTT inference latency")
    axz.set_xlabel("zipf skew  (more skew ⇒ more prefix sharing)")
    axz.set_ylabel("FlowTT inference latency (ms)", color="#c0392b")
    axz.tick_params(axis="y", labelcolor="#c0392b"); axz.set_ylim(8, 11.5)
    axz2 = axz.twinx()
    l2, = axz2.plot(skew, grp, "s--", color="#2980b9", lw=2, label="avg prefix-group size")
    axz2.set_ylabel("avg prefix-group size", color="#2980b9")
    axz2.tick_params(axis="y", labelcolor="#2980b9")
    axz.grid(True, alpha=0.3)
    axz.legend(handles=[l1, l2], loc="upper center", framealpha=0.95)
    fig.text(0.12, 0.555, "Figure 1.", fontsize=10, fontweight="bold", va="top", ha="left")
    fig.text(0.195, 0.555, "FlowTT inference latency (left axis) and average prefix-group size "
             "(right axis) vs zipf skew.", fontsize=9.5, va="top", ha="left")

    ax7 = fig.add_axes([0.07, 0.10, 0.86, 0.30])
    add_table(ax7, "Table 7",
              "End-to-end DLRM training latency per iteration on three full real traces.",
              ["dataset (vocab, bag)", "FlowTT e2e", "EcoRec", "EL-Rec", "emb% step", "FT/Eco"],
              [["Amazon CDs (702k, 3.7)", "10.6 ms", "13.1 ms", "10.4 ms", "17%", "1.23×"],
               ["Video_Games (137k, 2.6)", "10.4 ms", "11.3 ms", "10.1 ms", "16%", "1.09×"],
               ["MovieLens (59k, 148)", "11.8 ms", "11.9 ms", "17.6 ms", "70%", "1.00×"]],
              colw=[0.27, 0.15, 0.13, 0.13, 0.16, 0.16], fontsize=8.5)
    pdf.savefig(fig); plt.close(fig)

    # ---------- Page 5 : Table 8 + Figure 2 ----------
    fig = plt.figure(figsize=(8.27, 11.69))
    ax8 = fig.add_axes([0.07, 0.62, 0.86, 0.30])
    add_table(ax8, "Table 8",
              "Cross-architecture embedding inference / training latency (ms), RTX 4090.",
              ["dataset (vocab, bag)", "FlowTT inf/train", "EcoRec inf/train", "EL-Rec inf/train",
               "FT/Eco inf · train"],
              [["Amazon CDs (702k, 3.6)", "0.48 / 1.62", "0.67 / 2.71", "0.41 / 2.78", "1.39× · 1.67×"],
               ["Video_Games (137k, 2.2)", "0.45 / 1.40", "0.50 / 2.30", "0.31 / 1.79", "1.12× · 1.64×"],
               ["MovieLens (59k, 154)", "1.55 / 5.04", "1.32 / 5.15", "6.42 / 10.27", "0.85× · 1.02×"]],
              colw=[0.22, 0.20, 0.20, 0.19, 0.19], fontsize=8.5)

    axb = fig.add_axes([0.13, 0.20, 0.74, 0.30])
    batch = [8192, 16384, 32768]
    cds_tr, vg_tr = [3.66, 4.43, 5.31], [1.19, 2.30, 3.28]
    cds_du, vg_du = [0.23, 0.34, 0.44], [0.49, 0.60, 0.71]
    x = [0, 1, 2]
    axb.plot(x, cds_tr, "o-", color="#c0392b", lw=2.2, ms=7, label="Amazon CDs (702k)")
    axb.plot(x, vg_tr, "s-", color="#2980b9", lw=2.2, ms=7, label="Video_Games (137k)")
    # dup-reuse annotations: CDs above its (upper) line, VG below its (lower) line, clear of both curves
    for xi, y, du in zip(x, cds_tr, cds_du):
        axb.annotate(f"dup-reuse {du:.2f}", (xi, y), textcoords="offset points", xytext=(0, 12),
                     fontsize=7, color="#c0392b", ha="center", va="bottom")
    for xi, y, du in zip(x, vg_tr, vg_du):
        axb.annotate(f"dup-reuse {du:.2f}", (xi, y), textcoords="offset points", xytext=(0, -14),
                     fontsize=7, color="#2980b9", ha="center", va="top")
    axb.axhline(1.0, color="#888", ls=":", lw=1)
    axb.set_xticks(x); axb.set_xticklabels([str(b) for b in batch])
    axb.set_xlim(-0.35, 2.35)
    axb.set_xlabel("batch size  (larger batch ⇒ more index reuse)")
    axb.set_ylabel("FlowTT / EcoRec training speedup (×)")
    axb.set_ylim(0.6, 6.2)
    axb.grid(True, alpha=0.3); axb.legend(loc="upper left", framealpha=0.95)
    fig.text(0.13, 0.15, "Figure 2.", fontsize=10, fontweight="bold", va="top", ha="left")
    fig.text(0.205, 0.15, "FlowTT / EcoRec training-latency speedup vs batch size on full real traces; "
             "dup-reuse = 1−unique/total (exact-duplicate fraction) annotated.",
             fontsize=9.5, va="top", ha="left")
    pdf.savefig(fig); plt.close(fig)

print("wrote", OUT)
