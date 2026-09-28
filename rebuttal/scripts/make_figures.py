"""Extract Figure 1 (zipf sensitivity) and Figure 2 (batch scaling) as standalone images
(PNG + PDF). Figure 2's dup-reuse annotations are placed clear of both curves.
dup-reuse = 1 - unique/total (exact-duplicate fraction, NOT prefix-based)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans"})
OUT = "/home/sjm/ttrec/custom_dlrm"


def figure1():
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    skew = [1.1, 1.5, 2.0, 3.0]
    ft_inf = [10.80, 9.10, 8.54, 9.05]
    grp = [3.20, 3.65, 5.67, 9.82]
    l1, = ax.plot(skew, ft_inf, "o-", color="#c0392b", lw=2.2, ms=8, label="FlowTT inference latency")
    ax.set_xlabel("zipf skew  (more skew ⇒ more prefix sharing)")
    ax.set_ylabel("FlowTT inference latency (ms)", color="#c0392b")
    ax.tick_params(axis="y", labelcolor="#c0392b"); ax.set_ylim(8, 11.5)
    ax2 = ax.twinx()
    l2, = ax2.plot(skew, grp, "s--", color="#2980b9", lw=2.2, ms=8, label="avg prefix-group size")
    ax2.set_ylabel("avg prefix-group size", color="#2980b9")
    ax2.tick_params(axis="y", labelcolor="#2980b9")
    ax.grid(True, alpha=0.3)
    ax.legend(handles=[l1, l2], loc="upper center", framealpha=0.95)
    ax.set_title("Figure 1.  FlowTT inference latency vs prefix sharing (zipf skew)\n"
                 "batch 8192, dim 32, rank 32, synthetic 32k-row table, RTX A6000",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUT}/FlowTT_879_figure1.png", dpi=200, bbox_inches="tight")
    fig.savefig(f"{OUT}/FlowTT_879_figure1.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote FlowTT_879_figure1.png / .pdf")


def figure2():
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    batch = [8192, 16384, 32768]
    cds_tr, vg_tr = [3.66, 4.43, 5.31], [1.19, 2.30, 3.28]
    cds_du, vg_du = [0.23, 0.34, 0.44], [0.49, 0.60, 0.71]
    x = [0, 1, 2]
    ax.plot(x, cds_tr, "o-", color="#c0392b", lw=2.4, ms=8, label="Amazon CDs (702k)")
    ax.plot(x, vg_tr, "s-", color="#2980b9", lw=2.4, ms=8, label="Video_Games (137k)")
    # CDs (upper line): labels ABOVE; VG (lower line): labels BELOW — clear of both curves
    for xi, y, du in zip(x, cds_tr, cds_du):
        ax.annotate(f"dup-reuse {du:.2f}", (xi, y), textcoords="offset points", xytext=(0, 13),
                    fontsize=8, color="#c0392b", ha="center", va="bottom")
    for xi, y, du in zip(x, vg_tr, vg_du):
        ax.annotate(f"dup-reuse {du:.2f}", (xi, y), textcoords="offset points", xytext=(0, -15),
                    fontsize=8, color="#2980b9", ha="center", va="top")
    ax.axhline(1.0, color="#888", ls=":", lw=1)
    ax.set_xticks(x); ax.set_xticklabels([str(b) for b in batch])
    ax.set_xlim(-0.4, 2.4); ax.set_ylim(0.4, 6.4)
    ax.set_xlabel("batch size  (larger batch ⇒ more index reuse)")
    ax.set_ylabel("FlowTT / EcoRec training speedup (×)")
    ax.grid(True, alpha=0.3); ax.legend(loc="upper left", framealpha=0.95)
    ax.set_title("Figure 2.  FlowTT / EcoRec training-latency speedup vs batch size (full real traces)\n"
                 "dup-reuse = 1−unique/total (exact-duplicate fraction); dim 32, rank 32, RTX A6000",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUT}/FlowTT_879_figure2.png", dpi=200, bbox_inches="tight")
    fig.savefig(f"{OUT}/FlowTT_879_figure2.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote FlowTT_879_figure2.png / .pdf")


if __name__ == "__main__":
    figure1()
    figure2()
