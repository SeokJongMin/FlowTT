"""Render Table 1 (FlowTT speedup over best baseline, Meta-240, batch 8192) as a 3D plot:
x = embedding dimension, y = TT-rank, z = speedup. Two polylines:
  (A) TT-rank fixed at 32, embedding dimension varies (16, 32, 64);
  (B) embedding dim fixed at 32, TT-rank varies (8, 16, 32, 64).
They intersect at (dim=32, rank=32). Inference and training shown in two panels."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np

plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})

# ---- Tab.R1 data (batch 8192) ----
# (A) rank = 32, dim sweep
dimA, rankA = [16, 32, 64], [32, 32, 32]
infA, trnA = [1.06, 1.37, 1.56], [1.86, 1.58, 1.82]
# (B) dim = 32, rank sweep
dimB, rankB = [32, 32, 32, 32], [8, 16, 32, 64]
infB, trnB = [1.16, 1.25, 1.37, 0.60], [2.46, 2.16, 1.58, 0.65]

LBL_A = "TT-rank = 32  (embedding-dim sweep)"
LBL_B = "embedding dim = 32  (TT-rank sweep)"

l2 = np.log2
fig = plt.figure(figsize=(15, 7.0))
panels = [("Inference", infA, infB), ("Training", trnA, trnB)]
for i, (name, mA, mB) in enumerate(panels):
    ax = fig.add_subplot(1, 2, i + 1, projection="3d")
    # z = 1 reference plane (FlowTT == best baseline); axes are log2-transformed
    xx, yy = np.meshgrid([l2(13), l2(72)], [l2(6.5), l2(72)])
    ax.plot_surface(xx, yy, np.ones_like(xx), alpha=0.10, color="gray")
    ax.text(l2(72), l2(6.5), 1.02, "z = 1 (parity)", fontsize=7, color="gray")
    # two polylines (x = log2 dim, y = log2 rank)
    ax.plot(l2(dimA), l2(rankA), mA, "o-", color="#c0392b", lw=2.6, ms=8, label=LBL_A)
    ax.plot(l2(dimB), l2(rankB), mB, "s-", color="#2980b9", lw=2.6, ms=8, label=LBL_B)
    # value labels (offset; red above, blue below)
    for x, y, z in zip(dimA, rankA, mA):
        ax.text(l2(x), l2(y), z + 0.13, f"{z:.2f}", fontsize=8, color="#c0392b", ha="center", fontweight="bold")
    for x, y, z in zip(dimB, rankB, mB):
        ax.text(l2(x), l2(y), z - 0.18, f"{z:.2f}", fontsize=8, color="#2980b9", ha="center", fontweight="bold")
    ax.set_xlabel("embedding dimension (log2 scale)", labelpad=10)
    ax.set_ylabel("TT-rank (log2 scale)", labelpad=10)
    ax.set_zlabel("speedup over best baseline (×)", labelpad=8)
    ax.set_xticks([l2(16), l2(32), l2(64)]); ax.set_xticklabels(["16", "32", "64"])
    ax.set_yticks([l2(8), l2(16), l2(32), l2(64)]); ax.set_yticklabels(["8", "16", "32", "64"])
    zmax = max(max(mA), max(mB))
    ax.set_zlim(0, zmax + 0.5)
    ax.set_title(f"{name} latency speedup", fontsize=12, fontweight="bold", pad=6)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.95)
    ax.view_init(elev=12, azim=-52)

fig.suptitle("Table 1 in 3D — FlowTT speedup over the best baseline vs (embedding dim, TT-rank); "
             "Meta-240, batch 8192, RTX A6000.\nz = 1 plane = parity with baseline; the two lines "
             "cross at dim 32 / rank 32.",
             fontsize=11, fontweight="bold", y=0.99)
fig.subplots_adjust(left=0.02, right=0.98, wspace=0.10, top=0.88, bottom=0.04)
fig.savefig("/home/sjm/ttrec/custom_dlrm/FlowTT_879_tab1_3d.png", dpi=160, bbox_inches="tight")
fig.savefig("/home/sjm/ttrec/custom_dlrm/FlowTT_879_tab1_3d.pdf", bbox_inches="tight")
print("wrote FlowTT_879_tab1_3d.png / .pdf")
