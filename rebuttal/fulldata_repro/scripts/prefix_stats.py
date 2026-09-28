"""Tab.R2 — real-workload prefix-sharing statistics on FULL datasets (all users, real bags).

For each dataset, averages per-batch (batch 8192) prefix-sharing stats over the full user
pool: dup-reuse (reuse ratio = 1-unique/total), avg prefix-group size, prefix-saving
(reducible fraction of stage-1 work). No GPU needed.

    DATA_ROOT=/data1/sjm python prefix_stats.py
"""
import argparse

import numpy as np
from _common import CACHE
from dlrm_utils import suggested_tt_shapes


def batchstat(idx, off, vocab, bs=8192, maxb=60):
    p = [int(v) for v in suggested_tt_shapes(int(vocab), 3)]
    nU = len(off) - 1
    nb = min(maxb, nU // bs)
    dr, ag, ps, bags = [], [], [], []
    for b in range(nb):
        s, e = int(off[b * bs]), int(off[(b + 1) * bs])
        v = idx[s:e]
        N = len(v)
        uq = np.unique(v)
        U = len(uq)
        P = len(np.unique(uq // p[2]))
        dr.append(1 - U / N)
        ag.append(U / P)
        ps.append(1 - P / U)
        bags.append(N / bs)
    return p, nb, np.mean(bags), np.mean(dr), np.mean(ag), np.mean(ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--log-file", default="results/prefix_stats.txt")
    args = ap.parse_args()
    import os
    os.makedirs(os.path.dirname(args.log_file) or ".", exist_ok=True)
    with open(args.log_file, "w") as f:
        for name, cache in CACHE.items():
            d = np.load(cache)
            idx, off, vocab = d["indices"], d["offsets"], int(d["n_movies"])
            p, nb, bag, dr, ag, ps = batchstat(idx, off, vocab, args.batch)
            line = (f"{name}: vocab={vocab} TTshape={p} batches={nb} avg_bag={bag:.1f} | "
                    f"dup_reuse={dr:.3f} avg_group={ag:.2f} prefix_saving={ps:.3f}\n")
            print(line.strip())
            f.write(line)


if __name__ == "__main__":
    main()
