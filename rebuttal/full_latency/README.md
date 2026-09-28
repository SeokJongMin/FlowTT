# FlowTT (#879 rebuttal) — Full-dataset latency re-measurement (rebuttal-7 / Exp22)

Self-contained package of the **full-dataset** embedding-latency experiment run on **RTX 4090**
(Ada, 72 MB L2, CUDA 11.8). Built so a Claude session on another server can read and edit it.

## TL;DR

The earlier 4090 latency numbers (Exp18 / Tab.R7) timed **one randomly sampled 8192-user batch**
on the full-cardinality table, repeated 30×. That risks a non-representative batch. Here we
re-measure over the **entire dataset** — every uniform 8192-user mini-batch, mean of 5 timed
epochs — at dim 32, rank 32,32.

**Result:** the cardinality-scaling thesis holds and one over-claim is corrected.
- **Large-card (Video_Games 137k, Amazon CDs 701k)** — confirmed. FlowTT's full-dataset latency is
  equal to or *faster* than the single-batch number, and FlowTT still beats every method.
- **Small-card (MovieLens-25M, 59k)** — the single batch flattered FlowTT. On the full dataset
  FlowTT (compute-bound) trails EcoRec in **both** inference (1.24 vs 0.83 ms) and training
  (4.21 vs 3.43 ms). This is the small-card regime the paper already concedes.

## Methodology

- **Why it differs:** prior caches (`*_multihot_batch.npz`) read the full raw dataset for the table
  cardinality but kept only ONE sampled 8192-user batch. The new full caches keep **every eligible
  user**; the benchmark iterates over **all** 8192-user mini-batches.
- **Protocol (unchanged from `rebuttal_multihot.py`):** single embedding table at the real full
  cardinality, embedding-only forward (inf) / forward+backward (train), CUDA-event timed, data
  movement excluded (all per-batch tensors pre-staged on the GPU before timing). dim 32, rank 32,32.
  MAX_BAG=256, MINBAG≥10 (amazon), `--drop-last` so every timed batch is exactly 8192 users.
- **Averaging:** mean per-iteration over `--epochs 5` full passes (after `--warmup-epochs 2`).
- **Harness validated:** run on the OLD single-batch cache it reproduces the prior numbers
  (ml25m FlowTT inf 0.93 vs 0.91, train 2.47 vs 2.46) → any delta below is the
  single-batch-vs-full-dataset effect, not a methodology change.

## Results (dim 32, rank 32,32; ms; single sampled batch → FULL dataset)

| dataset (card) | method | inf single→FULL | train single→FULL |
|---|---|---|---|
| MovieLens-25M (59k) | **FlowTT** | 0.91 → **1.24** (+36%) | 2.46 → **4.21** (+71%) |
|  | EcoRec | 0.88 → 0.83 | 3.08 → 3.43 |
|  | EL-Rec | 3.76 → 3.70 | 6.51 → 6.42 |
|  | FBTT | 7.57 → 7.47 | 72.2 → 72.7 |
| Video_Games (137k) | **FlowTT** | 0.52 → **0.52** | 1.25 → **1.02** (−18%) |
|  | EcoRec | 0.75 → 0.76 | 2.45 → 2.85 |
|  | EL-Rec | 0.76 → 0.79 | 3.60 → 3.69 |
|  | FBTT | 1.30 → 1.29 | 11.8 → 12.2 |
| Amazon CDs (701k) | **FlowTT** | 0.76 → **0.72** (−6%) | 1.96 → **1.87** (−4%) |
|  | EcoRec | 1.47 → 1.45 | 6.55 → 5.66 |
|  | EL-Rec | 1.01 → 1.00 | 10.2 → 10.3 |
|  | FBTT | 1.99 → 1.96 | 17.2 → 17.3 |

**FlowTT-vs-EcoRec ratio on FULL data** — inference **0.67× → 1.46× → 2.01×**, training
**0.81× → 2.79× → 3.02×** (monotone in cardinality; small-card ml25m < 1 = FlowTT slower).

Full per-method machine-readable table: [`results.csv`](results.csv).

## Why ml25m flips but the Amazon sets don't

FlowTT is **compute-bound** (cost ∝ distinct prefixes per batch, ~13 MB working set). ml25m has
huge bags (avg 105, 256-capped power users), so the *average* batch carries more distinct work than
the lucky sampled one → +36%/+71%. The baselines are **memory-bound** (rank-insensitive
gather/scatter, ~38 MB) so they barely move (±1–11%). On the Amazon sets bags are small (17, 25) and
the sampled batch was already representative → FlowTT unchanged or faster.

## Files

```
rebuttal_full_latency/
├── README.md                       ← this file
├── results.csv                     ← parsed single-vs-full comparison (all 24 runs)
├── logs/
│   ├── full_dataset_latency.txt    ← raw output, FULL dataset (mean/iter, epoch, peak)
│   ├── single_batch_latency.txt    ← raw output, prior single-batch protocol (for comparison)
│   └── cache_manifest.txt          ← full-cache stats (card / users / batches / avg_bag)
└── scripts/
    ├── build_full_multihot.py      ← builds FULL caches (all eligible users)
    └── rebuttal_latency_full.py    ← full-dataset latency benchmark (all batches, epoch-averaged)
```

Data caches (large, NOT copied here) live on this box at:
`/data1/sjm/{ml25m,amazon_vg,amazon_cds}_multihot_FULL.npz` — see `logs/cache_manifest.txt`.

## Reproduce

```bash
source /home/sjm/anaconda3/etc/profile.d/conda.sh && conda activate ttrec
cd /home/sjm/ttrec/custom_dlrm

# 1. build full caches (all eligible users)  [raw data: /data1/sjm/{ml-25m,amazon_*.jsonl}]
python build_full_multihot.py --dataset ml25m     --out /data1/sjm/ml25m_multihot_FULL.npz
python build_full_multihot.py --dataset amazon_vg --out /data1/sjm/amazon_vg_multihot_FULL.npz
python build_full_multihot.py --dataset amazon_cds --out /data1/sjm/amazon_cds_multihot_FULL.npz

# 2. benchmark one (type × dataset × mode). Add --train for training; omit for inference.
python -m torch.distributed.run --nproc-per-node=1 --master-port=29620 rebuttal_latency_full.py \
  --embedding-type flowtt --embedding-dim 32 --tt-rank 32,32 --drop-last \
  --cache /data1/sjm/amazon_cds_multihot_FULL.npz --log-file rebuttal_results/xarch_lat_FULL.txt
```

Loop `--embedding-type` over `flowtt ecorec elrec fbttrec` and `--cache` over the three datasets,
with/without `--train`, to regenerate the full 24-run matrix.

## Where this lands in the rebuttal docs

- `REBUTTAL_RESULTS.md` → **Exp22** (full write-up + table); Exp18(a) carries a supersede note.
- `REBUTTAL_INDEX.md` → **rebuttal-7** entry; rebuttal-5/-2 ml25m claims cross-referenced.
- `REBUTTAL_SUBMISSION.md` → **Tab.R7** + caption updated to full-dataset numbers.
- `make_rebuttal_pdf.py` → Tab.R7 updated; PDF regenerated (`FlowTT_879_response.pdf`).
