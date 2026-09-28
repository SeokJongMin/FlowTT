# FlowTT (#879 rebuttal) — FULL-dataset reproduction (ALL users, real bags, NO cap)

Self-contained package that reproduces the **A6000 full-dataset experiments** behind
**Tab.R5, Tab.R3b, Tab.R2, and Fig.R3** of the rebuttal. Drop it on the 4090 box (which
already has the datasets and the `custom_dlrm` code) and run `run_all.sh`.

## ⚠️ This is a DIFFERENT protocol from `rebuttal_full_latency/`

| | this package (`rebuttal_fulldata_repro/`) | sibling `rebuttal_full_latency/` (Tab.R7) |
|---|---|---|
| users | **EVERY user** (no MINBAG filter) | active users, MINBAG≥10 (amazon) |
| bag | **real, uncapped** | capped at MAX_BAG=256 |
| resulting avg bag | ml25m **154**, CDs **3.6**, VG **2.2** | ml25m 105, CDs 25, VG 17 |

Both agree qualitatively (FlowTT wins VG/CDs, loses MovieLens — reduction-bound), but the
**operating points differ**. Run THIS to get numbers directly comparable to A6000
Tab.R5/R3b/Fig.R3 (all-users). The active-user/capped numbers are the sibling package.

## TL;DR — what to run

```bash
export DATA_ROOT=/data1/sjm          # 4090 box: raw data + caches live here
export CUDA_VISIBLE_DEVICES=0         # dedicated GPU (avoids the FlowTT-train livelock under contention)
bash run_all.sh                      # builds caches if missing, runs Tab.R2/R5/R3b/Fig.R3
# results land in rebuttal_fulldata_repro/results/{prefix_stats,full_latency,full_e2e,batch_sweep}.txt
```

## Prerequisites

- conda env **`ttrec`** (same as the repo). `run_all.sh` activates it.
- The `custom_dlrm` checkout (for `dlrm_models` / `dlrm_utils`). This package auto-adds it to
  `sys.path` assuming it lives at `<repo>/rebuttal/fulldata_repro/` (repo root = former `custom_dlrm`). If you put it
  elsewhere, set `CUSTOM_DLRM_DIR=/path/to/custom_dlrm`.
- Raw data under `$DATA_ROOT`:
  - `ml-25m/ratings.csv`
  - `amazon_cds.jsonl`, `amazon_vg.jsonl`  (one JSON object per line, fields `user_id`, `parent_asin`)
- `dim 32, tt-rank 32,32` throughout (matches the rebuttal). FlowTT needs the matching prebuilt
  kernel `build_32_32_32/` (auto-builds if missing; needs `MATHDX_ROOT`).

## Files

```
rebuttal_fulldata_repro/
├── README.md                 ← this file
├── run_all.sh                ← orchestrates everything on one GPU
├── results/                  ← outputs land here
└── scripts/
    ├── _common.py            ← DATA_ROOT / CUSTOM_DLRM_DIR resolution, cache paths
    ├── build_full_users.py   ← builds *_full_users.npz (EVERY user, real bag, NO cap)
    ├── prefix_stats.py       ← Tab.R2: per-batch dup-reuse / prefix-group / prefix-saving
    ├── run_full_latency.py   ← Tab.R5: embedding latency, all batches over the full dataset
    ├── run_full_e2e.py       ← Tab.R3b: full-DLRM step, first 8192 users w/ real bags
    └── run_batch_sweep.py    ← Fig.R3: batch-scaling of FlowTT/EcoRec on all-users data
```

## Run pieces individually

```bash
cd scripts                                   # imports resolve from here
export DATA_ROOT=/data1/sjm MKL_THREADING_LAYER=GNU CUDA_VISIBLE_DEVICES=0

# build caches (once; ml25m ~1 min, amazon parse a few min from the 2-3 GB jsonl)
python build_full_users.py --dataset movielens
python build_full_users.py --dataset cds
python build_full_users.py --dataset vg

# Tab.R2 — prefix-sharing statistics (CPU only)
python prefix_stats.py

# Tab.R5 — full-dataset latency (loop type × dataset)
python run_full_latency.py --dataset cds --embedding-type flowtt
python run_full_latency.py --dataset cds --embedding-type ecorec
#   ... over {flowtt,ecorec,elrec} × {cds,vg,movielens}

# Tab.R3b — end-to-end step (single real item table)
python run_full_e2e.py --dataset cds --embedding-type flowtt --n-features 1
#   ... over {flowtt,ecorec,elrec} × {cds,vg,movielens}

# Fig.R3 — batch scaling (all users); compute FlowTT/EcoRec train ratio per batch
python run_batch_sweep.py --dataset cds --embedding-type flowtt --batches 8192,16384,32768
python run_batch_sweep.py --dataset cds --embedding-type ecorec --batches 8192,16384,32768
```

Index dtype is handled automatically (flowtt/fbttrec → int32; ecorec/elrec → long).
EL-Rec may OOM at very large batch on the big tables; that is a baseline limit, not an error.

## Expected A6000 reference numbers (for sanity-checking the 4090 run)

Full datasets, batch 8192, dim 32 rank 32 (ALL users, real bags):

| dataset (vocab, bag) | FlowTT inf/train (ms) | EcoRec inf/train | FlowTT/EcoRec |
|---|---|---|---|
| Amazon CDs (702k, 3.6) | 0.64 / 2.67 | 0.88 / 5.38 | 1.38× / 2.02× |
| Video_Games (137k, 2.2) | 0.57 / 1.33 | 0.62 / 3.86 | 1.09× / 2.89× |
| MovieLens (59k, 154) | 3.98 / 11.59 | 2.43 / 8.90 | 0.61× / 0.77× (reduction-bound) |

E2E (Tab.R3b): FlowTT vs EcoRec — CDs 10.6/13.1 (1.23×), VG 10.4/11.3 (1.09×), ML 11.8/11.9 (tie).
Prefix stats (Tab.R2): dup-reuse CDs 0.22 / VG 0.48 / ML 0.98.
Fig.R3 (FlowTT/EcoRec train, batch 8192→32768): CDs 3.66×→5.31×, VG 1.19×→3.28×.

Numbers should reproduce in **direction/ordering** on the 4090; absolute margins narrow on
the 4090's faster memory (as in Tab.R7). The key qualitative result — FlowTT wins VG/CDs,
MovieLens is reduction-bound — must hold on both GPUs.
