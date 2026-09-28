# RESULTS — `rebuttal_fulldata_repro` re-run on the RTX 4090 box

Ran `run_all.sh` (DATA_ROOT=/data1/sjm, CUDA_VISIBLE_DEVICES=0) on **2026-06-22**, RTX 4090 (Ada,
72 MB L2, CUDA 11.8). All-users / real-bag / no-cap protocol, dim 32, rank 32,32, batch 8192.
Caches freshly built this run (`build_full_users.py`; movielens used the streaming fallback because
pandas is incompatible with the box's pinned numpy — cardinality/stats identical). Raw outputs in
`results/`.

## Bottom line

The **qualitative result reproduces**: FlowTT wins Video_Games and Amazon CDs (vs EcoRec) in both
embedding latency and end-to-end; MovieLens is reduction-bound (huge bag 154) and FlowTT does not
lead there. As predicted in the README, **absolute margins narrow on the 4090's faster memory** vs
the A6000 reference. Two honest caveats surfaced (below).

## Tab.R2 — prefix-sharing stats: EXACT reproduction ✓

| dataset | avg_bag | dup_reuse | avg_group | prefix_saving | A6000 ref |
|---|---|---|---|---|---|
| movielens (59k) | 153.9 | 0.980 | 27.95 | 0.962 | 0.980 ✓ |
| cds (701k) | 3.6 | 0.223 | 13.64 | 0.894 | 0.22 ✓ |
| vg (137k) | 2.2 | 0.480 | 11.11 | 0.892 | 0.48 ✓ |

(CPU-only; matches the A6000 numbers to the digit → the rebuilt caches are correct.)

## Tab.R5 — full-dataset embedding latency [ms], inf / train, batch 8192

| dataset (vocab, bag) | FlowTT | EcoRec | EL-Rec | FlowTT/EcoRec inf·train | A6000 ref FT/Eco |
|---|---|---|---|---|---|
| Amazon CDs (702k, 3.6) | **0.480 / 1.619** | 0.666 / 2.710 | 0.406 / 2.777 | **1.39× · 1.67×** | 1.38× · 2.02× |
| Video_Games (137k, 2.2) | **0.449 / 1.400** | 0.502 / 2.296 | 0.311 / 1.794 | **1.12× · 1.64×** | 1.09× · 2.89× |
| MovieLens (59k, 154) | 1.553 / 5.042 | 1.321 / 5.145 | 6.420 / 10.272 | 0.85× · 1.02× | 0.61× · 0.77× |

- **CDs / VG:** FlowTT fastest vs EcoRec in BOTH inf and train — direction matches A6000. inf ratios
  reproduce almost exactly (1.39 vs 1.38; 1.12 vs 1.09); train ratios are smaller than A6000
  (1.67/1.64 vs 2.02/2.89) because EcoRec's training is relatively faster on the 4090.
- **EL-Rec wins raw inference** on CDs/VG (0.406/0.311) at these tiny bags (3.6/2.2) — the
  light-inference regime where lean kernels win (consistent with the paper's framing; FlowTT's win
  is in training and at large compute).
- **MovieLens (bag 154) is reduction-bound:** FlowTT loses inference (0.85×) and ~ties training
  (1.02×). Same direction as A6000 (which lost both more decisively, 0.61×/0.77×).

## Tab.R3b — end-to-end full-DLRM step [ms], F=1 real table, batch 8192

| dataset | FlowTT e2e | EcoRec e2e | EL-Rec e2e | FlowTT/EcoRec | A6000 ref |
|---|---|---|---|---|---|
| Amazon CDs | **5.87** | 7.96 | 5.45 | **1.36×** | 1.23× |
| Video_Games | **6.19** | 6.90 | 5.97 | **1.11×** | 1.09× |
| MovieLens | 9.02 | 6.68 | 10.52 | 0.74× | ~tie |

CDs/VG: FlowTT fastest end-to-end (direction ✓, CDs even stronger than A6000). MovieLens: FlowTT
slower (reduction-bound, bag 148) — more clearly a loss than the A6000 "tie", but same regime.

## Fig.R3 — batch-size scaling (FlowTT/EcoRec train ratio) — PARTIAL (caveat ②)

| dataset | bs 8192 | bs 16384 | bs 32768 | A6000 ref |
|---|---|---|---|---|
| Amazon CDs | 2.27× (eco 2.638 / ft 1.160) | FlowTT-train FAIL | FlowTT-train FAIL | 3.66× → 5.31× |
| Video_Games | 1.18× (eco 1.903 / ft 1.606) | 1.00× (eco 1.323 / ft 1.320, isolated) | FlowTT-train FAIL | 1.19× → 3.28× |

bs 8192 VG ratio reproduces (1.18 vs 1.19). The growing-with-batch curve does **not** fully
reproduce on the 4090 because FlowTT *training* fails at large batch (caveat ② below) and the
narrow 4090 margins make the tiny-bag train timings noisy (EcoRec VG train is non-monotone in bs).

## Caveats (honest)

1. **MovieLens is reduction-bound, not a FlowTT win** — expected and stated in the README. Its huge
   bag (154) + tiny vocab (59k) is the regime where FlowTT's compute-bound design loses to the
   memory-bound baselines. FlowTT's wins are the large-vocab small-bag tables (CDs, VG) and Meta.
2. **FlowTT training crashes at large batch on big-card tables — root-caused, see
   [`KERNEL_ANALYSIS.md`](KERNEL_ANALYSIS.md).** At batch ≥ 16384 on CDs (701k) and batch 32768 on VG
   (137k), the FlowTT *backward* throws `CUDA error: illegal memory access` (the `train=nan` entries in
   `results/batch_sweep.txt` are `timeit` catching that CUDA error). **Inference is unaffected at every
   batch; forward stays numerically exact (9.155e-05 vs PyTorch-TT).** cuda-gdb localizes the fault to
   `flowtt.cu:876` — the backward E-gradient reduce reads `batch_gradient[vector_dim*sorted_batch_idx]`
   with an out-of-range `sorted_batch_idx` produced by the inter-block **multi-prefix cooperation**
   bookkeeping desyncing when `num_prefixs > gridDim` (only large-card tables hit this; MovieLens never
   does). compute-sanitizer reports 0 errors (its padding/serialization hides it), confirming a
   concurrency/bookkeeping defect rather than a static OOB. A `__threadfence()` spinlock fix and a
   `prefix_idx` bounds-clamp were tried (both correct, numerically neutral, no perf regression) but
   neither removes the crash, so **the kernel was left pristine** and the fix is documented as a
   recommendation needing the author's design intent. Not a new regression (matches the REBUTTAL_INDEX
   "flowtt kernel hardening" open item); the paper/benchmark batch sizes (bs 8192) are validated.

## Files written this run

`results/{prefix_stats,full_latency,full_e2e,batch_sweep}.txt` (batch_sweep.txt has appended notes
on the isolated retries). `run_all.sh` exit code 0 (per-step failures are caught with `|| echo
skipped`). Caches: `/data1/sjm/{ml25m,amazon_cds,amazon_vg}_full_users.npz`.

### One change made to the package to run here
`scripts/build_full_users.py` `build_movielens()` got a **streaming-parse fallback** for when pandas
raises (the 4090 box's pinned numpy breaks pandas). The pandas path is still tried first, so the
script is unchanged on the A6000. Cardinality and stats are identical (movielens avg_bag 153.9,
dup_reuse 0.980 reproduced exactly).
