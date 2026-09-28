# FlowTT Rebuttal — Consolidated Experimental Results

All latency = embedding-only micro-benchmark (`embedding_test/tt_emb_perf.py`), single
RTX A6000, CUDA events, warmup=20, mean of measured iters. Lower = better. "FT/best" =
best baseline latency ÷ FlowTT latency (>1 → FlowTT faster). Platform: RTX A6000
(L2 = 6 MB, 84 SMs), CUDA 12.8, PyTorch 2.8, conda env `ttrec`.

## Exp1 — Generalization across embedding dim & TT rank (Reviewer A.1)

### Meta-240, INFERENCE [ms]
| config (dim,rank) | FlowTT | EcoRec | EL-Rec | FBTT | FT/best |
|---|---|---|---|---|---|
| d16, r32 | 212.0 | 225.7 | 231.8 | 353.1 | 1.06x |
| d32, r8  | 194.8 | 226.4 | 322.2 | 364.1 | 1.16x |
| d32, r16 | 193.8 | 242.4 | 324.4 | 406.7 | 1.25x |
| d32, r32 | 185.7 | 253.7 | 367.9 | 634.9 | 1.37x |
| d32, r64 | (smem-limit) | 455.6 | 585.1 | 2217.6 | — |
| d64, r32 | 225.0 | 351.7 | 649.4 | 985.3 | 1.56x |

### Meta-240, TRAINING [ms]
| config | FlowTT | EcoRec | EL-Rec | FBTT | FT/best |
|---|---|---|---|---|---|
| d16, r32 | 573.3 | 1065.3 | 1125.8 | 4715.8 | 1.86x |
| d32, r8  | 397.4 | 978.7 | 1065.2 | 3502.3 | 2.46x |
| d32, r16 | 463.0 | 1001.3 | 1188.2 | 4180.6 | 2.16x |
| d32, r32 | 760.7 | 1200.1 | 1568.9 | 6283.1 | 1.58x |
| d64, r32 | 828.1 | 1508.2 | 2359.5 | 8035.8 | 1.82x |

### Meta-788 center (d32, r32)
| mode | FlowTT | EcoRec | EL-Rec | FBTT | FT/best | FT vs FBTT |
|---|---|---|---|---|---|---|
| inference | 552.2 | 710.9 | 941.4 | 1497.1 | 1.29x | 2.71x |
| training | 1992.3 | 3586.6 | 3953.1 | 14911.6 | 1.80x | 7.48x |

**Takeaway:** FlowTT is fastest in every working config; the advantage *grows* with
embedding dim (1.06x→1.56x for d16→d64) and TT rank (1.16x→1.37x for r8→r32) — more
embedding compute ⇒ more reuse. r64 over-subscribed shared memory at the default PIPE_STAGES=4;
it runs once PIPE_STAGES is raised to 8 — see Exp9(a).

## Exp3 — Prefix-sharing statistics of real/Meta workloads (Reviewer B.2)
batch = 8192/feature. dup_reuse = 1−unique/total; avg_grp = unique idx per prefix;
prefix_saving = 1−#prefix/#unique; total_saving = 1−#prefix/#lookups.
| dataset | feats | median card | dup_reuse | avg_grp | prefix_saving | total_saving |
|---|---|---|---|---|---|---|
| Meta-240 | 240 | 1.1e5 | 0.507 | 1.17 | 0.145 | 0.579 |
| Meta-480 | 480 | — | 0.650 | 1.19 | 0.158 | 0.705 |
| Meta-788 | 788 | 1.1e5 (max 40M) | 0.679 | 1.24 | 0.196 | 0.742 |
| avazu | 22 | 3 | 0.951 | 10.40 | 0.904 | 0.995 |
| aliccp | 20 | 403 | 0.947 | 9.51 | 0.895 | 0.994 |
| zipf-1.1 | 20 | 32768 | 0.791 | 3.20 | 0.688 | 0.935 |
| zipf-1.5 | 20 | 32768 | 0.934 | 3.65 | 0.726 | 0.982 |
| zipf-2.0 | 20 | 32768 | 0.985 | 5.58 | 0.821 | 0.997 |
| zipf-3.0 | 20 | 32768 | 0.997 | 8.91 | 0.888 | 1.000 |

**Takeaway:** Real Meta workloads expose 58–74% reducible stage-1 contractions, growing
with scale (240→788). zipf sharing rises monotonically with skew.

## Exp2 — Sensitivity to prefix sharing (zipf skew) (Reviewers A.2, B.3)
d32,r32, bs8192. zipf tables are tiny (card 32768) ⇒ overhead-bound for inference.
| skew | FlowTT inf | best base inf | FT/best inf | FlowTT train | FT/best train |
|---|---|---|---|---|---|
| 1.1 | 13.09 | 6.84 (FBTT) | 0.52x | 28.98 | 1.19x |
| 1.5 | 12.56 | 4.40 (FBTT) | 0.35x | 26.26 | 1.36x |
| 2.0 | 10.95 | 5.46 (FBTT) | 0.50x | 21.64 | 1.65x |
| 3.0 | 11.79 | 4.67 (FBTT) | 0.40x | 30.70 | 1.07x |

**Takeaway:** within fixed tiny tables, FlowTT inference improves as skew/sharing rises
(13.1→11.0 ms, 1.1→2.0); training already wins (1.1–1.7x). Crossover: when the absolute
reusable compute is tiny (small tables + few features), FlowTT's grouping/scheduling
overhead is not amortized and lean kernels (FBTT) win inference — see Exp5.

## Exp5a — Real CTR traces (avazu/aliccp), latency (Reviewer C)
d32,r32, bs8192. avazu median card = 3, aliccp = 403 → near-degenerate for TT.
| dataset | mode | FlowTT | EcoRec | EL-Rec | FBTT | FT/best |
|---|---|---|---|---|---|---|
| avazu | inf | 11.70 | 18.38 | 9.22 | 5.34 | 0.46x |
| aliccp | inf | 10.19 | 13.75 | 8.34 | 4.70 | 0.46x |
| avazu | train | 29.86 | 56.14 | 37.92 | 39.99 | 1.27x |
| aliccp | train | 27.87 | 50.41 | 44.89 | 30.45 | 1.09x |

**Takeaway:** On tiny-table public traces FlowTT still wins training and beats EcoRec, but
loses inference to FBTT — the small-workload overhead regime. TT (and FlowTT) target
large industrial tables (Meta: up to 40M rows), not card-3 toy tables.

## Exp4 — End-to-end DLRM: embedding fraction of full forward (Reviewer B.1)
bs8192, synthetic on-device inputs (no data-loader I/O). full DLRM = bottom MLP →
per-feature embeddings → concat → top MLP.
| method | Meta-240 emb_frac | Meta-788 emb_frac |
|---|---|---|
| FlowTT | 97.5% | 97.1% |
| EcoRec | 98.5% | 97.2% |
| EL-Rec | 95.5% | 95.9% |
| FBTT | 99.0% | 97.8% |

**Takeaway:** Embedding lookup is 95–99% of the DLRM forward; the MLP+interaction stages
add only ~3–13 ms. Hence the embedding-stage speedup transfers almost 1:1 to end-to-end:
FlowTT's 1.29x (inf) / 1.80x (train) on Meta-788 ⇒ ~1.28x / ~1.78x end-to-end.

### Real end-to-end training step WITH data pipeline (Criteo Kaggle, 8-worker DataLoader)
Full step timed: DataLoader fetch → H2D → bottom MLP → embeddings → interaction → top MLP →
BCE → backward → optimizer. compute-only = same step with the batch pre-resident on GPU.
| method | e2e step (incl DataLoader) | compute-only | data-pipeline overhead |
|---|---|---|---|
| **FlowTT** | **91.9 ms** | 40.0 ms | 56.5% |
| EcoRec | 94.8 ms | 45.4 ms | 52.1% |
| EL-Rec | 96.0 ms | 39.2 ms | 59.2% |
| FBTT | 96.8 ms | 41.4 ms | 57.2% |

### Same, on FULL Criteo Kaggle (45.8M rows, not a subset)
| method | e2e step | compute-only | data overhead | ~epoch (5594 steps) |
|---|---|---|---|---|
| FlowTT | 109.0 ms | **33.5 ms** | 69.3% | 610 s |
| EcoRec | 108.6 ms | 41.5 ms | 61.8% | 608 s |
| EL-Rec | 109.2 ms | 39.2 ms | 64.1% | 611 s |
| FBTT | 108.7 ms | 41.3 ms | 62.1% | 608 s |

**Takeaway (honest):** FlowTT's embedding/compute advantage is real and persists at full
scale — compute-only 33.5 ms vs 39–42 ms (~20% faster). BUT on Criteo (26 features, tiny
model) the real DataLoader dominates the per-step wall-clock (~65%), so the **end-to-end
step is data-loading-bound and essentially identical (~109 ms) across all methods**: the
embedding speedup does not surface in naive single-GPU wall-clock here. It surfaces where
embedding actually dominates compute — many-table workloads (Meta: 95–99% of forward) — or
when the input pipeline is overlapped/prefetched (standard in production). On the 2M subset
data loading was a smaller ~55% share and FlowTT led end-to-end (91.9 ms vs 94.8–96.8 ms);
at full 45.8M the heavier shuffle/random-access over a 9.5 GB tensor equalizes the wall-clock.

### Meta-788 full DLRM — REAL multi-hot `.pt` loader (authoritative; supersedes the npz attempt)
Real `dlrm_pytorch.py`, real KJT loader (meta is **multi-hot**, avg ≈11.5 idx/sample/feature),
single GPU, full meta-788, d32/tt(32,32), training, `--num-workers 32`, NVTX-profiled.
Embedding = **99.7%** of forward (MLP+interaction ≈ 1 ms).

| method | end-to-end per-iter | embedding fwd (NVTX) | vs FlowTT |
|---|---|---|---|
| **FlowTT** | **1106 ms** | **744 ms** | — |
| EcoRec | 1537 ms | 1127 ms | 1.39× |
| EL-Rec | 1548 ms | 1098 ms | 1.40× |
| FBTT | 1940 ms | 1463 ms | 1.75× |

(embedding-fwd NVTX filled for all 4 from `slogs/rebuttal/prof/realmeta_*.sqlite`
`EmbeddingBagLayer_fwd`: FlowTT 744 / EcoRec 1127 / EL-Rec 1098 / FBTT 1463 ms — FlowTT's embedding
forward is the fastest of all methods, consistent with the per-iter ordering.)

**FlowTT is the fastest method end-to-end on the real multi-hot Meta-788** (1.39× over EcoRec,
1.75× over FBTT; FlowTT embedding fwd 744 ms vs FBTT 1463 ms = 2×), matching the standalone
`tt_emb_perf` ordering and the paper. Embedding dominates (99.7%), so the speedup carries to the
system level.

> **Superseded note:** an earlier attempt cached meta into an npz flattened to one index per
> sample/feature (bag-1). Meta is multi-hot, so that removed ~11.5× of the indices and the prefix
> sharing FlowTT exploits, giving FBTT/EL-Rec ~10–13× less work and wrongly making them look
> fastest. Verified by swapping only the loader in the *same* `tt_emb_perf` harness: FBTT 1531 ms
> (real KJT) vs 113 ms (npz); FlowTT stable (552 vs 459 ms). Always use the real KJT loader for
> meta. (Few-feature single-valued traces like Criteo/avazu ARE genuinely bag-1 — there the
> input pipeline dominates and lean kernels win; see Exp7/B.3.)

## Exp5b — Accuracy: TT (FlowTT) vs dense, and FlowTT vs reference TT (Reviewer C)
(1) Numerical equivalence (`embedding_kernels/flowtt/test_backward.py`): FlowTT forward
vs PyTorch TT reference → allclose=True, max_abs_diff = 9.2e-5 (fp32 noise).
(2) Trained held-out test AUC under a controlled neutral per-index teacher signal
(80/20 split, dim32, r32; adversarial = arbitrary full-rank per-index signal):
| dataset (card) | dense | FlowTT | EcoRec | dense−TT gap | FlowTT−EcoRec |
|---|---|---|---|---|---|
| zipf-2.0 (32768) | 0.7288 | 0.6549 | 0.6562 | 0.073 | −0.001 |
| aliccp (≤804) | 0.6722 | 0.6013 | 0.5959 | 0.071 | +0.005 |
| avazu (≤2e4, med 3) | 0.7187 | 0.7062 | 0.7049 | 0.013 | +0.001 |

**Takeaway:** FlowTT matches the reference TT (EcoRec) within ±0.005 AUC → FlowTT adds
**zero** accuracy change vs standard TT. The dense−TT gap is the inherent TT-rank
compression tradeoff (independent of FlowTT); it shrinks with lower cardinality and is a
worst case here (teacher is deliberately full-rank/incompressible).

## Exp7 — Criteo Kaggle: real large-table CTR trace (Reviewers C.1, B.3)

Criteo Kaggle: 45.8M samples, 26 sparse features, cardinalities up to 10.1M (real signal,
unlike avazu/aliccp whose tables have median cardinality 3/403). Train on a 2M-row
subset (80/20 split), dim32, r32, Adagrad, early-stop on test AUC.

### Accuracy + memory (dense vs TT) — FlowTT trains correctly on real data
| method | best test AUC | peak mem | vs dense AUC | vs reference TT |
|---|---|---|---|---|
| dense (PyTorch) | 0.7687 | 8874 MB | — | — |
| **FlowTT** | **0.7496** | **667 MB** | −0.0191 | matches |
| EcoRec | 0.7501 | 671 MB | −0.0186 | reference |
| EL-Rec | 0.7497 | 703 MB | −0.0190 | reference |

FlowTT converges smoothly (0.736→0.750 over epochs) and lands within 0.0005 AUC of the
reference TT methods, at 13.3x lower embedding memory than dense. The dense−TT gap (0.019)
is the inherent TT-rank compression trade-off, far smaller than on the synthetic teacher
(0.07). NOTE: TT cores need a smaller LR than dense (0.01 vs 0.05); lr 0.05 diverges for
*all* TT methods (FlowTT and EcoRec alike) — not a FlowTT-specific issue.

### Latency on real Criteo indices (26 feats, real index distribution) [ms]
| batch | metric | FlowTT | EcoRec | EL-Rec | FBTT |
|---|---|---|---|---|---|
| 8192 | inference (emb) | 11.41 | 15.66 | 8.75 | 4.24 |
| 8192 | training step | **34.99** | 41.67 | 38.62 | 40.95 |
| 16384 | inference (emb) | 14.43 | 15.70 | 9.71 | 6.35 |
| 32768 | inference (emb) | 15.55 | 15.40 | 12.40 | 12.60 |
| 32768 | training step | 51.24 | 43.43 | 49.87 | 151.64 |

**Takeaway:** With only 26 features, FlowTT's per-call scheduling overhead is less amortized
at *inference* than on many-table Meta (240–788 feats), so a lean kernel (FBTT) leads at
small batch. But FlowTT's inference gap to FBTT shrinks monotonically with batch
(2.7x → 2.3x → 1.23x for bs 8192→16384→32768) — the same batch-scaling trend as in the
paper — and FlowTT beats EcoRec at every batch and wins the training step at bs8192. FBTT
training collapses at bs32768 (152 ms vs FlowTT 51 ms). Embedding is 75–95% of the forward.

## Exp8 — Criteo Terabyte: largest real tables (Reviewer C.1)

Criteo 1TB Terabyte logs (real counts now corrected; cardinalities up to **20.6M**, the
largest real tables; 4.25B rows total). We extract a 3M-row subset of day_0 (real labels,
pos-rate 3%) into Kaggle format and train (80/20 split, dim32, r32, lr 0.01 TT / 0.05 dense).

| method | best test AUC | peak mem | vs dense | vs reference TT |
|---|---|---|---|---|
| dense (PyTorch) | 0.7394 | 18162 MB | — | — |
| **FlowTT** | **0.7289** | **961 MB** | −0.0105 | matches |
| EcoRec | 0.7280 | 966 MB | −0.0114 | reference |
| EL-Rec | 0.7282 | 963 MB | −0.0112 | reference |

Latency on real Terabyte indices (26 feats) [ms]:
| batch | metric | FlowTT | EcoRec | EL-Rec | FBTT |
|---|---|---|---|---|---|
| 8192 | inference (emb) | 11.09 | 22.60 | 8.77 | 6.64 |
| 8192 | training step | 32.84 | 42.86 | 28.03 | 40.75 |
| 32768 | inference (emb) | 16.47 | 17.84 | 13.49 | 12.46 |
| 32768 | training step | 54.32 | 41.60 | 48.45 | 151.03 |

### Full Terabyte day_0 — 195.8M rows (65x the subset; properly trains the 20.6M tables)
Train/eval streamed from CPU (data does not fit on GPU), random 80/20 split, 3 epochs.
On the 3M subset each 20.6M-row table sees ~0.15 lookups/value (undertrained); on full
day_0 it sees ~9.5/value, so the large tables are genuinely trained.
| method | best test AUC | peak mem | train time |
|---|---|---|---|
| dense (PyTorch) | **0.7913** | 17338 MB | 31 min |
| **FlowTT** | **0.7379** | **161 MB** | 41 min |
| EcoRec | 0.7375 | 169 MB | 44 min |

**Takeaway (full vs subset matters):** (1) **FlowTT ties the reference TT** (0.7379 vs
EcoRec 0.7375, Δ=0.0004) — zero accuracy change vs standard TT, confirmed at 195.8M rows.
(2) Full data raises every method's AUC vs the 3M subset (dense 0.739→0.791,
FlowTT 0.729→0.738), and the **dense−TT gap widens from 0.011 (subset) to 0.053 (full)**:
once the 20.6M-row tables are well trained, dense exploits per-index detail that rank-32 TT
cannot represent, so TT's low-rank capacity — not undertraining — becomes the bottleneck
(FlowTT/EcoRec were still rising at the 3-epoch cap, so the gap is an upper bound).
(3) Memory: FlowTT **161 MB vs dense 17.3 GB (≈108x less)** for the embedding tables.

Latency (3M subset, real indices) mirrors Kaggle: FlowTT beats EcoRec at inference (2x at
bs8192) but, with only 26 features, trails the lean FBTT/EL-Rec kernels at inference
(FlowTT's inference sweet spot is many large tables, i.e. Meta); FBTT training collapses at
bs32768 (151 ms vs FlowTT 54 ms).
NOTE: the full 24-day Terabyte (4.25B rows, 1.3 TB) is an MLPerf-scale multi-GPU/multi-hour
job; full day_0 (195.8M rows) is the largest feasible run here and already fully exercises
the tables. FlowTT's model re-execs once to set LD_LIBRARY_PATH, doubling its data-load time
on this huge file (train_time includes that overhead, not kernel time).

## Note on additional datasets
Per the CTR dataset survey, every public CTR benchmark is **few-feature** (Criteo 26,
Avazu 22, iPinYou/Ali-CCP/Taobao/KuaiRand ~20–30). None provides the many-table regime
(240–788 features) that most favors FlowTT's *inference* path; that regime is the synthetic
Meta industrial benchmark (also used by EcoRec). Our evaluation already spans every axis
relevant to an execution-efficiency method — many-table synthetic (Meta-240/480/788),
real large-table (Criteo Kaggle 10.1M, Terabyte 20.6M), real small-table (avazu/aliccp),
and controllable prefix-sharing (zipf 1.1–3.0) — so no further dataset adds new coverage.

## Exp6 — L2-cache sensitivity (Reviewer C, single-platform concern)
FlowTT, d32,r32, varying persisting-L2 budget `FLOWTT_L2_FRAC` × 6 MB (A6000 L2 = 6 MB).
| config | frac 0.0 (0 MB) | frac 0.25 (1.5 MB) | frac 0.5 (3 MB) | frac 0.75 (4.5 MB) |
|---|---|---|---|---|
| Meta-240 inf | 186.7 | 180.1 | 182.8 | rejected by device |
| Meta-788 inf | 526.7 | 556.8 | 511.4 | rejected by device |
| Meta-240 train | 870.4 | 782.2 | 765.6 (−12%) | rejected by device |

**Takeaway:** FlowTT's L2-checkpoint reuse is sensitive to L2 capacity: enabling it gives
up to 3–4% (inference) and ~12% (training) on the A6000. The device caps the persisting
window (frac 0.75 = 4.5 MB → cudaErrorInvalidValue), so the benefit is bounded by
physical L2 — GPUs with larger L2 (e.g., H100 50 MB) have more headroom; smaller-L2 GPUs
less. This directly characterizes architecture sensitivity on a fixed platform.

**Consistency note (FlowTT L2 off vs on, center config d32,r32):**
| config | L2 off | L2 on (frac 0.5) | Δ |
|---|---|---|---|
| Meta-240 inference | 186.7 | 182.8 | −2.1% |
| Meta-788 inference | 526.7 | 511.4 | −2.9% |
| Meta-240 training | 870.4 | 765.6 | −12.0% |
| Meta-788 training | 2003.8 | 1970.1 | −1.7% |
All main latency tables (Exp1/2/5) were measured with L2 **off** (the default build), i.e.
a *conservative* FlowTT; enabling L2 only improves FlowTT (2–12%) and never changes the
method ordering. So the L2 optimization is additive on top of the reported wins.

## Exp9 — New rebuttal-2 findings (PIPE_STAGES, table-wise, real multi-hot)

### (a) Rank 64 IS supported via PIPE_STAGES (Reviewer A.1)
The fused kernel splits TT-core-1's resident buffer into `PIPE_STAGES` pipeline stages
(`b_smem ∝ TT_RANK_1/PIPE_STAGES`, default 4). Rank 64 over-subscribes shared memory at
PIPE_STAGES=4 ("invalid configuration argument"), but **PIPE_STAGES=8 makes rank 64 run** — so
rank 64 is a tunable, not a hard limit. Full rank-64 sweep (d32,r64, all Meta sizes), inf/train [ms]:

| dataset | FlowTT (PS=8) | EcoRec | EL-Rec | FBTT |
|---|---|---|---|---|
| Meta-240 | 722 / 3958 | **434 / 2576** | 581 / 3758 | 2211 / 20768 |
| Meta-480 | 897 / 4835 | **684 / 3458** | 726 / 4770 | 2509 / 24198 |
| Meta-788 | 1555 / 8443 | **1076 / 6004** | 1378 / 8626 | 4986 / — |

**Honest finding:** at rank 64 FlowTT runs (no failures) but is NOT fastest — EcoRec leads, FlowTT
is ~2nd (inference) / mid (training), FBTT far worst. FlowTT's advantage is at the standard
moderate ranks (≤32, where it wins decisively — Exp1); at rank 64 the fused on-chip working set is
largest (PS must rise to 8, adding pipeline overhead), so the reuse benefit is outweighed. Note
PS smaller is better when it fits: rank ≤32 uses PS=4 (FlowTT fastest); rank 64 needs PS≥8.

### (b) FlowTT runs table-wise (tw) pipeline — earlier failure was a harness bug
`--pipeline-type=tw` crashed for FlowTT with "TableWisePipelineConfig missing 2 args"
(`global_batch_size_split`, `local_micro_batch_size_split`). This is a generic bug in
`dlrm_models.py` (the tw branch omitted fields the `bw` branch has) — it failed for **every**
embedding type, not FlowTT. Fixed; FlowTT now runs tw (4-GPU Meta-240, 477 ms/iter). So FlowTT
supports all three distributed pipelines (wo/bw/tw); the earlier "FlowTT can't do tw" was wrong.

### (c) Real multi-hot CTR dataset — MovieLens-25M (Reviewer B.3 / multi-hot generality)
Each user's rating history = a multi-hot bag over the 59,047-movie table (avg bag 105,
861k indices/batch over 8192 users). Single-table embedding latency:
| method | inference | training | peak (train) |
|---|---|---|---|
| **FlowTT** | 1.73 ms | **4.40 ms** | 41 MB |
| EcoRec | **1.42 ms** | 5.22 ms | 101 MB |
| EL-Rec | 6.94 ms | 10.71 ms | 337 MB |
| FBTT | 15.37 ms | 138.83 ms | 395 MB |

**Takeaway:** on real multi-hot data the reuse methods (FlowTT, EcoRec) beat the lean kernels by
9–32× — the opposite of bag-1 traces (Criteo/avazu, where FBTT wins). FlowTT wins training, ties
EcoRec on inference, lowest memory. Confirms the prefix-reuse advantage is real off-synthetic;
FlowTT's edge over EcoRec widens at Meta scale (many tables, cardinality to 40M).

## Measurement-methodology validation (concurrent vs sequential)
The embedding-only latency sweeps (Exp1/2/5/9, MovieLens) ran 4 methods **concurrently, one per
dedicated GPU** (4-GPU job queue). To rule out cross-job bias (shared CPU/disk/host-bandwidth),
we re-ran key comparisons **sequentially (one method at a time, single GPU, others idle)**:

| Meta-240 d32r32 inf [ms] | concurrent | sequential |
|---|---|---|
| FlowTT | 185.7 | 194.7 |
| EcoRec | 253.7 | 252.0 |
| EL-Rec | 367.9 | 365.3 |
| FBTT | 634.9 | 629.1 |

| MovieLens inf / train [ms] | concurrent | sequential |
|---|---|---|
| FlowTT | 1.73 / 4.40 | 1.67 / 4.41 |
| EcoRec | 1.42 / 5.22 | 1.40 / 5.31 |
| EL-Rec | 6.94 / 10.71 | 6.84 / 10.66 |
| FBTT | 15.37 / 138.8 | 15.46 / 139.2 |

Differences are ≤5% (within run-to-run noise) with identical ordering — concurrency did NOT bias
the comparison (GPU compute is per-GPU isolated; data loading is outside the CUDA-event timing).
NB: this applies to GPU-event latency. Wall-clock end-to-end measurements that include the data
pipeline WERE re-run sequentially (the parallel `e2e_pipeline` run showed CPU-contention artifacts).
The 4-GPU full-DLRM runs (wo/tw) were inherently sequential (each uses all 4 GPUs).

## Exp10 — FlowTT optimization ablation on REAL multi-hot (MovieLens-25M)
Single 59k-movie table, avg bag 105, sequential single-GPU. Decomposes FlowTT's speedup:
| variant | inference (ms) | training (ms) |
|---|---|---|
| flowtt_no_optim (naive TT gather) | 2.09 | 4.96 |
| flowtt_no_dedup (no exact dedup) | 2.52 | — |
| flowtt_unique_only (exact dedup only) | 1.88 | 5.15 |
| flowtt_pt_ws (+persistent-thread/work-steal) | 1.82 | 4.32 |
| **flowtt (full: +prefix-reuse +L2)** | **1.78** | **4.31** |

**Takeaway:** every optimization contributes; exact dedup gives the first chunk (multi-hot has
repeated indices), PT/work-steal the next, L2 a small final bit. Removing dedup is the worst (2.52)
— confirming dedup/reuse is the core lever on multi-hot data. On a single moderate (59k) table the
total gap is ~15% (no_optim→full); it widens at Meta scale (788 tables, card to 40M).

## Exp11 — PIPE_STAGES (on-chip tiling factor) lets rank 64 fit (raw-sourced facts only)
The fused kernel tiles TT-core-1's resident buffer into PIPE_STAGES stages
(`b_smem ∝ TT_RANK_1/PIPE_STAGES`, default 4). **Raw-verified:** at rank 64 the default PS=4
over-subscribes shared memory and the kernel aborts ("invalid configuration argument",
`meta240_orchestrator.log` d32,r64 flowtt exit=1); **raising the tiling factor to PS=8 makes rank
64 run — 701 ms** (`embedding_test/slogs/ps8_r64.txt` = 701.185 ms). This is the only basis for the
"rank 64 runs" claim and it is sound: rank 64 is supported once the on-chip buffer is tiled finely
enough to fit per-SM shared memory.

> **Removed (unsubstantiated):** an earlier version of this table listed a MovieLens rank-32 PS
> sweep (PS2 2.92 / PS4 1.81 / PS8 1.89 ms) and a rank-64 PS16 = 661 ms. **No raw log produces any
> of these numbers** (audit, 2026-06-20), so they are retracted. The submission does NOT rely on
> them — it argues rank 64 conceptually (finer on-chip tiling) and cites only the verified 701 ms.
> At rank 64 FlowTT is in any case not the fastest method (Exp9a: EcoRec 434 ms leads), so rank 64
> is outside FlowTT's winning regime regardless of PS tuning.

## Exp12 — Large-cardinality real multi-hot (Amazon CDs_and_Vinyl, 701k items)
Real Amazon-Reviews-2023; each user's review history = a multi-hot bag over the 701,673-item
table (avg bag 25, 8192 users). 12× MovieLens's cardinality. Single-table latency [ms]:
| method | inference | training | peak (train) |
|---|---|---|---|
| **FlowTT** | **2.11** | **5.28** | 173 MB |
| EL-Rec | 2.32 | 23.69 | 2090 MB |
| FBTT | 4.55 | 33.91 | 379 MB |
| EcoRec | 9.47 | 15.33 | 136 MB |

**Takeaway:** at LARGE cardinality (701k), FlowTT is fastest at BOTH inference (2.1 ms vs EcoRec
9.5 = **4.5×**, FBTT 4.6 = 2.2×) and training (5.3 ms vs EcoRec 15.3 = **2.9×**, FBTT 33.9 = 6.4×).
This contrasts with moderate-card MovieLens (59k) where FlowTT≈EcoRec — **FlowTT's advantage GROWS
with cardinality on real multi-hot data**, and EcoRec scales worst (slowest inference at 701k). This
directly answers the "real multi-hot only moderate-cardinality" concern: at large real cardinality
FlowTT wins decisively, consistent with its decisive Meta-788 (card to 40M) wins.

## Exp13 — Accuracy vs TT rank on FULL Criteo Kaggle (does rank close the dense-TT gap?)
Full Criteo (45.8M rows, CPU-streamed, train to convergence), dense vs flowtt at each rank:
| method | best test AUC | peak mem |
|---|---|---|
| dense (PyTorch) | **0.8047** | 8356 MB |
| flowtt rank 16 | ~0.750 (≈ 2M-subset value; full-data run crashed at low rank) | — |
| flowtt rank 32 | 0.7527 @ep4 (converged) | 157 MB |
| flowtt rank 64 | **≥0.7550** @ep7, still rising (run killed mid-training, not converged) | — |

(2M-subset cross-check: flowtt r8 0.7500, r16 0.7499, r32 0.7492 — flat across rank.)
(Source note: r32 from `acc_ranksweep.txt` (best 0.7527@ep4, early-stopped). r64 from
`slogs/rebuttal/acc_rs_ft_r64.run` — monotone 0.7471→0.7550 over ep0–7 then SIGKILL; 0.7550 is a
lower bound, not the converged best. The earlier "0.7522" was its ep3 value and is retracted.)

**Honest finding (corrects an earlier claim):** increasing TT rank from 8→64 does **NOT** close the
dense−TT gap on Criteo — flowtt AUC stays ~0.75 (r32 0.7527, r64 ≥0.7550) vs dense 0.8047 (gap
~0.05, matching full Terabyte's 0.053): r32→r64 moves AUC only +0.002, nowhere near closing a 0.05
gap. So the gap is **not rank-limited**; it is the inherent vanilla-TT-vs-dense
representational gap. TT-Rec reports this gap is closed by its *initialization (sampled Gaussian) +
LFU cache* recipe (which we did not apply), NOT by raising rank. We therefore retract "higher rank
narrows the gap" and instead attribute closure to TT-Rec's init+cache. (Robustness note: flowtt
rank 8/16 crash on full Criteo — degenerate small-cardinality features (card 3) at low rank — a
kernel-hardening item; rank 32/64 are fine.)

## Exp14 — TT-Rec init+cache closes the dense−TT accuracy gap (Reviewer C.1, item-1)
The dense−TT gap (Exp8/13) is a TT *recipe* issue, not a FlowTT one. TT-Rec's recipe =
sampled-Gaussian init + a software LFU cache storing the hottest rows UNCOMPRESSED (full-rank
trainable). **Both are already implemented in the FBTT kernel** (`embedding_kernels/fbttrec`:
`weight_dist="approx-normal"` default init; `use_cache`/`cache_size`/`cache_populate()`), so we
enabled them — no new code. Per-feature FBTT embeddings, Criteo Kaggle 2M, dim32 r32, 16 epochs,
same protocol for all rows (`rebuttal_ttrec_cache.py`, `rebuttal_results/ttrec_cache.txt`):
| method | best test AUC | gap vs dense | peak mem |
|---|---|---|---|
| dense (PyTorch) | 0.7854 | — | 8356 MB |
| TT, **no cache** (vanilla) | 0.7510 | −0.0344 | 453 MB |
| TT + cache 1% | 0.7795 | −0.0059 | 1185 MB |
| TT + cache 5% | 0.7846 | −0.0008 | 1518 MB |
| TT + cache 10% | 0.7862 | **+0.0008** | 1928 MB |

**Finding:** enabling TT-Rec's init+cache **closes the dense−TT gap monotonically with cache size**
— at 5–10% cache, TT *matches dense* (Δ ≤ 0.001 AUC) while still using 4.3–5.5× less memory than
dense (1.5–1.9 GB vs 8.4 GB). This confirms the gap is a recipe issue (orthogonal to FlowTT's
execution optimization); the recipe is a side cache, equally applicable to FlowTT. Cache hit-rate
73.6%/79.6% at 5%/10%. (Updated dense anchor 0.7854 uses the same 16-epoch protocol as the TT runs;
the earlier 0.7687 in Exp7 was an under-trained early-stop and is superseded for this comparison.)

## Exp15 — Real multi-hot ACCURACY: MovieLens-25M leave-one-out (Reviewer C.1, item-5)
Real labels + real multi-hot structure: each user's time-sorted rated movies → history bag
(multi-hot over the 59,047-movie table) predicts whether the last movie's rating ≥ 4. One shared
movie table (dense / TT / TT+cache) pools history + looks up the target; small MLP scores the pair
(120k users, pos-rate 0.593, avg history 95). `rebuttal_movielens_acc.py`:
| embedding | best test AUC | gap vs dense | peak mem |
|---|---|---|---|
| dense | 0.5784 | — | 76 MB |
| TT, no cache (vanilla) | 0.5526 | −0.0258 | 383 MB |
| TT + cache 5% | **0.6109** | **+0.0325** | 387 MB |

**Finding:** on a REAL multi-hot trace the dense−TT gap reappears (vanilla TT −0.026), and TT-Rec's
cache not only closes it but **exceeds dense** (+0.033) — hot movies get full-rank rows while the
tail stays TT. So the accuracy story (TT preserves accuracy with the standard recipe) holds on real
multi-hot data, not just bag-1 Criteo. (Absolute AUCs are modest — LOO next-item is a hard cold
task — but the ordering vanilla-TT < dense < TT+cache is the result.)

## Exp16 — Cardinality scaling of FlowTT's real-multi-hot advantage (3 points, item-6)
Adds a 3rd real-multi-hot dataset (Amazon Video_Games, 137k items) between MovieLens (59k) and
Amazon CDs (701k), to test "advantage grows with cardinality" with n=3, not n=2. Single-table
latency [ms], inf / train (`rebuttal_multihot.py`, `amazon_vg.txt`):
| dataset (card, avg-bag) | FlowTT | EcoRec | EL-Rec | FBTT | FlowTT/EcoRec inf · train |
|---|---|---|---|---|---|
| MovieLens (59k, bag 105) | 1.73 / 4.40 | 1.42 / 5.22 | 6.94 / 10.7 | 15.4 / 138.8 | 0.82× · 1.19× |
| **Video_Games (137k, bag 17)** | **0.80 / 1.86** | 1.23 / 4.17 | 1.39 / 6.82 | 2.63 / 22.9 | **1.55× · 2.25×** |
| Amazon CDs (701k, bag 25) | 2.11 / 5.28 | 9.47 / 15.33 | 2.32 / 23.69 | 4.55 / 33.91 | 4.49× · 2.90× |

**Finding:** FlowTT's inference advantage over EcoRec grows **monotonically with cardinality**
(0.82× → 1.55× → 4.49×) and FlowTT is fastest at both inf and train for the two larger tables. Even
though Video_Games has the smallest bags (17), its higher cardinality still flips the inference win
to FlowTT (vs MovieLens where EcoRec edges inference at 59k) — so cardinality, not just bag size,
drives FlowTT's edge. n=3 confirms the trend, consistent with FlowTT's decisive Meta-788 (card→40M).

## Exp(A.2-surfaced) — zipf prefix-sharing sensitivity (verified Exp2/Exp3, now plotted as Fig.R2)
FlowTT inference latency falls as controllable prefix sharing (zipf skew) rises, while the prefix
group size grows monotonically — the direct A.2 sensitivity evidence (values verified in Exp2/Exp3):
| skew | 1.1 | 1.5 | 2.0 | 3.0 |
|---|---|---|---|---|
| FlowTT inf [ms] | 13.09 | 12.56 | 10.95 | 11.79 |
| avg prefix-group size | 3.20 | 3.65 | 5.58 | 8.91 |

## Exp17 — End-to-end DLRM on a REAL multi-hot dataset, single table, no replication (Reviewer B.1, item High#1)
**This is the SUBMITTED Tab.R3b.** The headline e2e win (Exp4: 1106 vs 1537/1940 ms) is on the
SYNTHETIC Meta loader. To show it is not a synthetic-data artifact — and **without any replication
or dataset combining** — we run the full DLRM (bottom MLP → embedding → concat → top MLP, Meta-sized
MLP) with a **single embedding feature whose indices are the real Amazon CDs multi-hot trace**
(701k items, avg bag 25, 8192 users sampled without replacement from the full pool), and time the
whole training step (fwd+bwd+opt, compute-only, CUDA events). `rebuttal_mh_e2e.py --n-features 1
--cache /data/sjm/amazon_cds_multihot_batch.npz`, log `mh_e2e_single.txt`.
| method | e2e step | fwd | embedding fwd | emb % of fwd | vs FlowTT |
|---|---|---|---|---|---|
| **FlowTT** | **11.06 ms** | 1.81 | 1.04 | 57.7% | — |
| EcoRec | 17.85 ms | 2.86 | 2.06 | 71.9% | 1.61× |
| EL-Rec | 22.56 ms | 2.61 | 1.89 | 72.7% | 2.04× |

**Takeaway:** on a genuinely real, full single-table multi-hot trace (no replication, no combining)
FlowTT is fastest end-to-end (1.61× EcoRec, 2.04× EL-Rec), confirming the Meta-788 ordering (Exp4)
on real CTR data. Embedding = 57.7% of the forward with a single feature; the 99.7% dominance is
the genuine 788-feature Meta-788 value (Exp4), consistent with the documented fact that embeddings
dominate DLRM compute/memory at scale (Naumov et al. 2019; Gupta et al., HPCA 2020; Mudigere et
al., ISCA 2022).

> **Superseded exploratory variants (NOT in submission — kept for the record only):**
> (a) *F-replicated*: one real table replicated F=128/64 times to force embedding dominance gave
> MovieLens 556 vs 662 ms (1.19×) and Amazon CDs 195 vs 650 ms (3.33×). Replicating one table is an
> artifact, so this was dropped from the PDF.
> (b) *11-feature combined* (old Exp19): 11 different real tables (8 Amazon categories + ML + CDs +
> VG) merged into one DLRM, FlowTT 30.2 vs EcoRec 36.7 (1.21×) / EL-Rec 54.6 (1.81×), emb 88.5%.
> Combining datasets + replacement-padding short categories is also artificial, so it too was
> dropped in favor of the single real full-dataset result above.
## Exp18 — Cross-architecture reproduction (Reviewer C, single-platform / L2 concern)

All prior numbers are on an RTX A6000 (Ampere, 6 MB L2). To answer "do the speedups depend on the
A6000 / its L2?", we re-ran the real-multi-hot latency, end-to-end, and L2-persisting experiments
on a **second GPU architecture: RTX 4090 (Ada Lovelace, 72 MB L2, CUDA 11.8)**. The FlowTT kernel
auto-rebuilt for the new arch (sm_89) with no source changes. Raw logs:
`rebuttal_results/xarch_{lat,e2e,l2}.txt`.

**(a) Single-table embedding latency [ms], inference / training, dim 32 rank 32, batch 8192.**
| real dataset (card, bag) | FlowTT | EcoRec | EL-Rec | FBTT | FlowTT/EcoRec (inf · train) |
|---|---|---|---|---|---|
| MovieLens (59k, bag 105) | **0.91 / 2.46** | 0.88 / 3.08 | 3.76 / 6.51 | 7.57 / 72.20 | 0.96× · 1.25× |
| Video_Games (137k, bag 17) | **0.52 / 1.25** | 0.75 / 2.45 | 0.76 / 3.60 | 1.30 / 11.83 | 1.44× · 1.95× |
| Amazon CDs (701k, bag 25) | **0.76 / 1.96** | 1.47 / 6.55 | 1.01 / 10.22 | 1.99 / 17.17 | 1.93× · 3.34× |

Same qualitative result as the A6000 (Exp16): FlowTT is **fastest in training on all three**, ties
EcoRec on tiny-card inference (59k), and the FlowTT/EcoRec ratio **grows monotonically with
cardinality** (inf 0.96×→1.44×→1.93×, train 1.25×→1.95×→3.34×) — mirroring the A6000 trend
(A6000 inf 0.82×→1.55×→4.49×, train 1.19×→2.25×→2.90×). Absolute ratios differ (EcoRec's 701k
inference is less pathological on the 4090), but the ordering and the "advantage grows with
cardinality" conclusion reproduce.

**(b) End-to-end DLRM training step [ms] (fwd+bwd+opt, compute-only), Meta-sized MLP.**
> **NOTE:** this e2e table replicates one real table F=128/96/64 times to force embedding dominance,
> so it is NOT in the submitted PDF. Tab.R7 now shows only the **single-table latency (a)** columns
> (no replication), which carry the cross-arch claim. The 4090 is a separate machine, so the
> single-real-table e2e (Exp17) was not re-run there; the cross-arch e2e below is for the record only.
| real dataset (card, #feat) | FlowTT e2e | EcoRec | EL-Rec | emb % of fwd | FlowTT vs EcoRec |
|---|---|---|---|---|---|
| MovieLens (59k, 128 feat) | 430.7 ms | **384.4 ms** | 809.3 ms | 97.9% | 0.89× |
| Video_Games (137k, 96 feat) | **114.1 ms** | 196.6 ms | 334.3 ms | 98.2% | **1.72×** |
| Amazon CDs (701k, 64 feat) | **122.1 ms** | 340.9 ms | 654.2 ms | 98.4% | **2.79×** |

The end-to-end FlowTT/EcoRec advantage **grows monotonically with cardinality** (0.89×→1.72×→2.79×),
mirroring the latency trend and the A6000 e2e (Exp17). At large cardinality (701k) FlowTT dominates
(2.79× EcoRec, 5.36× EL-Rec); at small-card MovieLens the two are within noise (EcoRec edges FlowTT
384 vs 431 ms) — the regime the paper already treats as a near-tie. Embedding is 98–99% of the
forward, as on the A6000. (#feat differs per row — 128/96/64 — so absolute ms are not cross-row
comparable; the FlowTT-vs-EcoRec ratio is the within-row, apples-to-apples quantity.)

**(c) L2-persisting sweep — the L2 checkpoint is a real optimization that is L2-SIZE-insensitive.**
First, the correct premise (from the paper, §3.5 + Table 3): FlowTT's L2 checkpoint **recovers the
prefix-reuse that work-stealing would otherwise lose**, and it **does help** — the paper's ablation
on Meta-788 at batch 32768 shows normalized latency 1.00 (static) → 0.87 (PT+WS) → **0.85
(PT+WS+L2 checkpoint)**, i.e. the L2 checkpoint contributes ~2%. So the honest claim is *not* "L2
does nothing"; it is a genuine (if modest) part of the speedup.

The reviewer's concern is L2-SIZE sensitivity / cross-architecture portability. The deciding fact:
each checkpoint is ~1 KB and the count is bounded by resident blocks, so the benefit **saturates at
a tiny persisting budget** — a few KB suffice. Fine sweep on the 4090 (Amazon CDs 701k train,
`FLOWTT_L2_FRAC` ∈ {0, 0.02, 0.05, 0.1, 0.25, 0.5} → {0, 1.4, 3.6, 7.2, 18, 36} MB, mean of 3 runs):
| persisting-L2 budget | 0 MB (OFF) | 1.4 MB | 3.6 MB | 7.2 MB | 18 MB | 36 MB |
|---|---|---|---|---|---|---|
| FlowTT train [ms] | 2.05 | 2.15 | 2.12 | 2.12 | 1.98 | 2.03 |

Latency is **flat within run-to-run noise (~5%)** across the whole 0→36 MB range — no systematic
gain from a larger budget. (At this micro-benchmark's batch of 8192 the ~2% L2-checkpoint effect
sits below the noise floor; it is the paper's batch-32768 Table-3 ablation that isolates it, not
this sweep — this sweep's job is to show *size*-insensitivity.) So FlowTT needs only a small L2 and
is **not L2-size-sensitive**: the A6000's 6 MB and the 4090's 72 MB give the same result, and the
speedups port across architectures regardless of L2 capacity.

> **Correction note:** an earlier draft of this subsection said the L2 path "buys nothing" / "FlowTT
> does not depend on L2 at all." That was wrong — it contradicts the paper's Table 3, where the L2
> checkpoint gives ~2%. The accurate statement: the L2 checkpoint **does help**, but its benefit
> needs only a ~KB budget and therefore does not scale with (is not fragile to) L2 *size*.

**Takeaway (Reviewer C):** FlowTT's speedups are **not an A6000 artifact**. On a second, newer GPU
architecture (RTX 4090, Ada, 12× larger L2) FlowTT keeps the same ordering — fastest training on
all real multi-hot datasets, fastest end-to-end at large cardinality, advantage growing with
cardinality — and its L2 checkpoint (a real ~2% optimization, paper Table 3) needs only a ~KB
persisting budget, so the L2 sweep is flat across 0→36 MB: FlowTT is L2-size-insensitive, not
fragile to L2 capacity. The single-platform concern is addressed with a measured cross-arch run.

**(d) Cross-arch accuracy — 4090, Criteo Terabyte 3M-row subset (SUPERSEDED for the PDF).**
> **NOTE:** the submitted Tab.R6 Terabyte row now uses the **FULL day_0** run (FlowTT 0.7379 ≈ ref
> TT 0.7375 vs dense 0.7913, gap 0.053, 161 MB / 17.3 GB = 108×). This 3M-subset 4090 run below is
> kept only for the record; it is consistent (TT ties ref TT; dense−TT gap; ~100× less memory).
| method | best test AUC | peak mem |
|---|---|---|
| dense (PyTorch) | 0.7630 | 17297 MB |
| **FlowTT** | **0.7324** | **117 MB** |
| EcoRec (ref TT) | 0.7314 | — |
FlowTT ties the reference TT (Δ=0.001 → FlowTT preserves TT accuracy exactly); the dense−TT gap is
0.031 (TT low-rank compression trade-off, all TT methods) at 148× less memory (117 MB vs
17.3 GB). dense overfits the 20.6M-card tables fast (best @ep0–2) while TT regularizes. Logs
`xarch_acc_tb.txt`. (The avazu/aliccp npz on this box are synthetic samples → AUC 0.5, unused.)

## Exp19 — [SUPERSEDED] End-to-end on a combined 11-feature DLRM (Reviewer B.1, item #2)
> **SUPERSEDED — NOT in submission.** This combined 11 different real datasets into one DLRM, which
> is itself artificial (and short categories were replacement-padded to fill the batch). The
> submitted Tab.R3b (Exp17) instead uses a **single real full dataset** (Amazon CDs, no replication,
> no combining): FlowTT 11.1 vs EcoRec 17.9 (1.61×) / EL-Rec 22.6 (2.04×). This experiment is kept
> below for the record only.

Exp17 (old) made the embedding dominate by replicating ONE real table F times. To remove that
artifact this used 11 features = 8 different Amazon-2023 review categories + MovieLens + Amazon CDs
+ Video_Games, cardinalities **641 → 701,673**. Whole training step (fwd+bwd+opt, compute-only),
Meta-sized MLP. `rebuttal_mh_e2e_multi.py`, `mh_e2e_multi.txt`.
| method | e2e step | fwd | embedding fwd | emb % | vs FlowTT |
|---|---|---|---|---|---|
| **FlowTT** | **30.2 ms** | 8.4 | 7.4 | 88.5% | — |
| EcoRec | 36.7 ms | 10.1 | 9.0 | 89.5% | 1.21x |
| EL-Rec | 54.6 ms | 16.6 | 15.8 | 94.8% | 1.81x |

**Takeaway:** with 11 DIFFERENT real tables (no replication), FlowTT is still fastest end-to-end
(1.21x EcoRec, 1.81x EL-Rec) and the embedding is 88.5% of the forward even with a realistic MLP —
the e2e win is not an artifact of replicating one table. The margin (1.2x) is smaller than the
single-large-table replicated case (Amazon CDs 701k -> 3.3x, Exp17) because this realistic mix is
dominated by small categories (8 of 11 tables < 165k card), where FlowTT's per-table edge is modest
(cf. Tab.R5 cardinality scaling); an industrial DLRM with many large tables (Meta card to 40M) sits
at the high-cardinality end where FlowTT wins much more. (8-small-category check, no large tables:
FlowTT 19.85 vs EcoRec 24.59 = 1.24x, ties EL-Rec — same story.)
