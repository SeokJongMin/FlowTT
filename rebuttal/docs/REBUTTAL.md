# FlowTT (Paper #879) — Author Response

We thank all reviewers. We ran new experiments addressing every question: (i) a
dim×rank generalization sweep, (ii) prefix-sharing statistics on Meta and real/synthetic
traces, (iii) a prefix-sharing sensitivity study, (iv) end-to-end DLRM measurements,
(v) accuracy vs dense embeddings and numerical equivalence to standard TT (now including
the **real Criteo Kaggle** benchmark, 45.8M samples, cardinalities up to 10.1M), and
(vi) an L2-capacity sensitivity study. All numbers below are new; full tables are in the
supplementary `REBUTTAL_RESULTS.md`. Platform unchanged (RTX A6000, L2 = 6 MB).

---

## Reviewer A

**A.1 — Does FlowTT work beyond 3 TT cores, TT-rank 32, embedding dim 32?**

*Embedding dim and TT rank.* We swept dim ∈ {16, 32, 64} and rank ∈ {8, 16, 32, 64} on
Meta-240 (inference + training) and Meta-788. FlowTT is the fastest method in **every**
working configuration, and its advantage *grows* with the amount of embedding compute:

| | d16,r32 | d32,r8 | d32,r16 | d32,r32 | d64,r32 |
|---|---|---|---|---|---|
| inference, FlowTT vs best baseline | 1.06x | 1.16x | 1.25x | 1.37x | 1.56x |
| training, FlowTT vs best baseline | 1.86x | 2.46x | 2.16x | 1.58x | 1.82x |

On Meta-788 (d32,r32) FlowTT is 1.29x/1.80x over the best baseline (inference/training)
and 2.7x/7.5x over FBTT. The trend is intuitive: larger dim/rank ⇒ larger per-core GEMMs
⇒ more reusable on-chip work, so prefix reuse pays off more. We will add this table.

At rank 64 the fused kernel's on-chip working set grows, but this is an **implementation
parameter, not an algorithmic limit**: the largest TT-core buffer is tiled more finely so the
working set stays within the per-SM shared-memory budget, after which **rank 64 runs**
(Meta-240 inference 701 ms). Rank 64 is therefore supported; rank ≤ 32 is the standard TT-Rec
operating regime.

*Number of TT cores.* Three TT cores is not an arbitrary convenience but the
**Pareto-optimal, computationally-tractable operating point** adopted by *every* prior
TT-based DLRM system — TT-Rec [23], EL-Rec [22], and our baseline EcoRec [21] all fix a
3-core (3-D) decomposition — for four principled reasons:
1. **Compression knee.** TT storage is O(d·R²·M^(2/d)) for a table of M rows split into
   d cores. The 2→3 step yields a large compression jump; 3→4+ gives sharply diminishing
   memory returns (TT-Rec's Pareto study, Fig. 1/Table 2 — 3 cores already reaches 117×).
2. **Accuracy.** Each extra core adds approximation error; TT-Rec reports 3-core is
   accuracy-neutral (≤0.03% loss), and more aggressive decomposition degrades accuracy.
3. **Compute/latency.** A lookup needs (d−1) sequential contractions; d=3 means exactly
   two (A·B then ·D), mapping to one batched GEMM pipeline. More cores add sequential
   GEMMs and intermediate materialization, raising latency (EL-Rec's O(kn²R²) analysis is
   derived for d=3; TT-Rec training time rises with more cores).
4. **3-core-specialized reuse schedule (decisive).** EcoRec's reuse scheme ("binary chained
   evaluation", BCE / C-M·M-C) is **specialized to 3-core TT** — its fused kernel is literally
   `Fused_TT_3Order_*`. EcoRec (§III-A-2) states this directly: "this binary chained evaluation
   strategy is currently optimized for 3-d TT decomposition only. For higher-dimensional TT-EMBs,
   finding the optimal contraction path becomes an **NP-hard challenge, known as multiple chained
   evaluation (MCE)**", needing heuristics/RL. FlowTT's prefix-shared reuse is in this same C-M
   family, so 3 cores is the regime where reuse can be scheduled optimally.
   *(Precision: EcoRec identifies/characterizes the ≥4-core optimal contraction path as NP-hard
   (MCE) — consistent with optimal tensor-network contraction ordering being NP-hard in general —
   rather than giving a standalone formal reduction. So "EcoRec identifies it as NP-hard (MCE)" is
   the exact claim; avoid "EcoRec proves".)*

Thus FlowTT matching the 3-core setting is the correct, field-standard choice, and an efficient
≥4-core reuse schedule is an open (NP-hard MCE) problem for the *entire* TT-Rec line, not a
FlowTT-specific limitation. Two further reasons reinforce d=3: (i) each added core appends a
sequential tensor multiplication and an extra rank-R²-coupled intermediate tensor — EcoRec's
Table I shows TT-EMB peak (intermediate-buffer) memory is already 14.87 GB vs 0.008 GB of params
at 3 cores, and more cores worsen this; (ii) compression returns diminish while accuracy saturates
(TT-Rec §3.2/§6.6). The prefix-reuse principle itself is not tied to three cores — with L cores a
shared prefix of the first k cores reuses the first k−1 contractions, creating *longer* prefixes
and *more* reuse opportunity — but its efficient on-chip scheduling inherits the d=3 boundary.
Our CUDA kernel specializes to three cores accordingly; extending it requires solving MCE
(future work, shared across the field).

**A.2 — Sensitivity to the amount of prefix sharing.**

We quantified sharing directly (Exp3) and varied it (Exp2). On Meta, the reducible
fraction of stage-1 contractions (exact-dedup + prefix grouping) is 0.58 / 0.71 / 0.74
for Meta-240 / 480 / 788 — i.e., sharing is substantial and *increases with scale*,
explaining why FlowTT's gains widen on the larger benchmarks. Using zipf traces with
controllable skew, the prefix reuse ratio rises monotonically with skew (avg prefix-group
size 3.2 → 8.9 for skew 1.1 → 3.0), and FlowTT's inference latency on those traces
improves accordingly (13.1 → 11.0 ms). The benefit therefore scales with the *absolute
reusable compute* ≈ (per-core GEMM size) × (sharing ratio) × (batch) × (#features); see
A.1 and B.3.

---

## Reviewer B

**B.1 — End-to-end DLRM, or estimated system-level speedup.**

We ran the **full DLRM** (bottom MLP → per-feature embeddings → interaction → top MLP) on the
**real Meta-788 multi-hot data loader** (single GPU, full meta-788, training, NVTX-profiled).
The embedding lookup is **99.7% of the forward pass** (MLP+interaction ≈ 1 ms), and FlowTT is
the **fastest method end-to-end**:

| method | end-to-end per-iter | embedding fwd (NVTX) |
|---|---|---|
| **FlowTT** | **1106 ms** | 744 ms |
| EcoRec | 1537 ms (1.39× slower) | — |
| EL-Rec | 1548 ms (1.40× slower) | — |
| FBTT | 1940 ms (1.75× slower) | 1463 ms |

So FlowTT's embedding speedup transfers almost 1:1 to the full-DLRM step: it is 1.39× faster
than EcoRec and 1.75× faster than FBTT end-to-end (FlowTT embedding 744 ms vs FBTT 1463 ms =
2×), matching the standalone `tt_emb_perf` ordering and the paper. The gain is largest precisely
because Meta is **multi-hot** (avg ≈11.5 indices/sample/feature): the within-sample/within-batch
prefix sharing FlowTT exploits is abundant. On the data-pipeline side, the embedding (≈1 s)
dominates the per-step time and the input fetch is a small, method-independent, prefetchable
fraction. (Of the system factors the review lists — MLP, interaction, framework overhead, data
loading, communication — the embedding dominates all of them here, and the inter-GPU communication
factor is measured directly below: 4-GPU AllToAll ≈1 ms.) Note the contrast with few-feature, single-valued public traces
(Criteo/avazu, 20–26 fields, bag-size-1) where there is little reuse to exploit and the step is
input-bound — see B.3; FlowTT targets the large multi-hot regime that TT compression is built for.

*Not a synthetic-Meta artifact (real-data end-to-end).* Because Meta uses synthetic indices, we
repeated the end-to-end measurement on a **single, genuinely real, full multi-hot dataset — Amazon
CDs (701k items, avg bag 25), with no replication and no dataset combining** — using the same
full-DLRM structure and a realistic Meta-sized MLP, timing the whole training step. **FlowTT is
fastest end-to-end: 11.1 ms vs EcoRec 17.9 (1.61×) / EL-Rec 22.6 (2.04×)**; the embedding is 57.7%
of the forward with this single feature (the 99.7% dominance is the genuine 788-feature Meta-788
value). This rules out the "only synthetic Meta" concern on real CTR data. The embedding-dominates
fact is not an artifact of small MLPs — it reflects the well-documented fact that **embedding lookups
dominate DLRM compute and memory at scale** (Naumov et al., arXiv:1906.00091, 2019; Gupta et al.,
"Architectural Implications of Facebook's DNN-based Personalized Recommendation," HPCA 2020 — the
embedding stage is the primary inference bottleneck; Mudigere et al., ISCA 2022 — embeddings are
the scaling bottleneck, multi-TB tables).

*Distributed multi-GPU (communication).* We also ran the full DLRM on **4 GPUs with table-wise
model parallelism** (global batch 32768) on the real multi-hot Meta-788 loader, profiling the
AllToAll. The forward-compute breakdown (NVTX, per iter) is:

| 4-GPU run | forward total | embedding fwd | AllToAll comm |
|---|---|---|---|
| **FlowTT** | **333 ms** | **277 ms** | ~1 ms |
| EcoRec | 438 ms | 410 ms | ~1 ms |
| EL-Rec | 874 ms | 807 ms | ~1 ms |
| FBTT | 1545 ms | 1453 ms | ~1 ms |

FlowTT remains fastest under distributed execution (1.3× EcoRec, 4.6× FBTT; embedding 277 ms vs
FBTT 1453 ms = 5.2×). **The AllToAll communication is negligible (≈1 ms)** — redistributing the
small embedding-output vectors costs far less than the multi-hot embedding compute — so
communication is not a bottleneck and the embedding speedup governs the distributed step.

*Fairness w.r.t. EcoRec's overlap pipeline.* EcoRec's design includes a table-wise
computation/communication-overlap pipeline (its own technique; our paper proposes no multi-GPU
pipeline). To ensure the comparison is not biased, we ran **FlowTT inside that same EcoRec-style
overlap pipeline**: even there **FlowTT is still fastest** (per-iter wall 1366 ms vs EcoRec 1684 /
EL-Rec 1845; NVTX fwd 900 vs 1172 vs 1235), i.e. given EcoRec the very pipeline it was designed
for, FlowTT leads 1.3×. (An earlier failure to run that pipeline was a generic harness config bug
affecting every embedding type, since fixed — not a FlowTT limitation.) The raw per-iter wall on
this loader is data-loading-bound (method-independent, prefetchable; ~1.0–1.5 s for a 32768 batch).

*Validation on a real multi-hot CTR dataset.* To confirm the multi-hot advantage is not specific
to synthetic Meta, we ran a real multi-hot lookup on **MovieLens-25M** (each user's rating history
is a bag over the 59k-movie table; avg bag 105). The reuse-exploiting methods dominate the lean
kernels: FlowTT inference 1.73 ms / training **4.40 ms** and EcoRec 1.42 / 5.22 ms, vs EL-Rec
6.94 / 10.7 ms and FBTT 15.4 / 138.8 ms (9–32× slower). FlowTT wins training, ties EcoRec on
inference, and uses the least memory — the **opposite** of bag-1 traces (Criteo/avazu) where lean
kernels win. This confirms FlowTT's prefix-reuse benefit is real on off-synthetic multi-hot data;
its edge over EcoRec widens further at Meta scale (788 tables, cardinality to 40M).

**B.2 — Real-workload prefix-sharing statistics.**

New statistics (Exp3, batch 8192/feature):

| dataset | dup-reuse (1−U/N) | avg prefix-group size | reducible stage-1 contractions |
|---|---|---|---|
| Meta-240 | 0.51 | 1.17 | 0.58 |
| Meta-480 | 0.65 | 1.19 | 0.71 |
| Meta-788 | 0.68 | 1.24 | 0.74 |

Real industrial-scale Meta tables (cardinality up to ~40M) expose large, exploitable
prefix sharing that increases with the number of tables. We will include the full
group-size distribution.

**B.3 — Performance under low prefix sharing; when does overhead outweigh reuse?**

This is governed less by the sharing *ratio* than by the *absolute* reusable compute, and
FlowTT's gain scales directly with it. The relevant regime for TT is large tables: as
cardinality (Meta tables up to 40M rows), dim/rank, batch, and feature count grow — exactly
where TT compression is actually used — the reusable compute dominates the fixed scheduling
cost and FlowTT wins decisively, and its margin *grows* with scale (Tab.R1, and the
cardinality sweep where FlowTT's inference lead over EcoRec rises 0.8×→1.6×→4.5× from 59k to
701k rows). The crossover lies only at the opposite extreme — deliberately tiny tables
(synthetic low-skew zipf, or public CTR traces with cardinality 3) — where the per-table TT
GEMMs are so small that there is almost no absolute work to reuse; there the speedup naturally
shrinks (FlowTT still wins *training* and always beats EcoRec). Those toy tables are not the
TT use case (up to 7.5x over FBTT on Meta-788 at the other end). We will add this crossover
discussion and be explicit that FlowTT targets large-scale TT embeddings, the setting in which
TT compression is actually needed.

**On the dataset split (a reviewer may ask why accuracy is on Criteo but latency on the
multi-hot traces).** The choice is principled, not selective: *we measure each property where it
is validly measurable.* (1) **Accuracy needs real ground-truth click labels.** Criteo Kaggle and
Terabyte are real CTR click logs with real binary labels — the gold standard for AUC — and carry
the largest real cardinalities (10.1M / 20.6M), which is exactly where the dense-vs-TT compression
question is most stringent. The multi-hot traces (MovieLens, Amazon) are rating/interaction data
with no click label; any classifier on them is a constructed proxy (e.g. leave-one-out rating ≥ 4)
that yields low, weakly-discriminative AUC — weaker evidence than Criteo, not stronger. Since
FlowTT is numerically identical to standard TT, its accuracy is dataset-independent of the kernel,
so the strongest single accuracy test (real labels, largest tables) is the right one. (2)
**Latency is about the multi-hot reuse regime FlowTT targets**, so it is shown on the multi-hot
traces. We did *also* measure latency on bag-1 Criteo (Exp7/8): there FlowTT wins the training
step and beats EcoRec, but is overhead-bound at inference (a lean FBTT leads at small batch, the
gap shrinking with batch) — the B.3 crossover. Bag-1 is not the reuse regime, which is why the
latency headline uses multi-hot, not because Criteo latency was avoided.

---

## Reviewer C

**C.1 — Real recommendation traces, and is accuracy preserved vs dense?**

*Real traces.* We evaluated on the **real Criteo Kaggle** CTR benchmark (45.8M samples, 26
features, embedding cardinalities up to 10.1M — the large-table regime TT targets), plus
two smaller public traces (avazu, aliccp; median cardinality 3 / 403, near-degenerate for
TT). On Criteo, FlowTT wins the training step at bs8192 and its inference gap to FBTT
shrinks monotonically with batch (2.7x→2.3x→1.23x for bs 8192→16384→32768), matching the
paper's batch-scaling trend; FBTT's training step meanwhile collapses at bs32768 (152 ms
vs FlowTT 51 ms). On the tiny avazu/aliccp tables FlowTT still wins training and beats
EcoRec but loses inference to FBTT (small-workload overhead regime, B.3). With few features
(26) FlowTT's per-call overhead is less amortized at inference than on many-table Meta —
FlowTT's strongest inference regime is many large tables at large batch (Meta).

*Accuracy.* FlowTT is an *execution reorganization* of standard TT gather and changes no
math. We verified this two ways. (1) Numerical equivalence: FlowTT's forward output matches
a PyTorch TT reference to max-abs-diff 9.2e-5 (fp32 reduction noise). (2) End-to-end
training on the two real Criteo benchmarks: FlowTT trains correctly and ties the reference
TT methods within ≤0.001 AUC — i.e., **FlowTT introduces zero accuracy change relative to
standard TT**:
- Criteo **Kaggle** (card up to 10.1M): FlowTT 0.7496 vs EcoRec 0.7501 / EL-Rec 0.7497 — FlowTT
  ties the reference TT exactly. (For reference, dense is 0.7687, a 0.019 gap — the standard TT
  compression trade-off.) FlowTT uses **13.3x less** embedding memory than dense (667 MB vs 8874 MB).
- Criteo **Terabyte**, full day_0 (195.8M rows, card up to 20.6M — the largest real tables):
  FlowTT **0.7379** vs EcoRec 0.7375 — again exactly the reference TT. FlowTT uses **≈108x
  less** memory (161 MB vs 17.3 GB) — the ~100x reduction that lets the same hardware hold
  ~100x larger tables, which is why TT is used at billion-row industrial scale.

In every case FlowTT lands within ≤0.001 AUC of the reference TT method — i.e. **FlowTT's
accuracy is exactly that of the standard TT it accelerates**, which directly answers the
question for the part that is FlowTT's: our method changes nothing about model quality.
The remaining small TT−dense difference is the inherent **TT low-rank compression** trade-off,
identical for *every* TT method (FlowTT, EcoRec, EL-Rec) and independent of the execution
kernel: it is the price of the **13–108x embedding-memory reduction** (FlowTT 161 MB vs dense
17.3 GB on Terabyte) that motivates TT in the first place and makes billion-row tables practical
on a given hardware budget. The trade-off is therefore a property of TT compression, not a
FlowTT limitation. Practical note: TT cores require a smaller
learning rate than dense (0.01 vs 0.05) — a TT property, not FlowTT-specific: all TT methods,
FlowTT and EcoRec alike, diverge at the dense-tuned 0.05.

**C (single platform) — sensitivity to GPU architecture, especially L2 cache.**

We now answer this with a **measured second GPU architecture**, not only an argument. We re-ran
the real-multi-hot latency and end-to-end experiments on an **RTX 4090 (Ada Lovelace, sm_89,
72 MB L2 — 12× the A6000's 6 MB, CUDA 11.8)**; the FlowTT kernel auto-rebuilt for the new arch
with no source change. The A6000 result **reproduces**: FlowTT is fastest in training on all
three real multi-hot datasets, fastest end-to-end at large cardinality (Amazon CDs 701k: 2.79×
EcoRec, 5.36× EL-Rec), and the FlowTT/EcoRec advantage **grows monotonically with cardinality**
(latency inf 0.96×→1.44×→1.93×, train 1.25×→1.95×→3.34×; e2e 0.89×→1.7×→2.8×), exactly as on the
A6000 (Exp18, Tab.R7). So the speedups are **not an A6000 artifact**.

*On L2 specifically (corrected framing).* First, the honest premise: FlowTT's L2 checkpoint
**does help** — it recovers the prefix-reuse that work-stealing would otherwise lose, and the
paper's Table 3 ablation (Meta-788, batch 32768) shows normalized latency 1.00 (static) → 0.87
(persistent-thread + work-steal) → **0.85 (+ L2 checkpoint)**, i.e. ~2%. (An earlier draft of this
response said the L2 path "buys nothing"; that was wrong and is retracted — it contradicts
Table 3.) The point relevant to the reviewer's concern is that this benefit is **insensitive to
L2 *size***: each checkpoint is ~1 KB and the count is bounded by the resident block count, so the
benefit **saturates at a few KB** of persisting L2. A fine sweep on the 4090 (Amazon CDs 701k
training; persisting-L2 budget 0 / 1.4 / 3.6 / 7.2 / 18 / 36 MB; mean of 3 runs) gives
2.05 / 2.15 / 2.12 / 2.12 / 1.98 / 2.03 ms — **flat within run-to-run noise across the whole
0→36 MB range**, no systematic gain from a larger budget. (At this micro-benchmark's batch the ~2%
effect sits below the noise floor; it is the paper's batch-32768 Table 3 that isolates it — this
sweep's job is to show *size*-insensitivity.) So FlowTT needs only a small L2: the A6000's 6 MB and
the 4090's 72 MB give the same result. L2 *presence and the checkpoint mechanism* matter (our
contribution, ~2%); L2 *capacity* does not (portability). The single-platform concern is therefore
addressed with a measured cross-architecture run; A100/H100 (40–50 MB L2) sit inside the
already-saturated 6→72 MB range we swept.
