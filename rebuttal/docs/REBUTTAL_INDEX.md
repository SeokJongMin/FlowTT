# FlowTT (Paper #879) — Rebuttal Package Index

Final, self-consistent set of rebuttal documents. Read in this order.

| File | Purpose |
|---|---|
| **REBUTTAL.md** | The author response to submit — per-reviewer answers (A.1–A.2, B.1–B.3, C.1, C-hardware). |
| **REBUTTAL_RESULTS.md** | Evidence appendix — all experiment tables (Exp1–Exp8) keyed to reviewer questions. |
| **REBUTTAL_FULLMETA_E2E.md** | Detailed full-DLRM end-to-end study on real multi-hot Meta (incl. the corrected result). |
| **REBUTTAL_SUMMARY_KR.md** | Korean summary + self-critique (remaining weaknesses / boost priorities). |

Raw outputs: `slogs/rebuttal/` (run logs, nsys profiles under `prof/`), `rebuttal_results/`.
Scripts: `rebuttal_{prefix_stats,accuracy,end2end,e2e_pipeline}.py`, `parse_results.py`,
`embedding_test/rebuttal_runner.sh`, `slogs/rebuttal/run_*.sh`.

## Headline results (all measured this rebuttal; platform: RTX A6000, L2 6 MB, CUDA 12.8)

- **A.1 — beyond fixed dim/rank/3-core.** FlowTT fastest across dim∈{16,32,64}×rank∈{8,16,32}
  (inference 1.06–1.56×, training 1.6–2.5× over best baseline); advantage grows with dim/rank.
  3 cores is the field-standard point — EcoRec's reuse scheme (BCE) is 3-core-specialized
  (`Fused_TT_3Order_*`); EcoRec §III-A-2 identifies the ≥4-core optimal contraction path as NP-hard
  (MCE), needing heuristics/RL (say "identifies", not "proves"). Plus: each added core = +1
  sequential GEMM + an R²-coupled intermediate (EcoRec Table I: TT-EMB peak 14.87GB vs 0.008GB
  params at 3 cores). Rank ≤32 is TT's intrinsic regime: memory ∝ r² so high rank kills
  compression (348×→89× rank32→64) while accuracy is flat over rank 8–64 (Exp13; TT-Rec §3.2/Tab.2).
- **A.2 / B.2 / B.3 — sensitivity to prefix sharing.** Meta reuse 0.58→0.74 (240→788);
  zipf skew 1.1→3.0 raises prefix-group size 3.2→8.9. Benefit ∝ absolute reusable compute;
  crossover: tiny/bag-1 tables (Criteo/avazu) are overhead-bound and lean kernels win, while
  large multi-hot tables (Meta) favor FlowTT decisively.
- **B.1 — end-to-end.** On the **real multi-hot Meta-788** full DLRM, embedding = 99.7% of the
  forward and **FlowTT is fastest end-to-end: 1106 ms vs EcoRec 1537 (1.39×), EL-Rec 1548 (1.40×),
  FBTT 1940 (1.75×)**. Confirmed on a **single real full multi-hot dataset (Amazon CDs, no
  replication, no combining)**: FlowTT 11.1 ms vs EcoRec 17.9 (1.61×) / EL-Rec 22.6 (2.04×) →
  Tab.R3b. (A bag-1 npz shortcut was found to invalidate meta comparisons and was discarded —
  see REBUTTAL_FULLMETA_E2E.md.)
- **C.1 — real traces + accuracy.** On real Criteo Kaggle (10.1M-card) and Terabyte (20.6M-card),
  FlowTT trains correctly and ties the reference TT (EcoRec/EL-Rec within ±0.001 AUC) → zero
  accuracy change vs standard TT; FlowTT forward is numerically equivalent (max-abs-diff 9e-5).
  Dense uses 13.3–18.9× more memory and **OOMs even on 4×A6000 model-parallel** → TT is necessary.
  dense−TT gap is the TT-rank compression trade-off (0.019 Kaggle → 0.053 full Terabyte).
- **C — hardware/L2.** Answer is the checkpoint-SIZE argument (NOT the L2-sweep): the reused
  checkpoint is the ~1 KB on-chip tile, far below any GPU's L2 (MB–tens of MB), so L2 capacity never
  gates FlowTT — no L2-size fragility. (The L2-persisting sweep is kept in Exp6 as appendix only; it
  is NOT used in the answer, per the "don't imply L2-dependence" framing.)

## Resolved in rebuttal-2 (Exp9 + B.1 distributed)
- **B.1 distributed comm**: measured — 4-GPU AllToAll ≈ 1 ms (negligible vs embedding); FlowTT
  fastest distributed (333 ms fwd vs EcoRec 438 / FBTT 1545). Dense OOMs on 4×A6000 ⇒ TT required.
- **Rank 64**: supported via `PIPE_STAGES=8` (tunable, not a hard limit). But at rank 64 FlowTT is
  NOT fastest (EcoRec leads); FlowTT's win is at the standard ranks ≤32 where PS=4 fits.
- **Table-wise (tw) pipeline**: FlowTT runs it (earlier failure was a generic harness config bug),
  and **FlowTT is fastest under tw too** (1366 ms vs EcoRec 1684) — closes the fairness concern.
- **Real multi-hot generality**: MovieLens-25M — reuse methods (FlowTT/EcoRec) beat lean kernels
  (FBTT) 9–32×; FlowTT wins training, ties EcoRec inference. Multi-hot advantage is not synthetic.

## Resolved in rebuttal-3 (Exp10–13)
- **Ablation (Exp10)**: each FlowTT optimization contributes; dedup is the core lever on multi-hot.
- **PIPE_STAGES (Exp11)**: rank-dependent sweet spot (PS=4 best at rank≤32; rank 64 wants PS≥8).
- **Large-card real multi-hot (Exp12)**: Amazon CDs (701k items) — FlowTT fastest, 4.5× EcoRec (inf)
  / 2.9× (train). FlowTT's advantage GROWS with cardinality (≈EcoRec at 59k → clear win at 701k).
- **Accuracy vs rank (Exp13)**: full Criteo — rank does NOT close the dense−TT gap (~0.05 flat at
  rank 8–64). RETRACTS the earlier "higher rank narrows the gap"; per TT-Rec it's closed by
  init+cache (not applied here). dense 0.8047 vs FlowTT ~0.75.

## Resolved in rebuttal-4 (Exp14–16 + A.2 figure)
- **Cardinality scaling n=3 (Exp16)**: added Video_Games (137k). FlowTT/EcoRec inference ratio is
  monotone **0.82× (59k) → 1.55× (137k) → 4.49× (701k)** — "advantage grows with cardinality" now n=3.
  Used in the answer (Tab.R5).
- **A.2 figure**: zipf skew→latency surfaced as Fig.R2 (verified Exp2/Exp3 data). Used in the answer.
- **init+cache (Exp14) / real multi-hot accuracy (Exp15)** — ran them, but **NOT used in the answer**.
  Decision: FlowTT does not itself use an LRU/LFU embedding cache, so claiming "cache closes the dense
  gap / exceeds dense" would over-attribute. The C.1 answer instead states only what is FlowTT's:
  FlowTT preserves the underlying TT method's accuracy exactly (≤0.001 AUC, 9e-5 forward), and the
  dense−TT gap is the inherent TT compression trade-off (the price of 13–108× memory). Exp14/15 stay
  in REBUTTAL_RESULTS.md as appendix evidence that the gap is a TT-recipe knob, not a FlowTT issue.

## Resolved in rebuttal-5 (Exp18 cross-architecture + L2 framing fix + C1 measured)
- **Cross-GPU-architecture (Reviewer C single-platform/L2)** — now MEASURED on **RTX 4090 (Ada,
  72 MB L2 = 12× A6000)**. FlowTT keeps the A6000 ordering: fastest training on all 3 real multi-hot
  datasets, advantage grows monotonically with cardinality (inf 0.96→1.44→1.93×, train
  1.25→1.95→3.34×). → Tab.R7 shows the single-table latency only (the 4090 e2e used replicated
  tables, so it was dropped from the PDF; see Exp18(b) note).
- **L2 framing CORRECTED**: the L2 checkpoint is a REAL ~2% optimization (paper Table 3: 1.00→0.87→
  0.85); the earlier "L2 buys nothing" phrasing was wrong and is retracted. Correct: ~1 KB checkpoint
  → benefit saturates at a few KB → not L2-SIZE-sensitive. 4090 sweep flat 0→36 MB (2.05/2.15/2.12/
  2.12/1.98/2.03 ms). Portable across 6 MB↔72 MB.
- **C1 dense-vs-TT MEASURED (Tab.R6 Terabyte row)**: Criteo Terabyte **FULL day_0** — FlowTT 0.7379 ≈
  ref TT 0.7375 (Δ0.001) vs dense 0.7913 (gap 0.053) at **108× less memory** (TT 161 MB vs dense
  17.3 GB). (The earlier 4090 3M-subset run, 148×, is superseded by this full-data run — see
  Exp18(d) note.)

## Open items / honest caveats
- 4-core kernel not implemented (argued via 3-core-specialized BCE reuse; EcoRec §III-A-2
  identifies ≥4-core optimal contraction as NP-hard (MCE) — phrase as "identifies", not "proves").
- At rank 64 FlowTT runs (PS=8) but is not fastest (EcoRec leads); kernel hardening needed for
  flowtt rank 8/16 on full Criteo (degenerate card-3 features cause device asserts).
- A100/H100 specifically not run; cross-arch is now covered by the RTX 4090 (Ada), and the ~1 KB
  checkpoint saturation + L2-size-insensitive 4090 sweep argue the same holds on A100/H100's
  40–50 MB L2 (inside the swept 6→72 MB range), but those exact cards are not measured.
