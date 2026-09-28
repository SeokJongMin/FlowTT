# FlowTT #879 — Cross-architecture run + session handoff

Purpose: (A) run the cross-GPU-architecture experiment that closes Reviewer C's single-platform /
L2 concern, on a NEW GPU; (B) continue this Claude session on the new server with full context.

---

## A. Cross-architecture experiment — what to run

**Goal (answers Reviewer C):** show FlowTT's speedups *reproduce on a different GPU architecture*,
and that the L2 checkpoint (~1 KB) is portable. The single deciding result is: *does FlowTT still
beat EcoRec / EL-Rec / FBTT on the new GPU?* If the ordering and rough ratios hold, that is the
cross-architecture evidence.

**Planned card: RTX 4090** — and it is an *excellent* choice for the L2 concern specifically:

| | RTX A6000 (baseline) | RTX 4090 (new) |
|---|---|---|
| arch | Ampere (GA102, sm_86) | **Ada (AD102, sm_89)** |
| **L2 cache** | **6 MB** | **72 MB (≈12×)** |
| SMs / mem | 84 / 48 GB | 128 / 24 GB |

Reviewer C's concern is sensitivity to **L2 size**. The 4090's 72 MB L2 is ~12× the A6000's 6 MB —
the *largest accessible L2 contrast* (bigger than A100's 40 MB). If FlowTT still wins across a
6→72 MB L2 span, the "~1 KB checkpoint ⇒ L2-size-insensitive" argument becomes *measured on two
architectures*, not just analytical. Expect FlowTT to win (the 1 KB checkpoint is trivially held;
the persisting-L2 reuse simply has more headroom on 72 MB).

### Data to move (TINY — do NOT move the 1 TB Meta splits)
The real multi-hot caches are all you need (~10 MB total):
- `/data/sjm/ml25m_multihot_batch.npz`      (MovieLens-25M, 59k items)
- `/data/sjm/amazon_cds_multihot_batch.npz` (Amazon CDs, 701k items)
- `/data/sjm/amazon_vg_multihot_batch.npz`  (Amazon Video_Games, 137k items)

Copy them to the same path `/data/sjm/` on the new server. (The 1 TB Meta `.pt` splits are only
needed for the Exp1 latency sweep / full-DLRM Meta runs — skip unless you specifically want those.)

### Setup on the new server
1. conda env `ttrec` (Python 3.12, torch 2.x cu128). If recreating, run `setup.sh` (builds
   ecorec/fbttrec/elrec C++/CUDA kernels).
2. MathDx must be installed: `MATHDX_ROOT=/opt/nvidia/mathdx/25.06` (cuBLASDx, needed by FlowTT).
3. The FlowTT kernel is arch-specialized: it bakes `ARCH_CODE` for the GPU and **auto-rebuilds**
   the matching `embedding_kernels/flowtt/build_{dim}_{r1}_{r2}/` `.so` on first import on the new
   card. On the **4090 (sm_89 → ARCH_CODE 890)** it rebuilds `build_32_32_32` for Ada automatically
   (cuBLASDx 25.06 supports Ada). To pre-build: `cd embedding_kernels/flowtt && BUILD_VERSION=32_32_32
   MKL_THREADING_LAYER=GNU python setup.py build_ext --build-lib build_32_32_32`.
4. **24 GB caveat (4090):** the cross-arch runs below use the small multi-hot caches + TT methods,
   which fit easily in 24 GB. Do NOT run the dense baseline at large `--n-features` (it can OOM on
   24 GB) — dense is not needed for the cross-arch point anyway.

### Commands (run on the new GPU; activate env first)
`source /home/sjm/anaconda3/etc/profile.d/conda.sh && conda activate ttrec`

**1) Embedding-only latency on real multi-hot (reproduces Exp9c / Exp12):**
```bash
for ds in ml25m_multihot_batch amazon_vg_multihot_batch amazon_cds_multihot_batch; do
  for m in flowtt ecorec elrec fbttrec; do
    CUDA_VISIBLE_DEVICES=0 MKL_THREADING_LAYER=GNU python rebuttal_multihot.py \
      --embedding-type $m --cache /data/sjm/$ds.npz --log-file rebuttal_results/xarch_lat.txt        # inference
    CUDA_VISIBLE_DEVICES=0 MKL_THREADING_LAYER=GNU python rebuttal_multihot.py \
      --embedding-type $m --cache /data/sjm/$ds.npz --train --log-file rebuttal_results/xarch_lat.txt # training
  done
done
```

**2) End-to-end DLRM on real multi-hot (reproduces Exp17):**
```bash
for cfg in "ml25m_multihot_batch 128 movielens" "amazon_cds_multihot_batch 64 amazon701k"; do
  set -- $cfg
  for m in flowtt ecorec elrec; do
    CUDA_VISIBLE_DEVICES=0 MKL_THREADING_LAYER=GNU python rebuttal_mh_e2e.py \
      --embedding-type $m --n-features $2 --cache /data/sjm/$1.npz --tag "xarch-$3" \
      --log-file rebuttal_results/xarch_e2e.txt
  done
done
```

**3) (Optional) L2-persisting check — confirms the ~1 KB checkpoint fits the new L2:**
```bash
for f in 0.0 0.25 0.5; do
  FLOWTT_L2_FRAC=$f CUDA_VISIBLE_DEVICES=0 MKL_THREADING_LAYER=GNU python rebuttal_multihot.py \
    --embedding-type flowtt --cache /data/sjm/amazon_cds_multihot_batch.npz --train \
    --log-file rebuttal_results/xarch_l2.txt
done
```

### What "done" looks like
Compare the 4090 numbers against the A6000 baselines in `REBUTTAL_RESULTS.md` (Exp9c MovieLens,
Exp12 Amazon, Exp17 e2e). Record the new rows as **Exp18** (a `xarch_*.txt` → table). If FlowTT
keeps the same ordering / advantage on Ada, the headline is:

> **"Measured on two architectures spanning a 12× L2 range — A6000 (Ampere, 6 MB L2) and RTX 4090
> (Ada, 72 MB L2). FlowTT remains fastest on both; the ~1 KB checkpoint is held regardless of L2
> size, so L2 capacity does not gate FlowTT."**

Then swap the staged C-HW wording (section C below) into the body + PDF. Also confirm the device's
L2 with one line — `python -c "import torch;print(torch.cuda.get_device_properties(0).L2_cache_size/1e6,'MB')"`
— and use that exact number (expect ~72 MB) instead of a remembered value. If you want the Meta
latency sweep too, move the 1 TB splits and re-run `embedding_test/tt_emb_perf.py` (see CLAUDE.md).

---

## B. Continue this Claude session on the new server

**Most robust (recommended): the repo docs ARE the handoff.** Everything is self-contained in this
repo. On the new server, `cd /home/sjm/ttrec/custom_dlrm`, start `claude`, and say:
> "Read REBUTTAL_INDEX.md and HANDOFF.md, then continue."
That reconstructs the full state (all experiments, the 2000-char submission body, the PDF script,
the open items) without needing the chat transcript. Read order: `REBUTTAL_INDEX.md` →
`REBUTTAL_SUBMISSION.md` (the answer + PDF spec) → `REBUTTAL.md`/`REBUTTAL_RESULTS.md` (detail/evidence).

**To resume THIS exact conversation (optional):** Claude Code keys sessions by the project cwd path.
1. Keep the working directory identical on the new server: `/home/sjm/ttrec/custom_dlrm`.
2. Copy the session + memory dir to the same path:
   `/home/sjm/.claude/projects/-home-sjm-ttrec-custom-dlrm/`  (contains the session `*.jsonl` and
   `memory/`). The current session file is `11f46fda-fefa-4fcd-8533-49c149108e7b.jsonl`.
3. `cd /home/sjm/ttrec/custom_dlrm && claude --resume`  → pick the session (or `claude -c` for the
   most recent). If the path differs, resume won't match — use the docs route above instead.

**Regenerable artifacts (no need to move):** the PDF (`python make_rebuttal_pdf.py`), any
`rebuttal_results/*.txt`. **Move:** the repo (or `git` it), the 3 multi-hot npz caches, and
optionally the `.claude/projects/...` session dir.

---

## C. C-HW swap-in AFTER the 4090 run (do NOT paste before results exist)

The live body/PDF C-HW currently argues portability *analytically* (correct, honest pre-run). Once
the 4090 numbers are in, replace it with the *measured* two-architecture version below. Fill the
`[[…]]` from `rebuttal_results/xarch_e2e.txt` / `xarch_lat.txt`, and re-confirm the BODY is ≤2000
chars (it was 1941; this version is longer, so trim a few words elsewhere if needed — e.g. shorten
B1's parentheticals).

**Submission BODY — C-HW (English), swap-in:**
> C-HW (L2/architecture): FlowTT's only hardware-specific feature is keeping the reused intermediate
> resident in L2. We measured on two architectures spanning a 12× L2 range — A6000 (Ampere, 6 MB L2)
> and RTX 4090 (Ada, 72 MB L2) — and FlowTT stays fastest on both ([[e.g. Amazon e2e: 4090 FlowTT
> NNN vs EcoRec NNN = N.N×]]). That checkpoint is the same ~1 KB tile the kernel already keeps in
> shared memory, so it is held regardless of L2 size; L2 capacity never gates FlowTT.

**한글 대역 — C-HW, swap-in:**
> **C-HW(L2/아키텍처):** FlowTT의 유일한 하드웨어 의존 요소는 재사용 중간결과를 L2에 상주시키는
> 것입니다. L2가 12× 차이 나는 두 아키텍처 — A6000(Ampere, 6 MB L2)·RTX 4090(Ada, 72 MB L2) —
> 에서 측정했고 양쪽 모두 FlowTT 최速([[예: Amazon e2e 4090 FlowTT NNN vs EcoRec NNN = N.N×]]).
> 이 checkpoint는 커널이 이미 공유 메모리에 들고 있는 ~1 KB 타일이라 L2 크기와 무관하게 상주 —
> L2 용량이 FlowTT를 제약하지 않습니다.

**PDF — add a small cross-architecture table (e.g. Tab.R7), fill from the run:**
> **NOTE (superseded):** the e2e rows below replicate one table F times — an artifact. The final
> Tab.R7 uses **single-table latency only** (no replication). The submitted real-data e2e (Tab.R3b)
> is a single full real dataset: Amazon CDs FlowTT 11.1 / EcoRec 17.9 / EL-Rec 22.6 ms (no replication).
| workload | metric | A6000 (6 MB L2) | RTX 4090 (72 MB L2) | FlowTT fastest? |
|---|---|---|---|---|
| Amazon CDs inf (emb-only) | FlowTT / EcoRec | 2.11 / 9.47 ms | 0.76 / 1.47 ms | yes |
| Video_Games inf (emb-only) | FlowTT / EcoRec | 0.80 / 1.23 ms | 0.52 / 0.75 ms | yes |
| MovieLens train (emb-only) | FlowTT / EcoRec | 4.40 / 5.22 ms | 2.46 / 3.08 ms | yes |

Caption: "FlowTT's advantage reproduces across a 12× L2 range (6→72 MB); the ~1 KB checkpoint is
held on both, so the method is not L2-size-sensitive." (Add this `add_table(...)` block in
`make_rebuttal_pdf.py` on the page with Fig.R2, and reference it from the C-HW body line.)

**Also record as Exp18 in REBUTTAL_RESULTS.md** and update `REBUTTAL_INDEX.md` open-items (move the
"cross-architecture L2 not measured" caveat to "resolved").

## Current state (as of this handoff)
- Submission answer: `REBUTTAL_SUBMISSION.md` — English BODY **exactly ≤2000 chars** + Korean +
  PDF spec. PDF: `FlowTT_879_response.pdf` (4 pages, from `make_rebuttal_pdf.py`).
- All cited numbers verified against raw logs; BODY/PDF contain **no insider terms**
  (PIPE_STAGES, Q1·Q2·R2, tw/wo/bw, cache, Exp#, npz all removed) and **no OOM-necessity framing**.
- Open items (future hardware): **cross-architecture L2 (this doc)**, inter-node comm, 4-core kernel.
- New scripts this round: `rebuttal_mh_e2e.py` (real e2e), `rebuttal_multihot.py` (latency),
  `rebuttal_ttrec_cache.py` + `rebuttal_movielens_acc.py` (accuracy, appendix-only), `build_amazon_vg.py`.
