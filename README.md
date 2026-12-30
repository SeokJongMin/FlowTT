# FlowTT: Exploiting Computation Flow Reuse in Irregular Tensor-Train Embedding

Code, benchmark harnesses, and raw experiment logs for

> Jongmin Seok and Chae Eun Rhee. **FlowTT: Exploiting Computation Flow Reuse in Irregular
> Tensor-Train Embedding.** IEEE/ACM International Conference on Computer-Aided Design (ICCAD '26),
> San Jose, CA, USA. https://doi.org/10.1145/3831252.3834112

The paper PDF is in [`paper/FlowTT_ICCAD2026.pdf`](paper/FlowTT_ICCAD2026.pdf).

FlowTT is a flow-aware GPU execution framework for Tensor-Train (TT) embedding lookup in
recommendation models (DLRM). It reformulates TT gather as a set of prefix-shared irregular
computation flows and combines

- **prefix-based unique index selection** (flow-aligned index grouping),
- a **fused TT-embedding kernel** (cuBLASDx tensor-core GEMM pipeline with on-chip intermediate
  retention), and
- **persistent-thread scheduling with chunk-based work stealing and L2 checkpointing** for
  load balance under skewed prefix frequencies.

On Meta's synthetic DLRM benchmarks (Meta-240/480/788) at batch size 32,768, FlowTT reduces
embedding latency by up to 42.2 % (inference) and 49.2 % (training) versus EcoRec, with the lowest
inference peak memory.

---

## Repository layout

| Path | What it is |
|---|---|
| `dlrm_pytorch.py`, `dlrm_models.py`, `dlrm_distributed.py`, `dlrm_utils.py`, `dlrm_dataloader.py`, `data_preprocess.py` | Distributed PyTorch DLRM used as the research codebase (bottom MLP → embeddings → interaction → top MLP; DDP for MLPs, table-wise model parallel for embeddings). `--embedding-type` selects the embedding implementation. |
| `embedding_kernels/flowtt/` | **The FlowTT kernel** (`cuda_kernels/flowtt.cu`, `flowtt_wrapper.cpp`) and its PyTorch module (`model.py`, class `TTEmbeddingBagGF`). |
| `embedding_kernels/flowtt_{no_optim,pt_ws,no_dedup,unique_only}/` | Ablation variants used in §4.4–4.5 (Table 3, Fig. 9): no scheduling optimisation / persistent threads + work stealing without L2 checkpoint / no deduplication / exact-dedup only. |
| `embedding_kernels/{ecorec,elrec,fbttrec}/` | Baseline TT-embedding kernels (EcoRec, EL-Rec, FBTT / TT-Rec) wrapped for the DLRM harness. Third-party code, lightly modified (see *Third-party code*). |
| `embedding_test/tt_emb_perf.py`, `embedding_test/run.sh` | **Embedding-only latency micro-benchmark** (single GPU, CUDA-event timed, data movement excluded). Source of the ablation and batch-size-scaling numbers and of the rebuttal sweeps (`rebuttal_runner*.sh` + `jobs_*.txt`). |
| `paper_bench/` | EcoRec SC '24 artifact tree with FlowTT plugged in under its early name **FlashTT** (`paper_bench/ecorec/flashtt/`). `paper_bench/figure11/{run.sh,tt_emb_perf.py}` produced the Meta-240/480/788 latency & peak-memory numbers of Table 2 / Fig. 7; `figure10/` the distributed end-to-end runs. |
| `test.sh` | Driver for full-DLRM runs (`run_test_{kaggle,terabyte,meta,avazu,aliccp}` functions, optional Nsight capture). |
| `scripts/` | Data builders (`build_amazon_*.py`, `build_meta_full_npz.py`), Zipf workload generator + prefix-sharing analysis (`generate_zipf.py`, `analyze_prefix.py`, `run_zipf_sensitivity.sh`), `train_e2e.sh`, `parse_results.py`. |
| `rebuttal/` | ICCAD '26 rebuttal package: reviews, the submitted response and evidence appendix (`docs/`), experiment scripts (`scripts/rebuttal_*.py`, figure/table generators), and two self-contained full-dataset reproduction packages (`fulldata_repro/`, `full_latency/`) that were also run on an RTX 4090 for the cross-architecture study. Start from `rebuttal/docs/REBUTTAL_INDEX.md`. |
| `results/` | Raw text logs of every experiment (see *Results index*). Binary profiles (`.nsys-rep`, `.sqlite`) and model checkpoints are intentionally not in git. |
| `setup.sh`, `ttrec.yaml` | Environment bootstrap (pip pins + kernel builds) and the exported conda env. |
| `CLAUDE.md` | Developer notes on the codebase (entry points, kernel build system, data formats, gotchas). |

---

## Environment

- Linux, NVIDIA GPU with CC ≥ 8.0 (paper: **RTX A6000**, CC 8.6, 48 GB; cross-architecture check:
  RTX 4090, CC 8.9). bf16/fp32 only; the FlowTT kernel computes in FP32 via cuBLASDx tensor cores.
- CUDA Toolkit **12.8**, **MathDx 25.06** (cuBLASDx) at `MATHDX_ROOT` (default `/opt/nvidia/mathdx/25.06`).
- Python 3.11/3.12, PyTorch ≥ 2.8 (cu128), `torchrec 1.5.0`, `fbgemm-gpu 1.5.0`. The paper's
  measurements used Python 3.11.15 / PyTorch 2.10.0 (Table 1); the rebuttal used the conda env
  `ttrec` (Python 3.12, PyTorch 2.8+cu128).

```bash
conda env create -f ttrec.yaml          # or create your own env and run:
bash setup.sh                           # pip pins + builds ecorec / fbttrec / elrec kernels
```

### Building the FlowTT kernel

The kernel is specialised at compile time per `(embedding_dim, r1, r2)` through `-DQ_*` /
`-DTT_RANK_*` macros. `model.py:import_kernel_module()` loads `build_{dim}_{r1}_{r2}/` and
auto-builds it on first use (it also re-execs Python once to inject `LD_LIBRARY_PATH`; harmless).
To pre-build one configuration:

```bash
cd embedding_kernels/flowtt
BUILD_VERSION=32_32_32 MKL_THREADING_LAYER=GNU python setup.py build_ext --build-lib build_32_32_32
```

- Three TT cores only (`Q_1..Q_3`, `TT_RANK_1..2`).
- `PIPE_STAGES` (default 4) controls the shared-memory pipeline depth; rank 64 needs `PIPE_STAGES=8`.
- `FLOWTT_L2_FRAC` (0–0.75) sets the persisting-L2 budget for inter-block checkpoint reuse
  (`cudaLimitPersistingL2CacheSize`); 0 disables the L2 checkpoint.
- Correctness check against a `torch.bmm` TT reference: `python test_backward.py` (forward + backward).

---

## Datasets

All loaders expect the data under `/data/sjm/` (paths are hard-coded in `test.sh`, the runner
scripts and `rebuttal/*`; adjust `--data-path` / `DATA_ROOT` for another host).

| Dataset | Used for | Preparation |
|---|---|---|
| Meta synthetic DLRM 2022 (Meta-240/480/788) | Main results (Table 2, Fig. 7–9) | `git clone https://github.com/facebookresearch/dlrm_datasets` then `python paper_bench/data/ds22_process.py` → `dlrm_pt/2022/splits/` (multi-hot `KeyedJaggedTensor` chunks). |
| Criteo Kaggle / Terabyte | Accuracy & full-DLRM training (rebuttal C.1) | `data_preprocess.py` (npz with `X_int, X_cat, y, counts`). |
| Avazu, Ali-CCP | Prefix-sharing sensitivity (rebuttal A.2/B.2) | same npz format via `data_preprocess.get_realworld_dataloader()`. |
| MovieLens-25M, Amazon CDs / Video_Games | Real multi-hot generality & cardinality scaling (rebuttal Exp9c/12/16–22) | `scripts/build_amazon_*.py`, `rebuttal/fulldata_repro/scripts/build_full_users.py`. |
| Zipf synthetic | Skew sensitivity (Fig. R2) | `scripts/generate_zipf.py --alpha A`. |

---

## Running

### 1. Embedding-only latency (paper harness for ablations / batch-size scaling)

```bash
cd embedding_test
CUDA_VISIBLE_DEVICES=0 torchrun --nnodes=1 --nproc-per-node=1 tt_emb_perf.py \
  --dataset-type meta --data-path /data/sjm/ecorec/dlrm_pt/2022/splits --num-sparse-features=788 \
  --local-mini-batch-size=32768 --embedding-dim=32 --tt-rank="32,32" \
  --embedding-type=flowtt --inference-only --log-file=results.txt
# --embedding-type ∈ {flowtt, flowtt_no_optim, flowtt_pt_ws, flowtt_no_dedup, flowtt_unique_only,
#                     ecorec, elrec, fbttrec, pytorch}; drop --inference-only for a training step.
bash run.sh                                   # the sweep behind Fig. 9 (Nsight capture per run)
bash rebuttal_runner.sh jobs_meta240_bs32k.txt # dim × rank × method matrix on 4 GPUs
```

### 2. Meta-240/480/788 latency & peak memory (Table 2, Fig. 7) — `paper_bench/`

```bash
cd paper_bench && bash setup.sh && export PYTHONPATH=$PWD:$PYTHONPATH
bash figure11/run.sh          # FlashTT (=FlowTT) / EcoRec / ELRec / FBTT × {240,480,788} × {32k,16k,8k}
```

### 3. Full DLRM end-to-end (§4.3, Fig. 8)

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nnodes=1 --nproc-per-node=4 dlrm_pytorch.py \
  --feature-interaction-op=cat --dataset-type meta \
  --data-path /data/sjm/ecorec/dlrm_pt/2022/splits --num-sparse-features=788 \
  --num-dense-features=13 --bottom-mlp-sizes=256,512,256 --top-mlp-sizes=512,256,128,1 \
  --embedding-dim=32 --tt-rank=32,32 --local-mini-batch-size=8192 \
  --embedding-type=flowtt --pipeline-type=wo --num-workers 32
# --pipeline-type wo|bw|tw (no overlap / batch-wise / table-wise), --inference-only, --nvtx
```

`test.sh` wraps these invocations per dataset. Time per iteration and peak memory go to `--log-file`.

### 4. Rebuttal experiments

Run the scripts from the repository root with `PYTHONPATH=.` (they import `dlrm_models` /
`dlrm_utils`):

```bash
PYTHONPATH=. MKL_THREADING_LAYER=GNU python rebuttal/scripts/rebuttal_multihot.py \
  --embedding-type flowtt --cache /data/sjm/amazon_cds_multihot_batch.npz --train --log-file out.txt
bash rebuttal/fulldata_repro/run_all.sh     # Tab. R2/R5/R3b/Fig. R3, all-users full datasets
```

The reviewer questions, the submitted 2000-character response, and the per-experiment evidence
(Exp1–Exp22) are in `rebuttal/docs/`.

---

## Results index (`results/`)

| Directory | Contents | Paper / rebuttal reference |
|---|---|---|
| `results/paper_meta_bench/figure11/` | `results_*.txt` from `paper_bench/figure11/run.sh`: FlashTT/EcoRec/ELRec/FBTT forward time, total time, peak memory on Meta-240/480/788 × batch 8k–32k | Table 2, Fig. 7 |
| `results/paper_meta_bench/figure10/`, `figure16/`, `table1/` | Distributed DLRM end-to-end (`time_per_iter`, peak memory) and pipeline-variant runs from the EcoRec artifact scripts | §4.3 |
| `results/embedding_latency/` | `tt_emb_perf.py` logs: ablation variants (`results*.txt`), validation runs (`val_*`, `seqval_*`), rank-64 `PIPE_STAGES=8` check (`ps8_r64.*`), end-to-end breakdown (`results_last.txt`) | Table 3, Fig. 8, Fig. 9 |
| `results/embedding_latency/rebuttal_sweep/` | dim ∈ {16,32,64} × rank ∈ {8,16,32,64} × method matrix at batch 8k/32k (`.txt` = timing, `.run` = console) | Rebuttal Exp1, Tab. R1 |
| `results/dlrm_e2e/` | Full-DLRM torchrun logs per dataset/method/dim/rank (`*_local_bs8192_emb*_tr*.log`, `results_test_*.txt`) | Rebuttal B.1, C.1 |
| `results/rebuttal/results/`, `results/rebuttal/logs/` | Accuracy (AUC) runs, prefix statistics, multi-hot latency (MovieLens / Amazon), distributed comm, re-measurements; `logs/run_*.sh` are the exact drivers | Rebuttal Exp2–Exp22 |
| `results/zipf_sensitivity/` | Zipf α ∈ {1.1,1.5,2.0,3.0} prefix statistics and FlowTT training logs | Fig. R2 |
| `rebuttal/fulldata_repro/results/`, `rebuttal/full_latency/logs/` | RTX 4090 full-dataset re-measurements | Tab. R5/R7, Exp18/22 |

Nsight Systems profiles (`*.nsys-rep`, ~5 GB) and trained checkpoints (`model_pt/`, ~21 GB) were
kept out of the repository; they exist only in the offline backup of the original working tree.

---

<!-- ## Bug fixes (2026-09-29)

The FlowTT backward pass shipped with the ICCAD '26 submission did **not** compute correct
gradients; `test_backward.py` failed on every core gradient while the forward pass matched the
reference. Five defects were found and fixed in `embedding_kernels/flowtt/` (and in the four ablation
variants and `paper_bench/ecorec/flashtt/`, which share the same backward code):

1. `cublasdx::copy` copies by *logical* index, so the transposed shared-memory views used as copy
   destinations (`ping_pong_sB_T`, `tiled_sA_T`/`sA_T`, `sD_T`) scrambled the B/A/D operands of every
   backward GEMM. The copies now target same-shape row-major views of the same memory.
2. The gradient-aggregation bound was wrong when a prefix ended exactly at a sub-chunk boundary
   (work chunk larger than the on-chip E buffer), dropping the whole next sub-chunk.
3. The inter-block L2 checkpoint (`lock` / `save_unique_I12` / `intermediate_buffer`) had no
   `__threadfence()` acquire/release pair.
4. The work-stealing loops (forward and backward) rewrote the shared `s_unique_count` without a
   barrier after the previous read, which corrupted long multi-chunk prefixes under GPU contention.
5. `model.py` passed a non-contiguous `grad_output` (a `torch.cat`/`stack` view from the DLRM feature
   interaction) to the kernel, which assumes a row stride of `embedding_dim`; it is now made contiguous.

After the fixes `test_backward.py` passes (relative error ~1e-6 up to batch 65,536), the fused SGD update
matches an autograd reference step for step, and FlowTT trains on Criteo Kaggle at the same accuracy as
EcoRec (test AUC 0.762 vs 0.765 at TT lr 1.0, dense 0.791). Latency is unchanged: on the same GPU the
patched kernel measures 1.38 / 1.18 / 1.31 ms (inference) and 5.63 / 4.26 / 4.62 ms (training) per table on
Meta-240/480/788 at batch 32,768 versus 1.39 / 1.18 / 1.33 and 5.49 / 4.15 / 4.52 ms before the fix, i.e. the
numbers reported in Table 2 still hold. Note that the accuracy experiments in `rebuttal/` were run before
these fixes: in those runs the TT cores received a negligible update, so the reported AUCs reflect the
MLPs only. Prebuilt `build_*/` directories from before the fix must be deleted so the kernel is rebuilt. -->

## Notes and known limitations

- Kernel hard-wired to **3 TT cores**; 4+ cores need a kernel rewrite.
- `dim=32, rank=64` exceeds SM shared memory at the default `PIPE_STAGES=4`; use `PIPE_STAGES=8`
  (FlowTT is then no longer the fastest — see rebuttal Exp9/11).
- TT cores need a smaller learning rate than dense tables (0.01 vs 0.05).
- The Meta loader lazily `torch.load`s 788 files per batch; use `--num-workers 32` or the npz cache
  (`scripts/build_meta_full_npz.py`). `--iters -1` is not supported; pass the exact batch count.
- The standalone embedding ordering (FlowTT fastest) is what the paper reports; full-DLRM wall time
  on the `.pt` Meta loader is I/O-dominated unless the cache is used.

## Third-party code

- `embedding_kernels/fbttrec/`, `paper_bench/FBTT-Embedding/` — [FBTT-Embedding](https://github.com/facebookresearch/FBTT-Embedding) (MIT), with small build/ops modifications and a `ttrec/` wrapper.
- `embedding_kernels/ecorec/`, `paper_bench/ecorec/` — EcoRec (SC '24 artifact, *Accelerating Distributed DLRM Training with Optimized TT Decomposition and Micro-Batching*), modified to host FlashTT/FlowTT and the harness changes.
- `embedding_kernels/elrec/`, `paper_bench/elrec_ext/` — EL-Rec (SC '22) Efficient_TT kernel as shipped in the EcoRec artifact.

These are included for reproducibility of the baselines; their original licenses apply.

## Citation

```bibtex
@inproceedings{seok2026flowtt,
  author    = {Seok, Jongmin and Rhee, Chae Eun},
  title     = {FlowTT: Exploiting Computation Flow Reuse in Irregular Tensor-Train Embedding},
  booktitle = {IEEE/ACM International Conference on Computer-Aided Design (ICCAD '26)},
  year      = {2026},
  address   = {San Jose, CA, USA},
  publisher = {ACM},
  doi       = {10.1145/3831252.3834112}
}
```
