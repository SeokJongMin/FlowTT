# FlowTT: Exploiting Computation Flow Reuse in Irregular Tensor-Train Embedding

Code, benchmark harnesses, and raw experiment logs for:

> Jongmin Seok and Chae Eun Rhee. **FlowTT: Exploiting Computation Flow Reuse in Irregular Tensor-Train Embedding.** IEEE/ACM International Conference on Computer-Aided Design (ICCAD '26), November 08–12, 2026, San Jose, CA, USA.  
> DOI: https://doi.org/10.1145/3831252.3834112 | Paper PDF (arXiv): https://arxiv.org/pdf/2609.03459

FlowTT is a flow-aware GPU execution framework for Tensor-Train (TT) embedding lookup in recommendation models (DLRM). It reformulates TT gather as a set of prefix-shared irregular computation flows and combines:

- **Flow-aligned prefix-based index grouping** (sort & unique, mixed-radix conversion, and run-length encoding),
- **A fused TT-embedding CUDA kernel** (cuBLASDx tensor-core GEMM pipeline with on-chip shared-memory intermediate retention and ping-pong prefetching), and
- **Persistent-thread scheduling with chunk-based work stealing and L2 checkpointing** (`cudaLimitPersistingL2CacheSize`) to preserve reuse under skewed prefix frequencies.

On Meta's synthetic DLRM benchmarks (Meta-240, Meta-480, and Meta-788) at batch size 32,768, FlowTT reduces embedding latency by up to **42.2%** (inference) and **49.2%** (training) relative to EcoRec, while achieving the lowest inference peak memory usage.

## Quickstart

```bash
# 1. Create the conda environment (or use your own Python 3.11/3.12 + CUDA 12.8 env)
conda env create -f ttrec.yaml
conda activate ttrec

# 2. Install dependencies & build baseline CUDA kernels (EcoRec, FBTT, EL-Rec)
#    Set MATHDX_ROOT if NVIDIA MathDx is installed outside /opt/nvidia/mathdx/25.06
export MATHDX_ROOT=/opt/nvidia/mathdx/25.06
bash setup.sh --build-flowtt --flowtt-config 32_32_32

# 3. Verify FlowTT forward & backward correctness against a torch.bmm reference (no dataset needed)
bash reproduce_paper.sh --exp check

# 4. Run a 1-minute smoke test before launching full paper sweeps
bash reproduce_paper.sh --exp fig7 --data-path /path/to/dlrm_pt/2022/splits --quick
```

## Environment & Requirements

- **OS & GPU**: 64-bit Linux, NVIDIA GPU with Compute Capability **≥ 8.0** (paper: RTX A6000, CC 8.6, 48 GB; cross-architecture validation: RTX 4090, CC 8.9). The FlowTT kernel computes in FP32 via cuBLASDx tensor cores.
- **CUDA & MathDx**: CUDA Toolkit **12.8** and **NVIDIA MathDx 25.06** (cuBLASDx) pointed to by `MATHDX_ROOT` (default: `/opt/nvidia/mathdx/25.06`).
- **Python & PyTorch**: Python 3.11/3.12, PyTorch ≥ 2.8 (`cu128`), `torchrec==1.5.0`, `fbgemm-gpu==1.5.0`. Paper measurements used Python 3.11.15 / PyTorch 2.10.0 (Table 1).

### Setup & FlowTT Kernel Builds

`setup.sh` installs PyTorch (`cu128`), TorchRec, Python dependencies, and compiles the baseline kernels (`ecorec`, `fbttrec`, `elrec`) from the local repository path:

```bash
bash setup.sh                                         # Dependencies + baseline kernels only
bash setup.sh --build-flowtt                          # Also pre-build FlowTT (32_32_32)
bash setup.sh --build-flowtt --flowtt-config 64_32_32 # Pre-build a specific <dim>_<r1>_<r2> config
```

FlowTT specializes its CUDA kernel at compile time per `(embedding_dim, r1, r2)` via `-DQ_*` and `-DTT_RANK_*` macros. `embedding_kernels/flowtt/model.py` loads `build_{dim}_{r1}_{r2}/` and automatically builds it on first use if missing (it re-execs Python once to inject `LD_LIBRARY_PATH`).

- **TT core count**: Hard-wired to **3 TT cores** (`Q_1..Q_3`, `TT_RANK_1..2`).
- **`PIPE_STAGES`**: Controls shared-memory pipeline depth (default `4`). For `dim=32, rank=64`, `setup.py` automatically sets `PIPE_STAGES=8` to stay within SM shared-memory limits unless overridden via `PIPE_STAGES`.
- **`FLOWTT_L2_FRAC`**: Persisting L2 cache fraction (`0`–`0.75`) for inter-block checkpointing (`0` disables L2 checkpointing).

## Datasets

Set `DATA_ROOT` (default: `./data`) or pass `--data-path` directly to any runner script.

| Dataset | Used for | Preparation |
|---|---|---|
| Meta synthetic DLRM 2022 (`Meta-240/480/788`) | Main paper results (§4.2–4.5, Table 2–3, Fig. 7–9) | Clone [facebookresearch/dlrm\_datasets](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2Ffacebookresearch%2Fdlrm_datasets) and run `python paper_bench/data/ds22_process.py` to generate `dlrm_pt/2022/splits/` (multi-hot `KeyedJaggedTensor` chunks + `num_indices_per_key.pt`). |
| Criteo Kaggle / Terabyte | Accuracy & full-DLRM benchmarks | Preprocess via `data_preprocess.py` (`*_processed.npz` with `X_int, X_cat, y, counts`). |
| Avazu / Ali-CCP | Prefix-sharing & full-DLRM sensitivity | Same `.npz` format loaded by `data_preprocess.get_realworld_dataloader()`. |
| MovieLens-25M / Amazon CDs & Video_Games | Real multi-hot generality & cardinality scaling | `scripts/build_amazon_*.py` and `rebuttal/fulldata_repro/scripts/build_full_users.py`. |
| Zipf synthetic | Skew sensitivity sweep | `scripts/generate_zipf.py --alpha <A>`. |

## Reproducing Paper Experiments (ICCAD '26)

Use `reproduce_paper.sh` to run any experiment from Section 4 of the paper. Logs are saved under `slogs/paper_repro/` by default.

| Paper Reference | Experiment | Command |
|---|---|---|
| §4.1 Correctness | Forward + backward numerical equivalence vs. `torch.bmm` | `bash reproduce_paper.sh --exp check` |
| §4.2 Fig. 7 & Table 2 | Inference & training latency / peak memory on Meta-240/480/788 × batch 8k–32k (`fbttrec`, `elrec`, `ecorec`, `flowtt`) | `bash reproduce_paper.sh --exp fig7 --data-path <META_SPLITS> --gpu 0` |
| §4.3 Fig. 8 | End-to-end training latency breakdown on Meta-788 (index grouping / forward / backward) | `bash reproduce_paper.sh --exp fig8 --data-path <META_SPLITS> --gpu 0 --profile` |
| §4.4 Table 3 | Dynamic scheduling & L2 checkpoint ablation (`flowtt_no_optim` vs. `flowtt_pt_ws` vs. `flowtt`, Meta-788, bs=32768) | `bash reproduce_paper.sh --exp table3 --data-path <META_SPLITS> --gpu 0` |
| §4.5 Fig. 9 | Prefix-based reuse ablation (`flowtt_no_dedup` vs. `flowtt_unique_only` vs. `flowtt`, Meta-788, bs=8k–32k) | `bash reproduce_paper.sh --exp fig9 --data-path <META_SPLITS> --gpu 0` |
| §4.2 Full DLRM E2E | Multi-GPU full DLRM training on Meta-788 (`flowtt` vs. `ecorec`) | `bash reproduce_paper.sh --exp e2e --data-path <META_SPLITS> --multi-gpus 0,1,2,3` |
| All Experiments | Run all of the above sequentially | `bash reproduce_paper.sh --exp all --data-path <META_SPLITS>` |

Useful flags for `reproduce_paper.sh`:
- `--quick`: Smoke-test subset (Meta-240, batch size 8192, 2 iterations) to verify your environment rapidly.
- `--dry-run`: Print the exact commands without executing them.
- `--profile`: Enable Nsight Systems (`nsys`) capture into `slogs/paper_repro/nsys_report/` (off by default).
- `--dim`, `--tt-rank`, `--l2-frac`: Override embedding dimension, TT ranks, or `FLOWTT_L2_FRAC`.

## Running Custom Benchmarks

### 1. Embedding-Only Micro-Benchmark (`embedding_test/run.sh`)

Measures isolated single-GPU embedding latency and peak memory (excluding host-to-device data movement):

```bash
# Run FlowTT and baselines on Meta-788 at batch sizes 8192, 16384, 32768 (inference)
bash embedding_test/run.sh \
  --dataset meta \
  --data-path /path/to/dlrm_pt/2022/splits \
  --models flowtt,ecorec,elrec,fbttrec \
  --features 788 \
  --batch-sizes 8192,16384,32768 \
  --gpus 0

# Add --train to measure training steps, or --profile to enable Nsight Systems capture
bash embedding_test/run.sh --help
```

### 2. Full Multi-GPU DLRM Benchmark (`test.sh`)

Runs end-to-end distributed DLRM (bottom MLP → embeddings → feature interaction → top MLP; DDP for MLPs, table-wise model parallel for embeddings):

```bash
# 4-GPU training comparison across Meta-788
bash test.sh \
  --dataset meta \
  --models flowtt,ecorec,elrec,fbttrec \
  --gpus 0,1,2,3 \
  --features 788 \
  --batch-sizes 8192 \
  --dims 32 \
  --tt-ranks "32,32" \
  --data-path /path/to/dlrm_pt/2022/splits \
  --num-workers 32

# Sweep multiple dimensions and TT ranks on Avazu
bash test.sh \
  --dataset avazu \
  --models flowtt,ecorec \
  --gpus 0,1,2,3 \
  --dims 16,32,64 \
  --tt-ranks "32,32;16,16;8,8" \
  --data-root /path/to/data

# See all options (--inference-only, --profile, --epochs, --iters, etc.)
bash test.sh --help
```

### 3. Legacy EcoRec Artifact Tree (`paper_bench/`) & Rebuttal Scripts (`rebuttal/`)

- `paper_bench/figure11/` reproduces the original EcoRec SC '24 harness with FlowTT integrated under its early name `FlashTT`.
- `rebuttal/scripts/` and `rebuttal/fulldata_repro/` contain the ICCAD '26 rebuttal experiments (accuracy, Zipf skew, MovieLens-25M / Amazon multi-hot traces, and RTX 4090 cross-architecture measurements). Start from `rebuttal/docs/REBUTTAL_INDEX.md`.

## Repository Layout

| Path | Description |
|---|---|
| `reproduce_paper.sh` | One-command driver mapped directly to every figure and table in Section 4 of the ICCAD '26 paper. |
| `setup.sh`, `ttrec.yaml` | Portable environment bootstrap (PyTorch/TorchRec + baseline CUDA extensions + optional FlowTT pre-build) and conda spec. |
| `test.sh` | CLI-driven multi-GPU full-DLRM benchmark runner supporting Meta, Kaggle, Terabyte, Avazu, and Ali-CCP. |
| `dlrm_pytorch.py`, `dlrm_models.py`, `dlrm_distributed.py`, `dlrm_utils.py`, `dlrm_dataloader.py`, `data_preprocess.py` | Distributed PyTorch DLRM implementation; `--embedding-type` selects the embedding backend. |
| `embedding_kernels/flowtt/` | **FlowTT CUDA/cuBLASDx kernel** (`cuda_kernels/flowtt.cu`, `flowtt_wrapper.cpp`), PyTorch wrapper (`model.py`), and correctness test (`test_backward.py`). |
| `embedding_kernels/flowtt_{no_optim,pt_ws,no_dedup,unique_only}/` | Ablation variants used in §4.4–4.5 (Table 3, Fig. 9). |
| `embedding_kernels/{ecorec,elrec,fbttrec}/` | Baseline TT-embedding kernels (EcoRec, EL-Rec, FBTT / TT-Rec) wrapped for the DLRM harness. |
| `embedding_test/tt_emb_perf.py`, `embedding_test/run.sh` | Single-GPU embedding-only latency & memory micro-benchmark harness. |
| `paper_bench/` | EcoRec SC '24 artifact tree with FlowTT integrated as `FlashTT`. |
| `scripts/` | Dataset builders (`build_amazon_*.py`, `build_meta_full_npz.py`), Zipf workload generator (`generate_zipf.py`), prefix-sharing analyzer (`analyze_prefix.py`), and result parsers. |
| `rebuttal/` | ICCAD '26 rebuttal documentation, experiment scripts, and RTX 4090 reproduction packages. |
| `results/` | Raw text logs for all paper and rebuttal experiments (binary `.nsys-rep` profiles and checkpoints are excluded from git). |

## Results Index (`results/`)

| Directory | Contents | Paper / Rebuttal Reference |
|---|---|---|
| `results/paper_meta_bench/figure11/` | Forward time, total time, and peak memory on Meta-240/480/788 × batch 8k–32k | Table 2, Fig. 7 |
| `results/paper_meta_bench/figure10/`, `figure16/`, `table1/` | Distributed DLRM end-to-end and pipeline-variant runs | §4.2–4.3 |
| `results/embedding_latency/` | Ablation variants (`results*.txt`), validation runs, rank-64 `PIPE_STAGES=8` check, breakdown logs | Table 3, Fig. 8, Fig. 9 |
| `results/embedding_latency/rebuttal_sweep/` | `dim ∈ {16, 32, 64} × rank ∈ {8, 16, 32, 64}` method matrix | Rebuttal Exp1, Tab. R1 |
| `results/dlrm_e2e/` | Multi-GPU full-DLRM logs across datasets, dims, and ranks | Rebuttal B.1, C.1 |
| `results/rebuttal/` & `results/zipf_sensitivity/` | AUC accuracy, prefix statistics, real multi-hot traces, Zipf α sweeps | Rebuttal Exp2–22, Fig. R2 |

## Notes and Known Limitations

- The CUDA kernel supports **3 TT cores**; 4+ cores require a kernel rewrite.
- `dim=32, rank=64` requires `PIPE_STAGES=8` (automatically applied by `embedding_kernels/flowtt/setup.py`) to fit within SM shared memory.
- TT cores require a smaller learning rate than dense tables (e.g., `0.01` vs. `0.05`).
- The Meta `.pt` loader reads 788 per-feature files per batch; pass `--num-workers 32` (default in `test.sh`) or pre-cache via `scripts/build_meta_full_npz.py` to avoid I/O bottlenecks. `--iters` must be `>= 0` (pass the exact batch count).

## Third-Party Code

- `embedding_kernels/fbttrec/`, `paper_bench/FBTT-Embedding/` — [FBTT-Embedding](https://github.com/facebookresearch/FBTT-Embedding) (MIT), with minor build/ops modifications.
- `embedding_kernels/ecorec/`, `paper_bench/ecorec/` — EcoRec (SC '24 artifact), adapted to host FlowTT (`FlashTT`) and benchmark extensions.
- `embedding_kernels/elrec/`, `paper_bench/elrec_ext/` — EL-Rec (SC '22) `Efficient_TT` kernel as shipped in the EcoRec artifact.

Original licenses apply to all third-party components.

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
