#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"

# Defaults
EXP="all"
DATA_PATH="${DATA_ROOT:-${ROOT_DIR}/data}/ecorec/dlrm_pt/2022/splits"
GPU_SINGLE="${CUDA_VISIBLE_DEVICES:-0}"
GPU_MULTI="0,1,2,3"
DIM=32
TT_RANK="32,32"
L2_FRAC="${FLOWTT_L2_FRAC:-0.5}"
OUT_DIR="${ROOT_DIR}/slogs/paper_repro"
ENABLE_PROFILE=0
QUICK_MODE=0
DRY_RUN=0

usage() {
    cat <<EOF
Usage: bash reproduce_paper.sh [OPTIONS]

Reproduce the experiments from the ICCAD '26 FlowTT paper:
  "FlowTT: Exploiting Computation Flow Reuse in Irregular Tensor-Train Embedding"

Experiments (--exp):
  check    Numerical correctness check (forward + backward vs torch.bmm reference)
  fig7     Sec 4.2 / Fig. 7 & Table 2: Inference & Training latency/memory on Meta-240/480/788
           across batch sizes {8192, 16384, 32768} for FBTT, EL-Rec, EcoRec, FlowTT
  table2   Alias for 'fig7' (32,768 batch subset if combined with --table2-only; full sweep by default)
  fig8     Sec 4.3 / Fig. 8: End-to-end training latency breakdown on Meta-788 (use --profile for NVTX)
  table3   Sec 4.4 / Table 3: Dynamic scheduling & L2 checkpoint ablation on Meta-788 (bs=32768)
           (flowtt_no_optim vs flowtt_pt_ws vs flowtt)
  fig9     Sec 4.5 / Fig. 9: Prefix-based reuse ablation on Meta-788 across {8192, 16384, 32768}
           (flowtt_no_dedup vs flowtt_unique_only vs flowtt)
  e2e      Sec 4.2: Full multi-GPU DLRM training comparison on Meta-788 (FlowTT vs EcoRec)
  all      Run check -> fig7 -> fig8 -> table3 -> fig9 -> e2e (default)

Options:
  --exp NAME          Experiment to run (default: ${EXP})
  --data-path DIR     Path to Meta 2022 splits dir containing num_indices_per_key.pt
                      (default: ${DATA_PATH})
  --gpu ID            Single GPU ID for embedding benchmarks (default: ${GPU_SINGLE})
  --multi-gpus LIST   GPU list for full DLRM E2E (default: ${GPU_MULTI})
  --dim N             Embedding dimension (default: ${DIM})
  --tt-rank R1,R2     TT ranks (default: ${TT_RANK})
  --l2-frac F         FLOWTT_L2_FRAC persisting L2 cache fraction (default: ${L2_FRAC})
  --out-dir DIR       Directory for logs and Nsight profiles (default: ${OUT_DIR})
  --profile           Enable Nsight Systems (nsys) NVTX capture
  --quick             Smoke-test mode (Meta-240, bs=8192, iters=2) to verify environment quickly
  --dry-run           Print commands without executing them
  -h, --help          Show this help message

Examples:
  # 1. Verify installation & kernel math (no dataset required)
  bash reproduce_paper.sh --exp check

  # 2. Quick 1-minute smoke test before full sweep
  bash reproduce_paper.sh --exp fig7 --data-path /path/to/dlrm_pt/2022/splits --quick

  # 3. Reproduce Fig. 7 & Table 2
  bash reproduce_paper.sh --exp fig7 --data-path /path/to/dlrm_pt/2022/splits --gpu 0

  # 4. Reproduce Table 3 & Fig. 9 ablations
  bash reproduce_paper.sh --exp table3 --data-path /path/to/dlrm_pt/2022/splits --gpu 0
  bash reproduce_paper.sh --exp fig9   --data-path /path/to/dlrm_pt/2022/splits --gpu 0
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --exp)        EXP="$2"; shift 2 ;;
        --data-path)  DATA_PATH="$2"; shift 2 ;;
        --gpu)        GPU_SINGLE="$2"; shift 2 ;;
        --multi-gpus) GPU_MULTI="$2"; shift 2 ;;
        --dim)        DIM="$2"; shift 2 ;;
        --tt-rank)    TT_RANK="$2"; shift 2 ;;
        --l2-frac)    L2_FRAC="$2"; shift 2 ;;
        --out-dir)    OUT_DIR="$2"; shift 2 ;;
        --profile)    ENABLE_PROFILE=1; shift ;;
        --quick)      QUICK_MODE=1; shift ;;
        --dry-run)    DRY_RUN=1; shift ;;
        -h|--help)    usage; exit 0 ;;
        *)
            echo "[ERROR] Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

require_dataset() {
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        return
    fi
    if [[ ! -d "${DATA_PATH}" ]]; then
        echo "[ERROR] Meta dataset directory not found: ${DATA_PATH}" >&2
        echo "        Prepare Meta DLRM 2022 splits (see README.md) and pass --data-path <dir>." >&2
        exit 1
    fi
}

if [[ "${ENABLE_PROFILE}" -eq 1 ]] && [[ "${DRY_RUN}" -eq 0 ]]; then
    if ! command -v nsys >/dev/null 2>&1; then
        echo "[ERROR] --profile requires Nsight Systems ('nsys'), which was not found in PATH." >&2
        exit 1
    fi
fi

mkdir -p "${OUT_DIR}"
if [[ "${ENABLE_PROFILE}" -eq 1 ]]; then
    mkdir -p "${OUT_DIR}/nsys_report"
fi

run_cmd() {
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        echo "[DRY-RUN] $*"
    else
        echo "[RUN] $*"
        eval "$@"
    fi
}

run_emb_perf() {
    local tag="$1"
    local emb_type="$2"
    local num_keys="$3"
    local bs="$4"
    local mode="$5"       # infer | train
    local log_file="$6"
    local l2_val="$7"

    local mode_flag=""
    if [[ "${mode}" == "infer" ]]; then
        mode_flag="--inference-only"
    fi

    local iters_flag=""
    if [[ "${QUICK_MODE}" -eq 1 ]]; then
        iters_flag="--iters 2 --warmup-iter 2"
    fi

    local prefix=""
    local nvtx_flag=""
    if [[ "${ENABLE_PROFILE}" -eq 1 ]]; then
        prefix="nsys profile --trace=cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite true --output=${OUT_DIR}/nsys_report/${tag}_${emb_type}_meta${num_keys}_bs${bs}_${mode}"
        nvtx_flag="--nvtx"
    fi

    run_cmd "CUDA_VISIBLE_DEVICES=${GPU_SINGLE} FLOWTT_L2_FRAC=${l2_val} MKL_THREADING_LAYER=GNU ${prefix} \
torchrun --nnodes=1 --nproc-per-node=1 ${ROOT_DIR}/embedding_test/tt_emb_perf.py \
--dataset-type meta --data-path \"${DATA_PATH}\" --num-sparse-features=${num_keys} \
--local-mini-batch-size=${bs} --embedding-dim=${DIM} --tt-rank=\"${TT_RANK}\" \
--embedding-type=${emb_type} ${mode_flag} ${nvtx_flag} ${iters_flag} --log-file=\"${log_file}\""
}

exp_check() {
    echo "=== [check] FlowTT Forward & Backward Numerical Equivalence ==="
    run_cmd "CUDA_VISIBLE_DEVICES=${GPU_SINGLE} MKL_THREADING_LAYER=GNU python ${ROOT_DIR}/embedding_kernels/flowtt/test_backward.py"
}

exp_fig7_table2() {
    require_dataset
    local log_file="${OUT_DIR}/fig7_table2_results.txt"
    echo "=== [fig7 / table2] Meta Latency & Peak Memory Comparison ===" | tee "${log_file}"

    local feats=(240 480 788)
    local batches=(8192 16384 32768)
    if [[ "${QUICK_MODE}" -eq 1 ]]; then
        feats=(240)
        batches=(8192)
    fi

    for mode in infer train; do
        for k in "${feats[@]}"; do
            for bs in "${batches[@]}"; do
                echo "--- Mode=${mode}, Meta-${k}, Batch=${bs} ---" | tee -a "${log_file}"
                for method in fbttrec elrec ecorec flowtt; do
                    run_emb_perf "fig7" "${method}" "${k}" "${bs}" "${mode}" "${log_file}" "${L2_FRAC}"
                done
            done
        done
    done
    echo "Saved Fig. 7 / Table 2 log to ${log_file}"
}

exp_fig8() {
    require_dataset
    local log_file="${OUT_DIR}/fig8_breakdown_results.txt"
    echo "=== [fig8] End-to-End Training Latency Breakdown (Meta-788) ===" | tee "${log_file}"
    if [[ "${ENABLE_PROFILE}" -eq 0 ]]; then
        echo "[NOTE] Pass --profile to capture Nsight Systems (.nsys-rep) for exact Index Grouping / Forward / Backward stage breakdown."
    fi

    local batches=(8192 16384 32768)
    if [[ "${QUICK_MODE}" -eq 1 ]]; then
        batches=(8192)
    fi

    for bs in "${batches[@]}"; do
        echo "--- Meta-788, Batch=${bs} ---" | tee -a "${log_file}"
        run_emb_perf "fig8" "flowtt" 788 "${bs}" "train" "${log_file}" "${L2_FRAC}"
    done
    echo "Saved Fig. 8 log to ${log_file}"
}

exp_table3() {
    require_dataset
    local log_file="${OUT_DIR}/table3_scheduling_ablation.txt"
    echo "=== [table3] Ablation: Static vs PT+WS vs PT+WS+L2 (Meta-788, bs=32768) ===" | tee "${log_file}"

    local bs=32768
    if [[ "${QUICK_MODE}" -eq 1 ]]; then
        bs=8192
    fi

    run_emb_perf "table3_static" "flowtt_no_optim" 788 "${bs}" "infer" "${log_file}" "0"
    run_emb_perf "table3_pt_ws"  "flowtt_pt_ws"    788 "${bs}" "infer" "${log_file}" "0"
    run_emb_perf "table3_l2"     "flowtt"          788 "${bs}" "infer" "${log_file}" "${L2_FRAC}"
    echo "Saved Table 3 log to ${log_file}"
}

exp_fig9() {
    require_dataset
    local log_file="${OUT_DIR}/fig9_prefix_ablation.txt"
    echo "=== [fig9] Ablation: No Dedup vs Unique Only vs Prefix-Based Reuse (Meta-788) ===" | tee "${log_file}"

    local batches=(8192 16384 32768)
    if [[ "${QUICK_MODE}" -eq 1 ]]; then
        batches=(8192)
    fi

    for bs in "${batches[@]}"; do
        echo "--- Meta-788, Batch=${bs} ---" | tee -a "${log_file}"
        for method in flowtt_no_dedup flowtt_unique_only flowtt; do
            run_emb_perf "fig9" "${method}" 788 "${bs}" "infer" "${log_file}" "${L2_FRAC}"
        done
    done
    echo "Saved Fig. 9 log to ${log_file}"
}

exp_e2e() {
    require_dataset
    echo "=== [e2e] Full Multi-GPU DLRM Training (Meta-788: FlowTT vs EcoRec) ==="
    local profile_flag=""
    if [[ "${ENABLE_PROFILE}" -eq 1 ]]; then
        profile_flag="--profile"
    fi
    local iters_val=10
    if [[ "${QUICK_MODE}" -eq 1 ]]; then
        iters_val=2
    fi
    run_cmd "bash ${ROOT_DIR}/test.sh --dataset meta --models flowtt,ecorec --gpus \"${GPU_MULTI}\" \
--features 788 --batch-sizes 8192 --dims ${DIM} --tt-ranks \"${TT_RANK}\" \
--data-path \"${DATA_PATH}\" --iters ${iters_val} --results-prefix \"${OUT_DIR}/e2e\" ${profile_flag}"
}

case "${EXP}" in
    check)           exp_check ;;
    fig7|table2)     exp_fig7_table2 ;;
    fig8)            exp_fig8 ;;
    table3)          exp_table3 ;;
    fig9)            exp_fig9 ;;
    e2e)             exp_e2e ;;
    all)
        exp_check
        exp_fig7_table2
        exp_fig8
        exp_table3
        exp_fig9
        exp_e2e
        ;;
    *)
        echo "[ERROR] Unknown --exp '${EXP}'. Valid: check, fig7, table2, fig8, table3, fig9, e2e, all" >&2
        exit 1
        ;;
esac
