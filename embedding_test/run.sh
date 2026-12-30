#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Defaults
DATASET="meta"
DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data}"
DATA_PATH=""
PROCESSED_FILE=""
MODELS="flowtt,flowtt_unique_only,flowtt_no_dedup"
FEATURES="788,480,240"
BATCH_SIZES="32768,16384,8192"
DIM=32
TT_RANK="32,32"
CUDA_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
NNODES=1
NPROCS=1
TRAIN_MODE=0
ENABLE_PROFILE=0
RESULTS_FILE="${SCRIPT_DIR}/slogs/results.txt"
RUN_SCRIPT="${SCRIPT_DIR}/tt_emb_perf.py"

usage() {
    cat <<EOF
Usage: bash embedding_test/run.sh [OPTIONS]

Run single-GPU embedding-only latency micro-benchmarks (tt_emb_perf.py).

Options:
  --dataset NAME       Dataset: meta | kaggle | terabyte | avazu | aliccp | zipf (default: ${DATASET})
  --data-root DIR      Root directory containing datasets (default: \$DATA_ROOT or ./data)
  --data-path DIR      Explicit dataset directory (overrides --data-root)
  --processed-file F   NPZ filename for avazu/aliccp/zipf
  --models LIST        Comma-separated embedding types (default: ${MODELS})
  --features LIST      Comma-separated Meta sparse feature counts (default: ${FEATURES})
  --batch-sizes LIST   Comma-separated local batch sizes (default: ${BATCH_SIZES})
  --dim N              Embedding dimension (default: ${DIM})
  --tt-rank R1,R2      TT rank pair (default: ${TT_RANK})
  --gpus LIST          CUDA_VISIBLE_DEVICES (default: ${CUDA_DEVICES})
  --train              Measure training step instead of inference-only
  --profile            Enable Nsight Systems (nsys) profiling into embedding_test/nsys_report/
  --results-file FILE  Output results file (default: ${RESULTS_FILE})
  -h, --help           Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dataset)        DATASET="$2"; shift 2 ;;
        --data-root)      DATA_ROOT="$2"; shift 2 ;;
        --data-path)      DATA_PATH="$2"; shift 2 ;;
        --processed-file) PROCESSED_FILE="$2"; shift 2 ;;
        --models)         MODELS="$2"; shift 2 ;;
        --features)       FEATURES="$2"; shift 2 ;;
        --batch-sizes)    BATCH_SIZES="$2"; shift 2 ;;
        --dim)            DIM="$2"; shift 2 ;;
        --tt-rank)        TT_RANK="$2"; shift 2 ;;
        --gpus)           CUDA_DEVICES="$2"; shift 2 ;;
        --train)          TRAIN_MODE=1; shift ;;
        --profile)        ENABLE_PROFILE=1; shift ;;
        --results-file)   RESULTS_FILE="$2"; shift 2 ;;
        -h|--help)        usage; exit 0 ;;
        *)
            echo "[ERROR] Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [[ -z "${DATA_PATH}" ]]; then
    case "${DATASET}" in
        meta)     DATA_PATH="${DATA_ROOT}/ecorec/dlrm_pt/2022/splits" ;;
        kaggle)   DATA_PATH="${DATA_ROOT}/ecorec/datasets/kaggle" ;;
        terabyte) DATA_PATH="${DATA_ROOT}/criteo_terabyte" ;;
        *)        DATA_PATH="${DATA_ROOT}" ;;
    esac
fi

if [[ ! -d "${DATA_PATH}" ]]; then
    echo "[ERROR] Dataset directory not found: ${DATA_PATH}" >&2
    echo "        Pass --data-path <dir> or set DATA_ROOT=<dir>." >&2
    exit 1
fi

if [[ "${ENABLE_PROFILE}" -eq 1 ]] && ! command -v nsys >/dev/null 2>&1; then
    echo "[ERROR] --profile was requested, but 'nsys' is not installed or not in PATH." >&2
    exit 1
fi

mkdir -p "$(dirname "${RESULTS_FILE}")"
if [[ "${ENABLE_PROFILE}" -eq 1 ]]; then
    mkdir -p "${SCRIPT_DIR}/nsys_report"
fi

# Include repository root so tt_emb_perf.py can import dlrm_* modules from any cwd
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

echo "============ Starting Embedding Benchmark ($(date '+%Y-%m-%d %H:%M:%S')) ============" > "${RESULTS_FILE}"

IFS=',' read -ra MODEL_ARR <<< "${MODELS}"
IFS=',' read -ra BS_ARR <<< "${BATCH_SIZES}"
if [[ "${DATASET}" == "meta" ]]; then
    IFS=',' read -ra FEAT_ARR <<< "${FEATURES}"
else
    FEAT_ARR=("")
fi

for num_keys in "${FEAT_ARR[@]}"; do
    for bs in "${BS_ARR[@]}"; do
        echo "============ Dataset: ${DATASET}, Features: ${num_keys:-auto}, Batch size: ${bs} ============" | tee -a "${RESULTS_FILE}"
        for emb_type in "${MODEL_ARR[@]}"; do
            extra_args=(
                --dataset-type "${DATASET}"
                --data-path "${DATA_PATH}"
                --local-mini-batch-size "${bs}"
                --embedding-dim "${DIM}"
                --tt-rank "${TT_RANK}"
                --embedding-type "${emb_type}"
                --log-file "${RESULTS_FILE}"
            )
            if [[ -n "${num_keys}" ]]; then
                extra_args+=(--num-sparse-features "${num_keys}")
            fi
            if [[ -n "${PROCESSED_FILE}" ]]; then
                extra_args+=(--processed-data-file "${PROCESSED_FILE}")
            fi
            if [[ "${TRAIN_MODE}" -eq 0 ]]; then
                extra_args+=(--inference-only)
            fi

            cmd=()
            if [[ "${ENABLE_PROFILE}" -eq 1 ]]; then
                nsys_out="${SCRIPT_DIR}/nsys_report/${emb_type}_${DATASET}${num_keys}_bs${bs}"
                cmd+=(nsys profile --trace=cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite true "--output=${nsys_out}")
                extra_args+=(--nvtx)
            fi
            cmd+=(torchrun --nnodes="${NNODES}" --nproc-per-node="${NPROCS}" "${RUN_SCRIPT}" "${extra_args[@]}")

            CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" "${cmd[@]}"
        done
    done
done

echo "Done. Results saved to ${RESULTS_FILE}"
