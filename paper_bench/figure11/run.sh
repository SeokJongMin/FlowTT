#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PAPER_BENCH_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${PAPER_BENCH_ROOT}/.." && pwd)"

RUN_SCRIPT="${1:-${SCRIPT_DIR}/tt_emb_perf.py}"
RESULTS_FILE="${2:-${SCRIPT_DIR}/slogs/results.txt}"
NNODES="${3:-1}"
NPROCS="${4:-1}"
CUDA_DEVICES="${5:-${CUDA_VISIBLE_DEVICES:-0}}"
MEMORY_SCOPE="${6:-end2end}"
MEMORY_DEBUG="${7:-0}"

DATA_PATH="${META_DATA_PATH:-${DATA_ROOT:-${REPO_ROOT}/data}/ecorec/dlrm_pt/2022/splits}"
ENABLE_PROFILE="${ENABLE_PROFILE:-0}"

if [[ ! -d "${DATA_PATH}" ]]; then
    echo "[ERROR] Meta dataset directory not found: ${DATA_PATH}" >&2
    echo "        Set META_DATA_PATH=/path/to/dlrm_pt/2022/splits or DATA_ROOT=/path/to/data." >&2
    exit 1
fi

if [[ "${ENABLE_PROFILE}" == "1" ]] && ! command -v nsys >/dev/null 2>&1; then
    echo "[ERROR] ENABLE_PROFILE=1 requires 'nsys' in PATH." >&2
    exit 1
fi

mkdir -p "$(dirname "${RESULTS_FILE}")"
if [[ "${ENABLE_PROFILE}" == "1" ]]; then
    mkdir -p "${SCRIPT_DIR}/nsys_report"
fi

memory_args=(--memory-scope="${MEMORY_SCOPE}")
if [[ "${MEMORY_DEBUG}" == "1" ]]; then
    memory_args+=(--memory-debug)
fi

export PYTHONPATH="${PAPER_BENCH_ROOT}:${SCRIPT_DIR}:${PYTHONPATH:-}"

echo "============ Starting Profiling ($(date '+%Y-%m-%d %H:%M:%S')) ============" > "${RESULTS_FILE}"

for num_global_keys in 240 480 788; do
    for batch_size in 32768 16384 8192; do
        echo "============ Feature num: ${num_global_keys}, Batch size: ${batch_size} ================" | tee -a "${RESULTS_FILE}"
        for model in FlashTT EcoRec ELRec FBTT; do
            cmd=()
            if [[ "${ENABLE_PROFILE}" == "1" ]]; then
                nsys_out="${SCRIPT_DIR}/nsys_report/${model}_Kernel_Only_meta${num_global_keys}_local_bs${batch_size}"
                cmd+=(nsys profile --trace=cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite true "--output=${nsys_out}")
            fi
            cmd+=(
                torchrun --nnodes="${NNODES}" --nproc-per-node="${NPROCS}" "${RUN_SCRIPT}"
                --data-path="${DATA_PATH}"
                --feature-num="${num_global_keys}"
                --batch-size="${batch_size}"
                --log-file="${RESULTS_FILE}"
                --model="${model}"
                "${memory_args[@]}"
            )
            CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" "${cmd[@]}"
        done
    done
done

echo "Done. Results saved to ${RESULTS_FILE}"
