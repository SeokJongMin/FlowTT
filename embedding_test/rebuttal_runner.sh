#!/usr/bin/env bash
# Rebuttal experiment orchestrator: embedding-only latency micro-benchmark (tt_emb_perf.py)
# Runs a job matrix across GPUs with a simple slot queue.
# Each job line: method|dataset|datafile|nfeat|dim|rank|mode|tag   (mode = inf|train)
#   meta: datafile ignored. real: datafile = npz name under REAL_DATA_PATH (default: $DATA_ROOT)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${SCRIPT_DIR}"

if [[ $# -lt 1 ]] || [[ "$1" == "-h" ]] || [[ "$1" == "--help" ]]; then
    cat <<EOF
Usage: bash embedding_test/rebuttal_runner.sh <JOBFILE> [WARMUP]

Environment variables (optional):
  DATA_ROOT       Base dataset directory (default: ${REPO_ROOT}/data)
  META_DATA_PATH  Meta 2022 splits dir (default: \$DATA_ROOT/ecorec/dlrm_pt/2022/splits)
  REAL_DATA_PATH  Directory for real-world .npz files (default: \$DATA_ROOT)
  GPUS            Comma-separated GPU IDs for slot queue (default: 0,1,2,3)
  BATCH_SIZE      Local mini-batch size (default: 8192)
  OUTDIR          Output directory (default: ${SCRIPT_DIR}/rebuttal_results)
EOF
    exit 0
fi

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data}"
META="${META_DATA_PATH:-${DATA_ROOT}/ecorec/dlrm_pt/2022/splits}"
REAL="${REAL_DATA_PATH:-${DATA_ROOT}}"
GPUS="${GPUS:-0,1,2,3}"
BATCH_SIZE="${BATCH_SIZE:-8192}"
OUTDIR="${OUTDIR:-${SCRIPT_DIR}/rebuttal_results}"
mkdir -p "${OUTDIR}"

JOBFILE="$1"
WARMUP="${2:-20}"

if [[ ! -f "${JOBFILE}" ]]; then
    echo "[ERROR] Job file not found: ${JOBFILE}" >&2
    exit 1
fi

IFS=',' read -ra GPU_LIST <<< "${GPUS}"

run_one() {
    local gpu="$1"
    local line="$2"
    IFS='|' read -r method dataset datafile nfeat dim rank mode tag <<< "${line}"
    local inf=""
    [[ "${mode}" == "inf" ]] && inf="--inference-only"
    local base="${tag}_${method}_${dataset}${nfeat}_d${dim}_r${rank//,/_}_${mode}"
    local logf="${OUTDIR}/${base}.txt"
    local runlog="${OUTDIR}/${base}.run"
    rm -f "${logf}"

    local ds_args=()
    if [[ "${dataset}" == "meta" ]]; then
        ds_args=(--dataset-type meta --data-path "${META}" --num-sparse-features="${nfeat}")
    else
        ds_args=(--dataset-type "${dataset}" --data-path "${REAL}" --processed-data-file "${datafile}" --num-sparse-features="${nfeat}")
    fi

    set +e
    CUDA_VISIBLE_DEVICES="${gpu}" torchrun --nnodes=1 --nproc-per-node=1 --master-port=$((29510 + gpu)) \
        "${SCRIPT_DIR}/tt_emb_perf.py" "${ds_args[@]}" --local-mini-batch-size="${BATCH_SIZE}" \
        --embedding-dim="${dim}" --tt-rank="${rank}" --embedding-type="${method}" ${inf} \
        --warmup-iter="${WARMUP}" --log-file="${logf}" > "${runlog}" 2>&1
    local st=$?
    set -e
    echo "[gpu${gpu}] ${base} exit=${st} :: $(tr -d '\n' < "${logf}" 2>/dev/null || true)"
}

declare -A SLOT_PID
free_gpu() {
    while true; do
        for g in "${GPU_LIST[@]}"; do
            local p="${SLOT_PID[$g]:-}"
            if [[ -z "${p}" ]] || ! kill -0 "${p}" 2>/dev/null; then
                echo "${g}"
                return
            fi
        done
        sleep 3
    done
}

mapfile -t JOBS < <(grep -vE '^\s*#|^\s*$' "${JOBFILE}")
echo "Total jobs: ${#JOBS[@]} | GPUs=${GPUS} | batch_size=${BATCH_SIZE} | warmup=${WARMUP}"
for line in "${JOBS[@]}"; do
    g="$(free_gpu)"
    run_one "${g}" "${line}" &
    SLOT_PID[${g}]=$!
done
wait
echo "ALL DONE"
