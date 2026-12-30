#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Configurable via environment variables
LOCAL_BATCH_SIZE="${LOCAL_BATCH_SIZE:-8192}"
NNODES="${NNODES:-1}"
CUDA_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
IFS=',' read -ra _GPU_ARR <<< "${CUDA_DEVICES}"
NPROCS="${NPROCS:-${#_GPU_ARR[@]}}"

DATA_PATH="${DATA_PATH:-${DATA_ROOT:-${REPO_ROOT}/data}}"
PROCESSED_FILE="${PROCESSED_FILE:-avazu_processed.npz}"
SAVE_PATH="${SAVE_PATH:-${REPO_ROOT}/model_pt}"
EMBEDDING_TYPE="${EMBEDDING_TYPE:-flowtt}"
EMBEDDING_DIM="${EMBEDDING_DIM:-32}"
TT_RANK="${TT_RANK:-8,8}"
EPOCHS="${EPOCHS:-1}"
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/slogs}"
LOG_FILE="${LOG_DIR}/train_avazu_${EMBEDDING_TYPE}.log"

if [[ ! -f "${DATA_PATH}/${PROCESSED_FILE}" ]]; then
    echo "[ERROR] Processed dataset file not found: ${DATA_PATH}/${PROCESSED_FILE}" >&2
    echo "        Set DATA_PATH=<dir> (or DATA_ROOT=<dir>) and PROCESSED_FILE=<name.npz>." >&2
    exit 1
fi

mkdir -p "${LOG_DIR}" "${SAVE_PATH}"

echo "Running Avazu Training End-to-End with ${EMBEDDING_TYPE} (GPUs=${CUDA_DEVICES}, nprocs=${NPROCS})"

CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" torchrun --nnodes="${NNODES}" --nproc-per-node="${NPROCS}" \
    "${REPO_ROOT}/dlrm_pytorch.py" --feature-interaction-op=cat \
    --epochs="${EPOCHS}" --threshold=0.5 \
    --dataset-type avazu --data-path="${DATA_PATH}" --processed-data-file="${PROCESSED_FILE}" --num-sparse-features=22 \
    --save-path="${SAVE_PATH}" \
    --num-dense-features=13 --bottom-mlp-sizes="256,512,256" --embedding-dim="${EMBEDDING_DIM}" --top-mlp-sizes="512,256,128,1" \
    --local-mini-batch-size="${LOCAL_BATCH_SIZE}" \
    --embedding-type="${EMBEDDING_TYPE}" --pipeline-type=wo --tt-rank="${TT_RANK}" \
    2>&1 | tee "${LOG_FILE}"

echo "Done. Log saved to ${LOG_FILE}"
