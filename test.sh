#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Defaults (override via CLI flags or environment variables)
DATASET="meta"
MODELS="flowtt"
CUDA_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
BATCH_SIZES="8192"
META_FEATURES="788"
DIMS="32"
TT_RANKS="32,32"
NNODES=1
NPROCS=""
NUM_WORKERS=32
EPOCHS=1
ITERS=10
INFERENCE_ONLY=0
ENABLE_PROFILE=0
DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/data}"
DATA_PATH=""
SAVE_PATH="${ROOT_DIR}/model_pt"
RESULTS_PREFIX="${ROOT_DIR}/slogs/results"
RUN_SCRIPT="${ROOT_DIR}/dlrm_pytorch.py"

usage() {
    cat <<EOF
Usage: bash test.sh [OPTIONS]

Run full-DLRM benchmarks via torchrun for FlowTT and TT-embedding baselines.

Options:
  --dataset NAME        Dataset: meta | kaggle | terabyte | avazu | aliccp (default: ${DATASET})
  --models LIST         Comma-separated embedding types (default: ${MODELS})
                        Supported: flowtt, flowtt_no_optim, flowtt_pt_ws, flowtt_no_dedup,
                                   flowtt_unique_only, ecorec, elrec, fbttrec, pytorch
  --gpus LIST           CUDA_VISIBLE_DEVICES list, e.g. "0,1,2,3" (default: ${CUDA_DEVICES})
  --nprocs N            Processes per node (default: auto-detected from --gpus)
  --nnodes N            Number of nodes (default: ${NNODES})
  --batch-sizes LIST    Comma-separated local mini-batch sizes (default: ${BATCH_SIZES})
  --features LIST       Comma-separated Meta sparse feature counts (default: ${META_FEATURES})
  --dims LIST           Comma-separated embedding dims (default: ${DIMS})
  --tt-ranks LIST       Semicolon-separated TT ranks, e.g. "32,32;16,16;8,8" (default: "${TT_RANKS}")
  --data-root DIR       Root directory containing datasets (default: \$DATA_ROOT or ./data)
  --data-path DIR       Explicit dataset path (overrides --data-root auto-path)
  --save-path DIR       Checkpoint directory (default: ${SAVE_PATH})
  --results-prefix PFX  Output prefix for summary logs (default: ${RESULTS_PREFIX})
  --num-workers N       DataLoader worker count (default: ${NUM_WORKERS})
  --epochs N            Number of epochs (default: ${EPOCHS})
  --iters N             Number of Meta batches per run (default: ${ITERS})
  --inference-only      Run inference-only mode instead of training
  --profile             Enable Nsight Systems (nsys) capture into ./nsys_report/
  -h, --help            Show this help message

Examples:
  # Single-GPU quick check on Meta-788 with FlowTT
  bash test.sh --dataset meta --models flowtt --gpus 0 --data-path /path/to/dlrm_pt/2022/splits

  # 4-GPU comparison across FlowTT, EcoRec, EL-Rec, FBTT on Avazu
  bash test.sh --dataset avazu --models flowtt,ecorec,elrec,fbttrec --gpus 0,1,2,3 --data-root /path/to/data

  # Multi-dim / multi-rank sweep with Nsight profiling
  bash test.sh --dataset meta --models flowtt,ecorec --gpus 0,1,2,3 --dims 16,32,64 --tt-ranks "32,32;16,16;8,8" --profile
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dataset)        DATASET="$2"; shift 2 ;;
        --models)         MODELS="$2"; shift 2 ;;
        --gpus)           CUDA_DEVICES="$2"; shift 2 ;;
        --nprocs)         NPROCS="$2"; shift 2 ;;
        --nnodes)         NNODES="$2"; shift 2 ;;
        --batch-sizes)    BATCH_SIZES="$2"; shift 2 ;;
        --features)       META_FEATURES="$2"; shift 2 ;;
        --dims)           DIMS="$2"; shift 2 ;;
        --tt-ranks)       TT_RANKS="$2"; shift 2 ;;
        --data-root)      DATA_ROOT="$2"; shift 2 ;;
        --data-path)      DATA_PATH="$2"; shift 2 ;;
        --save-path)      SAVE_PATH="$2"; shift 2 ;;
        --results-prefix) RESULTS_PREFIX="$2"; shift 2 ;;
        --num-workers)    NUM_WORKERS="$2"; shift 2 ;;
        --epochs)         EPOCHS="$2"; shift 2 ;;
        --iters)          ITERS="$2"; shift 2 ;;
        --inference-only) INFERENCE_ONLY=1; shift ;;
        --profile)        ENABLE_PROFILE=1; shift ;;
        -h|--help)        usage; exit 0 ;;
        *)
            echo "[ERROR] Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

# Auto-detect nprocs from --gpus if not explicitly provided
if [[ -z "${NPROCS}" ]]; then
    IFS=',' read -ra _gpu_arr <<< "${CUDA_DEVICES}"
    NPROCS="${#_gpu_arr[@]}"
fi

# Resolve default dataset path when --data-path is not specified
resolve_data_path() {
    if [[ -n "${DATA_PATH}" ]]; then
        echo "${DATA_PATH}"
        return
    fi
    case "${DATASET}" in
        meta)     echo "${DATA_ROOT}/ecorec/dlrm_pt/2022/splits" ;;
        kaggle)   echo "${DATA_ROOT}/ecorec/datasets/kaggle" ;;
        terabyte) echo "${DATA_ROOT}/criteo_terabyte" ;;
        avazu)    echo "${DATA_ROOT}" ;;
        aliccp)   echo "${DATA_ROOT}" ;;
        *)
            echo "[ERROR] Unsupported dataset: ${DATASET}" >&2
            exit 1
            ;;
    esac
}

RESOLVED_DATA_PATH="$(resolve_data_path)"
if [[ ! -d "${RESOLVED_DATA_PATH}" ]]; then
    echo "[ERROR] Dataset directory not found: ${RESOLVED_DATA_PATH}" >&2
    echo "        Pass --data-path <dir> or set DATA_ROOT=<dir>." >&2
    exit 1
fi

if [[ "${ENABLE_PROFILE}" -eq 1 ]] && ! command -v nsys >/dev/null 2>&1; then
    echo "[ERROR] --profile was requested, but 'nsys' is not installed or not in PATH." >&2
    exit 1
fi

mkdir -p "$(dirname "${RESULTS_PREFIX}")" "${ROOT_DIR}/slogs"
if [[ "${ENABLE_PROFILE}" -eq 1 ]]; then
    mkdir -p "${ROOT_DIR}/nsys_report"
fi

run_case() {
    local emb_type="$1"
    local num_sparse="$2"
    local batch_size="$3"
    local emb_dim="$4"
    local tt_rank="$5"

    local rank_tag="${tt_rank//,/_}"
    local case_base="${emb_type}_${DATASET}${num_sparse}_bs${batch_size}_emb${emb_dim}_tr${rank_tag}"
    local summary_file="${RESULTS_PREFIX}_test_${DATASET}.txt"
    local temp_log="${ROOT_DIR}/slogs/tmp_${case_base}.txt"
    local run_log="${ROOT_DIR}/slogs/${case_base}.log"

    local extra_args=()
    case "${DATASET}" in
        meta)
            extra_args+=(--dataset-type meta --data-path "${RESOLVED_DATA_PATH}" --num-sparse-features "${num_sparse}" --iters "${ITERS}")
            ;;
        kaggle)
            extra_args+=(--dataset-type kaggle --data-path "${RESOLVED_DATA_PATH}" --num-sparse-features 26)
            ;;
        terabyte)
            extra_args+=(--dataset-type terabyte --data-path "${RESOLVED_DATA_PATH}" --fea-count-file "train_fea_count.npz" --num-sparse-features 26)
            ;;
        avazu)
            extra_args+=(--dataset-type avazu --data-path "${RESOLVED_DATA_PATH}" --processed-data-file "avazu_processed.npz" --num-sparse-features 22)
            ;;
        aliccp)
            extra_args+=(--dataset-type aliccp --data-path "${RESOLVED_DATA_PATH}" --processed-data-file "aliccp_processed.npz" --num-sparse-features 20)
            ;;
    esac

    if [[ "${INFERENCE_ONLY}" -eq 1 ]]; then
        extra_args+=(--inference-only)
    fi

    local cmd=()
    if [[ "${ENABLE_PROFILE}" -eq 1 ]]; then
        local nsys_out="${ROOT_DIR}/nsys_report/${case_base}"
        cmd+=(nsys profile --trace=cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite true "--output=${nsys_out}")
        extra_args+=(--nvtx)
    fi

    cmd+=(
        torchrun --nnodes="${NNODES}" --nproc-per-node="${NPROCS}" "${RUN_SCRIPT}"
        --feature-interaction-op=cat
        --epochs="${EPOCHS}"
        --threshold=0.5
        --save-path="${SAVE_PATH}"
        --num-dense-features=13
        --bottom-mlp-sizes="256,512,256"
        --top-mlp-sizes="512,256,128,1"
        --embedding-dim="${emb_dim}"
        --tt-rank="${tt_rank}"
        --local-mini-batch-size="${batch_size}"
        --embedding-type="${emb_type}"
        --pipeline-type=wo
        --num-workers="${NUM_WORKERS}"
        --log-file="${temp_log}"
        "${extra_args[@]}"
    )

    echo "=======================================================" | tee -a "${summary_file}"
    echo "Case: ${case_base} | GPUs=${CUDA_DEVICES} (nprocs=${NPROCS})" | tee -a "${summary_file}"
    rm -f "${temp_log}" "${run_log}"

    set +e
    CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" "${cmd[@]}" 2>&1 | tee "${run_log}"
    local status=${PIPESTATUS[0]}
    set -e

    if [[ -f "${temp_log}" ]]; then
        cat "${temp_log}" >> "${summary_file}"
        rm -f "${temp_log}"
    else
        echo "log missing because run failed (exit_code=${status}); see ${run_log}" >> "${summary_file}"
    fi

    if [[ ${status} -ne 0 ]]; then
        echo "[WARN] Case '${case_base}' failed with exit code ${status}. See ${run_log}" >&2
        echo "exit code: ${status}" >> "${summary_file}"
        tail -n 40 "${run_log}" >> "${summary_file}"
    fi
}

IFS=',' read -ra MODEL_ARR <<< "${MODELS}"
IFS=',' read -ra BS_ARR <<< "${BATCH_SIZES}"
IFS=',' read -ra DIM_ARR <<< "${DIMS}"
IFS=';' read -ra RANK_ARR <<< "${TT_RANKS}"

if [[ "${DATASET}" == "meta" ]]; then
    IFS=',' read -ra FEAT_ARR <<< "${META_FEATURES}"
else
    FEAT_ARR=("")
fi

for feat in "${FEAT_ARR[@]}"; do
    for bs in "${BS_ARR[@]}"; do
        for model in "${MODEL_ARR[@]}"; do
            for dim in "${DIM_ARR[@]}"; do
                for rank in "${RANK_ARR[@]}"; do
                    run_case "${model}" "${feat}" "${bs}" "${dim}" "${rank}"
                done
            done
        done
    done
done

echo "Done. Summary written to ${RESULTS_PREFIX}_test_${DATASET}.txt"
