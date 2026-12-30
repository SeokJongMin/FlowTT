#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_FLOWTT=0
FLOWTT_CONFIG="${BUILD_VERSION:-32_32_32}"

usage() {
    cat <<EOF
Usage: bash setup.sh [OPTIONS]

Install Python dependencies and build baseline TT-embedding CUDA extensions.

Options:
  --build-flowtt           Also pre-build the FlowTT CUDA kernel (requires MATHDX_ROOT)
  --flowtt-config CONFIG   FlowTT BUILD_VERSION to pre-build (default: ${FLOWTT_CONFIG})
  -h, --help               Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --build-flowtt)
            BUILD_FLOWTT=1
            shift
            ;;
        --flowtt-config)
            FLOWTT_CONFIG="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

echo "[1/3] Installing PyTorch (cu128), TorchRec, and Python dependencies..."
pip install --no-cache-dir torch==2.10.0 numpy fbgemm-gpu==1.5.0 torchmetrics \
    --index-url https://download.pytorch.org/whl/cu128
pip install --no-cache-dir torchrec==1.5.0 \
    --extra-index-url https://download.pytorch.org/whl/cu128
pip install scipy sympy click matplotlib pyre-extensions ninja iopath scikit-learn

echo "[2/3] Building baseline TT-embedding kernels (ecorec, fbttrec, elrec)..."
for kernel in ecorec fbttrec elrec; do
    kernel_dir="${ROOT_DIR}/embedding_kernels/${kernel}"
    if [[ ! -d "${kernel_dir}" ]]; then
        echo "[ERROR] Missing kernel directory: ${kernel_dir}" >&2
        exit 1
    fi
    echo "  -> Installing ${kernel} from ${kernel_dir}"
    pip install --no-build-isolation "${kernel_dir}"
done

MATHDX_DIR="${MATHDX_ROOT:-/opt/nvidia/mathdx/25.06}"
if [[ "${BUILD_FLOWTT}" -eq 1 ]]; then
    echo "[3/3] Pre-building FlowTT kernel (BUILD_VERSION=${FLOWTT_CONFIG})..."
    if [[ ! -d "${MATHDX_DIR}" ]]; then
        echo "[ERROR] MATHDX_ROOT not found at '${MATHDX_DIR}'." >&2
        echo "        Download NVIDIA MathDx (cuBLASDx) and set: export MATHDX_ROOT=/path/to/mathdx" >&2
        exit 1
    fi
    (
        cd "${ROOT_DIR}/embedding_kernels/flowtt"
        MATHDX_ROOT="${MATHDX_DIR}" BUILD_VERSION="${FLOWTT_CONFIG}" MKL_THREADING_LAYER=GNU \
            python setup.py build_ext --build-lib "build_${FLOWTT_CONFIG}"
    )
else
    echo "[3/3] Skipping FlowTT pre-build (will auto-build on first import)."
    if [[ ! -d "${MATHDX_DIR}" ]]; then
        echo "[WARN] MATHDX_ROOT ('${MATHDX_DIR}') does not exist yet."
        echo "       Before running FlowTT, install NVIDIA MathDx and set: export MATHDX_ROOT=/path/to/mathdx"
    else
        echo "       To pre-build manually: bash setup.sh --build-flowtt --flowtt-config 32_32_32"
    fi
fi

echo "Setup complete."
