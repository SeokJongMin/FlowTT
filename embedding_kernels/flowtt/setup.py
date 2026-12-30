import os
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.utils.cpp_extension as cpp_ext
from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME

# Allow newer g++ versions with CUDA 12.8
if hasattr(cpp_ext, "MIN_MAX_GPLUSPLUS_VERSION"):
    cpp_ext.MIN_MAX_GPLUSPLUS_VERSION[(12, 8)] = (5, 0, 13, 0)


def suggested_tt_shapes(  # noqa C901
    n: int, d: int = 3, allow_round_up: bool = True
) -> List[int]:
    from itertools import cycle, islice
    from scipy.stats import entropy
    from sympy.ntheory import factorint
    from sympy.utilities.iterables import multiset_partitions

    def _auto_shape(n: int, d: int = 3) -> List[int]:
        def _to_list(x: Dict[int, int]) -> List[int]:
            res = []
            for k, v in x.items():
                res += [k] * v
            return res

        p = _to_list(factorint(n))
        if len(p) < d:
            p = p + [1] * (d - len(p))

        def _roundrobin(*iterables):
            pending = len(iterables)
            nexts = cycle(iter(it).__next__ for it in iterables)
            while pending:
                try:
                    for nxt in nexts:
                        yield nxt()
                except StopIteration:
                    pending -= 1
                    nexts = cycle(islice(nexts, pending))

        def prepr(x: List[int]) -> Tuple:
            x = sorted(np.prod(_) for _ in x)  # type: ignore
            length = len(x)
            xf, xl = x[: length // 2], x[length // 2 :]
            return tuple(_roundrobin(xf, xl))

        raw_factors = multiset_partitions(p, d)
        clean_factors = [prepr(f) for f in raw_factors]  # type: ignore
        factors = list(set(clean_factors))
        weights = [entropy(f) for f in factors]
        i = int(np.argmax(weights))
        return list(factors[i])

    def _roundup(n: int, k: int) -> int:
        return int(np.ceil(n / 10**k)) * 10**k

    if allow_round_up:
        weights = []
        for i in range(len(str(n))):
            n_i = _roundup(n, i)
            weights.append(entropy(_auto_shape(n_i, d=d)))
        i = int(np.argmax(weights))
        factors = _auto_shape(_roundup(n, i), d=d)
    else:
        factors = _auto_shape(n, d=d)
    return factors


def cuda_extension():
    if not torch.cuda.is_available() or CUDA_HOME is None:
        raise RuntimeError(
            "CUDA is not available or CUDA_HOME is unset. "
            "Please check your CUDA Toolkit and PyTorch CUDA installation."
        )

    build_version = os.environ.get("BUILD_VERSION", "32_32_32")
    try:
        vector_dim, *ranks = map(int, build_version.split("_"))
    except ValueError as exc:
        raise ValueError(
            f"Invalid BUILD_VERSION='{build_version}'. Expected '<dim>_<r1>_<r2>', e.g. '32_32_32'."
        ) from exc

    if len(ranks) != 2:
        raise ValueError(
            f"FlowTT currently supports 3 TT cores (2 TT ranks), got ranks={ranks} from BUILD_VERSION='{build_version}'."
        )

    q_list = suggested_tt_shapes(vector_dim, d=len(ranks) + 1, allow_round_up=True)

    major, minor = torch.cuda.get_device_capability()
    if major < 8:
        raise RuntimeError(
            f"FlowTT requires an NVIDIA GPU with Compute Capability >= 8.0, detected sm_{major}{minor}."
        )
    arch_code = major * 100 + minor * 10

    mathdx_root = os.getenv("MATHDX_ROOT", "/opt/nvidia/mathdx/25.06")
    mathdx_include = os.path.join(mathdx_root, "include")
    cutlass_include = os.path.join(mathdx_root, "external", "cutlass", "include")
    if not os.path.isdir(mathdx_include):
        raise RuntimeError(
            f"NVIDIA MathDx headers not found under '{mathdx_include}'. "
            "Download NVIDIA MathDx (cuBLASDx) and set MATHDX_ROOT, e.g.: "
            "export MATHDX_ROOT=/opt/nvidia/mathdx/25.06"
        )

    # Auto-select PIPE_STAGES=8 for dim=32, rank>=64 to avoid SM shared-memory overflow
    pipe_stages = os.environ.get("PIPE_STAGES")
    if not pipe_stages and vector_dim == 32 and max(ranks) >= 64:
        pipe_stages = "8"
        print(
            f"[FlowTT setup] Auto-setting PIPE_STAGES=8 for BUILD_VERSION={build_version} "
            "to stay within SM shared memory limits."
        )

    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.join(pkg_dir, "cuda_kernels")
    kernel_name = os.path.basename(pkg_dir)

    undef_macros = [
        "__CUDA_NO_HALF_OPERATORS__",
        "__CUDA_NO_HALF_CONVERSIONS__",
        "__CUDA_NO_HALF2_OPERATORS__",
        "__CUDA_NO_BFLOAT16_CONVERSIONS__",
    ]

    nvcc_flags = [
        "-O3",
        "-std=c++17",
        f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}",
        "--expt-relaxed-constexpr",
        f"-DARCH_CODE={arch_code}",
        *[f"-DQ_{j + 1}={q}" for j, q in enumerate(q_list)],
        *[f"-DTT_RANK_{i + 1}={rank}" for i, rank in enumerate(ranks)],
        *[f"-U{macro}" for macro in undef_macros],
    ]
    if pipe_stages:
        nvcc_flags.append(f"-DPIPE_STAGES={pipe_stages}")

    return CUDAExtension(
        name=f"{kernel_name}_{build_version}",
        sources=[
            os.path.join(root_dir, f"{kernel_name}_wrapper.cpp"),
            os.path.join(root_dir, f"{kernel_name}.cu"),
        ],
        include_dirs=[mathdx_include, cutlass_include],
        libraries=["cublas", "cublasLt"],
        extra_compile_args={
            "cxx": ["-O3", "-std=c++17"],
            "nvcc": nvcc_flags,
        },
    )


setup(
    name=os.path.basename(os.path.dirname(os.path.abspath(__file__))),
    packages=find_packages(),
    ext_modules=[cuda_extension()],
    cmdclass={"build_ext": BuildExtension},
    zip_safe=False,
)
