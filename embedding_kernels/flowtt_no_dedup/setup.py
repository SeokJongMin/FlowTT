import os
from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME
import torch
import torch.utils.cpp_extension as cpp_ext # 이 모듈을 추가로 가져옵니다.
import numpy as np
from typing import Dict, List, Tuple

# === 여기에 아래 코드를 추가하세요! ===
# CUDA 12.8에 대한 g++ 버전 제한 정보를 메모리 상에 강제로 주입합니다.
if hasattr(cpp_ext, 'MIN_MAX_GPLUSPLUS_VERSION'):
    cpp_ext.MIN_MAX_GPLUSPLUS_VERSION[(12, 8)] = (5, 0, 13, 0)

def suggested_tt_shapes(  # noqa C901
    n: int, d: int = 3, allow_round_up: bool = True
) -> List[int]:
    from itertools import cycle, islice
    # pyre-fixme[21]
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
                    for next in nexts:
                        yield next()
                except StopIteration:
                    pending -= 1
                    nexts = cycle(islice(nexts, pending))
        def prepr(x: List[int]) -> Tuple:
            x = sorted(np.prod(_) for _ in x)  # type: ignore
            N = len(x)
            xf, xl = x[: N // 2], x[N // 2 :]
            return tuple(_roundrobin(xf, xl))
        raw_factors = multiset_partitions(p, d)
        clean_factors = [prepr(f) for f in raw_factors]  # type: ignore
        factors = list(set(clean_factors))
        # pyre-fixme[16]
        weights = [entropy(f) for f in factors]
        i = np.argmax(weights)
        return list(factors[i])
    
    def _roundup(n: int, k: int) -> int:
        return int(np.ceil(n / 10**k)) * 10**k
    if allow_round_up:
        weights = []
        for i in range(len(str(n))):
            n_i = _roundup(n, i)
            # pyre-fixme[16]
            weights.append(entropy(_auto_shape(n_i, d=d)))
        i = np.argmax(weights)
        factors = _auto_shape(_roundup(n, i), d=d)  # type: ignore
    else:
        factors = _auto_shape(n, d=d)
    return factors


def _get_cuda_arch() -> Tuple[int, int]:
    arch_override = os.environ.get("FLOWTT_CUDA_ARCH")
    if arch_override:
        normalized = arch_override.replace("sm_", "").replace("compute_", "")
        if "." in normalized:
            major_str, minor_str = normalized.split(".", 1)
        else:
            major_str, minor_str = normalized[0], normalized[1:]
        return int(major_str), int(minor_str)

    if torch.cuda.is_available():
        return torch.cuda.get_device_capability()

    # Sandbox builds may not expose the NVIDIA driver. Default to RTX A6000 (sm_86),
    # which matches the target machine used by this project.
    return 8, 6


def cuda_extension():
    if CUDA_HOME is None:
        raise RuntimeError("CUDA_HOME is not available. Please check your installation.")
    build_version = os.environ.get('BUILD_VERSION', '32_32_32')
    vector_dim, *ranks = map(int, build_version.split('_'))
    q_list = suggested_tt_shapes(vector_dim, d=len(ranks)+1, allow_round_up=True)
    
    major, minor = _get_cuda_arch()
    arch_code = major*100 + minor*10
    mathdx_root = os.getenv("MATHDX_ROOT", "/opt/nvidia/mathdx/25.06")
    if mathdx_root is None:
        raise RuntimeError("MATHDX_ROOT 환경 변수가 설정되지 않았습니다. 예: /opt/nvidia/mathdx/25.06")
    root_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cuda_kernels")
    kernel_name = os.path.dirname(os.path.abspath(__file__)).split('/')[-1]

    #tt_util.r0_print(f"--- Building version: {build_version} ---")
    # PyTorch가 비활성화하는 half-precision 관련 매크로를 다시 활성화하기 위한 리스트
    undef_macros = [
        '__CUDA_NO_HALF_OPERATORS__',
        '__CUDA_NO_HALF_CONVERSIONS__',
        '__CUDA_NO_HALF2_OPERATORS__',
        '__CUDA_NO_BFLOAT16_CONVERSIONS__',
    ]
    
    extension = CUDAExtension(
        name=kernel_name + "_" + build_version,
        sources=[
            os.path.join(root_dir,kernel_name+'_wrapper.cpp'),
            os.path.join(root_dir,kernel_name+'.cu'),

        ],
        # cuBLASDx 헤더 파일이 있는 경로를 포함시킵니다.
        include_dirs=[
            os.path.join(mathdx_root, 'include'), #/opt/nvidia/mathdx/25.06/include
            os.path.join(mathdx_root, 'external/cutlass/include') #/opt/nvidia/mathdx/25.06/external/cutlass/include
            #,"/opt/libtorch/include"
        ],
        # cuBLASDx가 내부적으로 사용하는 라이브러리들을 링크합니다.
        libraries=['cublas', 'cublasLt'],
        # C++17 표준을 사용하도록 컴파일러 옵션을 설정합니다.
        extra_compile_args={
            'cxx': [ '-O3', '-std=c++17'],
            'nvcc': [
                '-O3',
                '-std=c++17',
                f'-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}',
                '--expt-relaxed-constexpr',
                f'-DARCH_CODE={arch_code}',
                *[f'-DQ_{j+1}={q}' for j, q in enumerate(q_list)],
                *[f'-DTT_RANK_{i+1}={rank}' for i, rank in enumerate(ranks)],
                *[f'-U{macro}' for macro in undef_macros]
            ],
        }
    )
    return extension

build_version = os.environ.get('BUILD_VERSION', '32_32_32')
setup(
    name=os.path.dirname(os.path.abspath(__file__)).split('/')[-1],
    packages=find_packages(),
    ext_modules=[
        cuda_extension()
    ],
    cmdclass={
        'build_ext': BuildExtension
    },
    zip_safe=False
)
    
'''
setup(
    name='fm_fi_cuda_kernel',
    packages=find_packages(),
    ext_modules=[
        CUDAExtension(
            name='fm_fi_cuda_kernel',
            sources=[
                os.path.join(os.path.dirname(os.path.abspath(__file__)),'fm_fi_cuda_warp.cpp'),
                os.path.join(os.path.dirname(os.path.abspath(__file__)),'fm_fi_cuda.cu'),

            ],
            # cuBLASDx 헤더 파일이 있는 경로를 포함시킵니다.
            include_dirs=[
                os.path.join('/opt/nvidia/mathdx/25.06', 'include'),
                os.path.join('/opt/nvidia/mathdx/25.06', 'external/cutlass/include')
                #,"/opt/libtorch/include" #libtorch path
            ],
            # cuBLASDx가 내부적으로 사용하는 라이브러리들을 링크합니다.
            libraries=['cublas', 'cublasLt'],
            # C++17 표준을 사용하도록 컴파일러 옵션을 설정합니다.
            extra_compile_args={
                'cxx': [ '-O3', '-std=c++17'],
                'nvcc': [
                    '-O3',
                    '-std=c++17',
                    '-gencode=arch=compute_89, code=sm_89',
                    '--expt-relaxed-constexpr',
                    '-DARCH_CODE=890',
                    '-U__CUDA_NO_HALF_OPERATORS__', '-U__CUDA_NO_HALF_CONVERSIONS__',
                    '-U__CUDA_NO_HALF2_OPERATORS__', '-U__CUDA_NO_BFLOAT16_CONVERSIONS__',
                    '-DQ_1=2', '-DQ_2=4', '-DQ_3=4',
                    '-DTT_RANK_1=32', '-DTT_RANK_2=32'
                ],
            }
        )
    ],
    cmdclass={
        'build_ext': BuildExtension
    },
    zip_safe=False
)
'''
