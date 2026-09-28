# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import os
from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
import torch
major, minor = torch.cuda.get_device_capability()
parent_dir = os.path.dirname(os.path.abspath(__file__))

tnn_utils = CUDAExtension(
    name="tt_embeddings",
    sources=[
        parent_dir + "/tt_embeddings.cpp",
        parent_dir + "/tt_embeddings_cuda.cu",
    ],
    extra_compile_args={
        "cxx": [
            "-O3",
            "-g",
            #"-DUSE_MKL",
            "-m64",
            "-mfma",
            "-march=znver2",
            #"-masm=intel",
        ],
        "nvcc": [
            "-O3",
            "-g",
            "--expt-relaxed-constexpr",
            "-D__CUDA_NO_HALF_OPERATORS__",
            #"-I/usr/lib/cub-1.8.0",
            f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}",
        ],
    },
)
setup(
    name="tt_embeddings",
    description="tt_embeddings",
    packages=find_packages(),
    ext_modules=[tnn_utils],
    cmdclass={"build_ext": BuildExtension},
)
