"""
Build the PyTorch extension in place:

    python kernels/cuda/build.py

With a GPU and nvcc it holds the CUDA kernel and the CPU reference. Without them
it holds only the reference.
"""

import os
from pathlib import Path

from setuptools import setup
import torch
from torch.utils.cpp_extension import (
    CUDA_HOME, BuildExtension, CppExtension, CUDAExtension,
)

os.chdir(Path(__file__).resolve().parents[2])

HERE = "kernels/cuda/"
NAME = "kernels.cuda._C"

if torch.cuda.is_available() and CUDA_HOME:
    extension = CUDAExtension(
        NAME,
        [HERE + "torch_binding.cpp", HERE + "block_sparse_attention.cu"],
        define_macros=[("XSAKE_WITH_CUDA", None)],
        extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3"]},
    )
else:
    extension = CppExtension(NAME, [HERE + "torch_binding.cpp"], extra_compile_args=["-O3"])

setup(
    name="xsake-cuda",
    packages=[],
    ext_modules=[extension],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=False)},
    script_args=["build_ext", "--inplace"],
)
