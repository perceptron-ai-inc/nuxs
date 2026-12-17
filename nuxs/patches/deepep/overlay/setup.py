# Derived from the pinned DeepSeek source where applicable; see LICENSE.
# Downstream regions are marked below.

# =====================================================================
# BEGIN PERCEPTRON CHANGE
# Replace the upstream builder with standalone SM90 packaging and the
# versioned host library from the profile's locked NVSHMEM distribution.
import importlib.util
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT = Path(__file__).resolve().parent
nvshmem_dir = Path(importlib.util.find_spec("nvidia.nvshmem").submodule_search_locations[0])
host_libs = sorted((nvshmem_dir / "lib").glob("libnvshmem_host.so.*"))
if len(host_libs) != 1:
    raise RuntimeError(f"expected one versioned NVSHMEM host library, found {host_libs}")
host_lib = host_libs[0]
cxx_flags = ["-O3", "-Wno-deprecated-declarations", "-Wno-unused-variable", "-Wno-sign-compare", "-Wno-reorder", "-Wno-attributes"]
nvcc_flags = ["-O3", "-Xcompiler", "-O3", "-rdc=true", "--ptxas-options=--register-usage-level=10"]
# DeepEP dispatch receives int64 indices; the overlay uses the safe PTX path.
for flag in ("-DDISABLE_AGGRESSIVE_PTX_INSTRS", "-DTOPK_IDX_BITS=64"):
    cxx_flags.append(flag)
    nvcc_flags.append(flag)


setup(
    ext_modules=[CUDAExtension(
        name="deep_ep_cpp",
        include_dirs=[str(ROOT / "csrc"), str(nvshmem_dir / "include")],
        library_dirs=[str(nvshmem_dir / "lib")],
        sources=["csrc/deep_ep.cpp", "csrc/kernels/runtime.cu", "csrc/kernels/layout.cu", "csrc/kernels/intranode.cu",
                 "csrc/kernels/internode.cu", "csrc/kernels/internode_ll.cu"],
        extra_compile_args={"cxx": cxx_flags, "nvcc": nvcc_flags,
                            "nvcc_dlink": ["-dlink", f"-L{nvshmem_dir / 'lib'}", "-lnvshmem_device"]},
        # Keep embedded device code private to DeepEP. Only the Python module
        # initializer is public; the host library comes from NVIDIA's own wheel.
        extra_link_args=[
            "-lcuda", f"-l:{host_lib.name}", "-l:libnvshmem_device.a",
            "-Wl,-rpath,$ORIGIN/../nvidia/nvshmem/lib",
            f"-Wl,--version-script={ROOT / 'deep_ep_cpp.map'}",
        ],
    )],
    cmdclass={"build_ext": BuildExtension},
)
# END PERCEPTRON CHANGE
# =====================================================================
