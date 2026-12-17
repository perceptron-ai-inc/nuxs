"""Build only from a staged kernel tree, never from a bare checkout."""

from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class KernelWheel(BuildHookInterface):
    """Hatch cannot infer the ABI of precompiled Torch extensions from Python sources."""

    def initialize(self, _version: str, build_data: dict) -> None:
        """Tag the full bundle for its build interpreter before auditwheel checks the ELF files."""
        package = Path(self.root) / "nuxs_kernels"
        if not (package / "quack/gemm_interface.py").is_file():
            raise ValueError("Build the staged kernels with setup_native.py install")
        if self.metadata.version.endswith("+training"):
            return
        for pattern in ("deep_ep_cpp.*.so", "deep_gemm/_C.*.so", "moonep/_C.*.so"):
            if not any(package.glob(pattern)):
                raise ValueError(f"Missing native extension: {pattern}")
        build_data["pure_python"] = False
        build_data["infer_tag"] = True
