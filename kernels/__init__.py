"""Assemble the private implementations for the nuxs-kernels wheel at build time."""

import hashlib
import json
import re
import shutil
import subprocess
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATCHES = ROOT / "nuxs/patches"
# Provided by the selected Torch/CUDA wheels or the host driver, not by this wheel.
_EXTERNAL_LIBS = (
    "libtorch*.so",
    "libc10*.so",
    "libcuda.so.1",
    "libcudart.so.13",
    "libnvrtc.so.13",
    "libnvshmem_host.so.3",
)


def _relocate(path: Path) -> None:
    # The pinned Python sources use absolute imports, including names in strings
    # for forkserver preload. CuTe also registers operators in a process-wide registry.
    original = path.read_text()
    text = original.replace("import deep_ep_cpp\n", "from nuxs_kernels import deep_ep_cpp\n")
    text = re.sub(
        r"(?m)^([ \t]*(?:from|import) )(quack|moonep|deep_gemm|deep_ep|deep_ep_cpp)\b",
        r"\1nuxs_kernels.\2",
        text,
    )
    text = text.replace('"quack.cache._pool_preload"', '"nuxs_kernels.quack.cache._pool_preload"')
    text = text.replace("quack::", "nuxs_quack::").replace("torch.ops.quack.", "torch.ops.nuxs_quack.")
    text = text.replace('PACKAGE_NAME = "quack"', 'PACKAGE_NAME = "nuxs_quack"')
    if text != original:
        path.write_text("# Modified by Perceptron: isolate kernel imports and registrations.\n" + text)


def _record_deepgemm(package: Path, commit: str, abi: tuple[str, str]) -> None:
    (extension,) = package.glob("_C.*.so")
    header = package / "include/deep_gemm/impls/sm90_fp8_mega_moe.cuh"
    with extension.open("rb") as binary:
        digest = hashlib.file_digest(binary, "sha256").hexdigest()
    receipt = {
        "commit": commit,
        "torch": abi[0],
        "cuda": abi[1],
        "extension_sha256": digest,
        "sm90_header_sha256": hashlib.sha256(header.read_bytes()).hexdigest(),
    }
    (package / "_null_expert_build.json").write_text(json.dumps(receipt, indent=2) + "\n")


def stage(work: Path, *, deepgemm: Path | None, commit: str, abi: tuple[str, str]) -> Path:
    """Stage only the runtime files and notices; intermediate wheels never reach pip."""
    project = work / "kernels"
    package = project / "nuxs_kernels"
    licenses = project / "licenses"
    licenses.mkdir(parents=True)
    for name in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
        shutil.copyfile(ROOT / name, project / name)
    shutil.copyfile(ROOT / "kernels/hatch_build.py", project / "hatch_build.py")
    metadata = (ROOT / "kernels/pyproject.toml").read_text()
    shutil.copytree(PATCHES / "quack/source/quack", package / "quack", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(PATCHES / "quack/LICENSE", licenses / "quack-LICENSE")
    if deepgemm is None:
        # The source-only training shortcut is never the public, complete binary release.
        version = tomllib.loads(metadata)["project"]["version"]
        metadata = metadata.replace(f'version = "{version}"', f'version = "{version}+training"')
        metadata = metadata.replace(" AND MIT AND LicenseRef-NVIDIA-NVSHMEM", "")
    else:
        for module in ("moonep", "deep_ep", "deep_gemm"):
            (wheel,) = (work / "intermediate").glob(f"{module}-*.whl")
            with zipfile.ZipFile(wheel) as archive:
                for name in archive.namelist():
                    if name.startswith(f"{module}/") or (name.startswith("deep_ep_cpp.") and name.endswith(".so")):
                        archive.extract(name, package)
            source = deepgemm if module == "deep_gemm" else PATCHES / module.replace("_", "") / "source"
            shutil.copyfile(source / "LICENSE", licenses / f"{module}-LICENSE")
        for name in ("NVSHMEM-LICENSE.txt", "NVSHMEM-NOTICE"):
            shutil.copyfile(ROOT / "licenses" / name, licenses / name)
        for project_name, name in (("cutlass", "LICENSE.txt"), ("fmt", "LICENSE")):
            shutil.copyfile(deepgemm / "third-party" / project_name / name, licenses / f"{project_name}-LICENSE")
        _record_deepgemm(package / "deep_gemm", commit, abi)
    (project / "pyproject.toml").write_text(metadata)
    for path in package.rglob("*.py"):
        _relocate(path)
    return project


def repair(python: Path, wheel: Path, destination: Path, env: dict[str, str]) -> None:
    """Enforce the Linux ABI floor without copying Torch or NVIDIA libraries into the wheel."""
    exclude = [arg for lib in _EXTERNAL_LIBS for arg in ("--exclude", lib)]
    command = [python, "-m", "auditwheel", "repair", "--plat", "manylinux_2_34_x86_64", "--only-plat"]
    subprocess.run(
        [*command, *exclude, "-w", destination, wheel],
        env=env | {"PATH": f"{python.parent}:{env['PATH']}"},
        check=True,
    )
