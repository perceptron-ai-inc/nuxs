# /// script
# requires-python = "==3.12.*"
# dependencies = ["uv==0.9.0"]
# ///

"""Build, install, inspect or test the pinned Hopper developer environment."""

import argparse
import hashlib
import io
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tomllib
import zipfile
from email.parser import BytesHeaderParser
from enum import IntEnum, StrEnum
from importlib import import_module, metadata
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
PATCHES = Path("nuxs/patches")
NATIVE_ENV = ROOT / ".venv-native"
_QUACK_REVISION = "02c7f69881737731173a6a009aeb6f032e449b61"
_QUACK_SHA256 = "2db0156fc743e44d8330e9dc451c3c516f692dce11aa85a8005c8393a4465010"
_NVSHMEM_NOTICES = ("NVSHMEM-LICENSE.txt", "NVSHMEM-NOTICE")
_ARCHIVE_PATHS = {
    "quack": ("LICENSE", "quack"),
    "moonep": ("LICENSE", "csrc", "moonep"),
    "deepep": ("LICENSE", "csrc", "deep_ep"),
}


class _Command(StrEnum):
    INSTALL = "install"
    MATERIALIZE = "materialize"
    PREFLIGHT = "preflight"
    TEST = "test"


class _Profile(StrEnum):
    ALL = "all"
    TRAINING = "training"


class _PreflightStatus(StrEnum):
    BLOCKED = "blocked"
    READY = "dependency-ready-not-qualified"


class _Exit(IntEnum):
    SUCCESS = 0
    BLOCKED = 2


def _locked_versions(profile: _Profile) -> dict[str, str]:
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    packages = lock["package"]
    (project,) = (package for package in packages if package["source"] == {"editable": "."})
    extras = project["optional-dependencies"]
    entries = extras[profile]
    if profile == _Profile.ALL:
        # [all] includes [training] through a self-reference in the lock.
        entries = extras[_Profile.TRAINING] + entries
    versions = {}
    for entry in entries:
        name = entry["name"]
        if name == project["name"]:
            continue
        version = entry.get("version")
        if version is None:
            (version,) = {package["version"] for package in packages if package["name"] == name}
        versions[name] = version
    return versions


def _torch_abi(pins: dict[str, str]) -> tuple[str, str]:
    cuda = pins["nvidia-cuda-nvcc"].rsplit(".", 1)[0]
    return f"{pins['torch']}+cu{cuda.replace('.', '')}", cuda


def _source_archive(name: str) -> bytes:
    if name == "quack":
        url = f"https://codeload.github.com/Dao-AILab/quack/tar.gz/{_QUACK_REVISION}"
        with urlopen(url, timeout=30) as response:
            archive = response.read()
        if hashlib.sha256(archive).hexdigest() != _QUACK_SHA256:
            raise ValueError("QuACK source archive does not match the pinned digest")
        return archive
    relative = subprocess.check_output(
        ["git", "config", "--file", ".gitmodules", "--get", f"submodule.{name}.path"], cwd=ROOT, text=True
    ).strip()
    upstream = ROOT / relative
    if not (upstream / ".git").exists():
        subprocess.run(["git", "submodule", "update", "--init", "--", relative], cwd=ROOT, check=True)
    commit = subprocess.check_output(["git", "rev-parse", f":{relative}"], cwd=ROOT, text=True).strip()
    return subprocess.check_output(["git", "archive", commit, "--", *_ARCHIVE_PATHS[name]], cwd=upstream)


def materialize_source(name: str) -> Path:
    """Refresh a build tree from a pinned revision without changing its upstream checkout."""
    dependency = ROOT / PATCHES / name
    destination = dependency / "source"
    with TemporaryDirectory(dir=dependency) as temporary:
        archive = _source_archive(name)
        source = Path(temporary) / "source"
        source.mkdir()
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            if name == "quack":
                prefix = f"quack-{_QUACK_REVISION}"
                members = (
                    entry
                    for entry in tar
                    if (parts := Path(entry.name).parts)[0] == prefix
                    and len(parts) > 1
                    and parts[1] in _ARCHIVE_PATHS[name]
                )
                tar.extractall(source, members=members, filter="data")
                source = source / prefix
            else:
                tar.extractall(source, filter="data")
        shutil.copytree(dependency / "overlay", source, dirs_exist_ok=True)
        if name == "deepep":
            for notice in _NVSHMEM_NOTICES:
                shutil.copyfile(ROOT / "licenses" / notice, source / notice)
        if destination.exists() or destination.is_symlink():
            destination.rename(Path(temporary) / "previous")
        source.rename(destination)
    return destination


def _deepgemm_checkout(pin, work, env):
    source = work / "deep-gemm"
    source.mkdir()
    for args in (
        ["init", "--quiet"],
        ["fetch", "--depth", "1", pin["git"], pin["rev"]],
        ["switch", "--detach", "FETCH_HEAD"],
        ["submodule", "update", "--init", "--recursive", "--depth", "1"],
    ):
        subprocess.run(["git", *args], cwd=source, env=env, check=True)
    patch = ROOT / PATCHES / "deepgemm/sm90-gated.patch"
    subprocess.run(["git", "apply", patch], cwd=source, env=env, check=True)
    return source


def _check_kernel_export(out: Path) -> None:
    """Validate the aggregate after ABI repair, including the embedded NVIDIA portions."""
    (wheel,) = out.glob("nuxs_kernels-*.whl")
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        (metadata_path,) = (name for name in names if name.endswith(".dist-info/METADATA"))
        info = BytesHeaderParser().parsebytes(archive.read(metadata_path))
        if "LicenseRef-NVIDIA-NVSHMEM" not in info["License-Expression"]:
            raise ValueError("The kernel wheel must distinguish the NVIDIA terms from the MIT grant")
        licenses = Path(metadata_path).parent / "licenses"
        for name in _NVSHMEM_NOTICES:
            path = (licenses / "licenses" / name).as_posix()
            if path not in names or archive.read(path) != (ROOT / "licenses" / name).read_bytes():
                raise ValueError(f"Missing or modified NVIDIA license file: {name}")
        for name in ("quack", "deep_ep", "moonep", "deep_gemm", "cutlass", "fmt"):
            if not archive.read(f"{licenses}/licenses/{name}-LICENSE").strip():
                raise ValueError(f"Missing license for {name}")
        (extension,) = (name for name in names if name.startswith("nuxs_kernels/deep_ep_cpp.") and name.endswith(".so"))
        for name in names:
            if name == extension or name.startswith(f"{licenses.parent}/"):
                continue
            if not name.startswith("nuxs_kernels/") or name.endswith(".a") or "libnvshmem" in name:
                raise ValueError(f"Unexpected kernel wheel payload: {name}")
        binary = archive.extract(extension, out.parent)
    exports = subprocess.check_output(["nm", "-D", "--defined-only", "-j", binary], text=True)
    if exports.split() != ["PyInit_deep_ep_cpp"]:
        raise ValueError("DeepEP must export only its Python module initializer")


def _build_wheels(uv, python, env, destination, profile, deepgemm_pin, abi, preflight):
    from kernels import repair, stage

    build = [uv, "--no-config", "build", "--wheel", "--no-sources", "--python", python]
    with TemporaryDirectory(dir=destination.parent if destination is not None else ROOT) as tmp:
        work = Path(tmp)
        out = work / "wheels"
        deepgemm = None
        if profile == _Profile.ALL:
            deepgemm = _deepgemm_checkout(deepgemm_pin, work, env)
            build_env = env | {"TORCH_CUDA_ARCH_LIST": "9.0", "MAX_JOBS": env.get("MAX_JOBS", "4")}
            for source in (ROOT / PATCHES / "moonep/source", ROOT / PATCHES / "deepep/source", deepgemm):
                if source == deepgemm:
                    for key in ("DG_JIT_CACHE_DIR", "DG_JIT_PRINT_COMPILER_COMMAND", "DG_JIT_CPP_STANDARD"):
                        build_env.pop(key, None)
                    build_env.update(
                        DG_FORCE_BUILD="1", DG_USE_LOCAL_VERSION="0", DG_SKIP_CUDA_BUILD="0", DG_JIT_USE_RUNTIME_API="0"
                    )
                subprocess.run(
                    [*build, "--no-build-isolation", "--out-dir", work / "intermediate", source],
                    cwd=work,
                    env=build_env,
                    check=True,
                )
        project = stage(work, deepgemm=deepgemm, commit=deepgemm_pin["rev"], abi=abi)
        raw = work / "raw" if deepgemm else out
        subprocess.run([*build, "--out-dir", raw, project], cwd=work, env=env, check=True)
        if deepgemm:
            (wheel,) = raw.glob("nuxs_kernels-*.whl")
            repair(python, wheel, out, env)
            _check_kernel_export(out)
        (kernel_wheel,) = out.glob("nuxs_kernels-*.whl")
        subprocess.run(
            [uv, "--no-config", "pip", "install", "--python", python, "--no-deps", "--reinstall", kernel_wheel],
            cwd=ROOT,
            env=env,
            check=True,
        )
        subprocess.run(preflight, cwd=ROOT, env=env, check=True)
        if destination is not None:
            subprocess.run([*build, "--out-dir", out, ROOT], cwd=work, env=env, check=True)
            out.rename(destination)
            print(f"Local wheels: {destination}")


# These imports run only inside the synced environment. The uv bootstrap
# interpreter has neither Torch nor the optional training and serving packages.
def _check_training(checks):
    try:
        from nuxs.training.constants import QUACK_GATHER_ABI

        quack = import_module("nuxs_kernels.quack")
        checks[f"QuACK gathered-load ABI {QUACK_GATHER_ABI}"] = (
            getattr(quack, "NULL_EXPERT_GATHER_ABI", None) == QUACK_GATHER_ABI
        )
        import_module("nuxs_kernels.quack.gemm_interface")
        import_module("nuxs.training._topk")
        import_module("nuxs.training._reduce")
    except (ImportError, OSError, RuntimeError) as error:
        checks[f"Native training dependencies load: {error}"] = False
    else:
        checks["Native training dependencies load"] = True


def _check_distributed_backends(checks, result, nvidia):
    try:
        import_module("nuxs_kernels.moonep._C")
    except (ImportError, OSError, RuntimeError) as error:
        checks[f"MoonEP loads: {error}"] = False
    else:
        checks["MoonEP loads"] = True

    try:
        from nuxs.inference.megamoe.runtime import deepgemm_source_identity

        result["deepgemm_source"] = deepgemm_source_identity()
        checks["DeepGEMM wheel receipt"] = True
    except Exception as error:  # noqa: BLE001 - Report invalid provenance as a blocker.
        result["deepgemm_source_error"] = f"{type(error).__name__}: {error}"
        checks["DeepGEMM wheel receipt"] = False
    try:
        from nuxs.inference.deepep import require_native_dependencies

        require_native_dependencies()
        import_module("nuxs_kernels.deep_gemm")
        import_module("quack.gemm_interface")
    except (ImportError, OSError, RuntimeError) as error:
        checks[f"inference native dependencies load: {error}"] = False
    else:
        checks["vLLM, upstream QuACK, DeepGEMM and DeepEP load"] = True
    for relative in (
        "include/nvshmem.h",
        "include/nvshmemx.h",
        "include/non_abi/device/threadgroup/nvshmemi_common_device_defines.cuh",
        "include/device_host_transport/nvshmem_common_ibgda.h",
        "lib/libnvshmem_device.a",
        "lib/libnvshmem_host.so.3",
    ):
        checks[f"locked NVSHMEM {relative}"] = (nvidia / "nvshmem" / relative).is_file()


def _check_native(profile, pins, checks, result):
    try:
        import torch
    except (ImportError, OSError, RuntimeError) as error:
        checks[f"Torch loads: {error}"] = False
        return

    torch_abi, cuda_version = _torch_abi(pins)
    checks[f"Torch {torch_abi} / CUDA {cuda_version}"] = (
        torch.__version__ == torch_abi and torch.version.cuda == cuda_version
    )
    from nuxs._native import require_hopper
    from nuxs.contract import BackendUnavailableError, UnsupportedProfileError

    try:
        device = require_hopper()
    except (BackendUnavailableError, UnsupportedProfileError) as error:
        checks[str(error)] = False
        return
    result["gpu"] = torch.cuda.get_device_name(device)

    nvidia = Path(sysconfig.get_path("purelib")) / "nvidia"
    toolkit = Path(os.environ.get("CUDA_HOME") or nvidia / "cu13")
    nvcc = toolkit / "bin/nvcc"
    nvcc_version = pins["nvidia-cuda-nvcc"]
    checks[f"CUDA_HOME contains nvcc {nvcc_version}"] = False
    if nvcc.is_file():
        probe = subprocess.run([nvcc, "--version"], capture_output=True, text=True, check=False, timeout=15)
        result["nvcc"] = probe.stdout + probe.stderr
        checks[f"CUDA_HOME contains nvcc {nvcc_version}"] = (
            probe.returncode == 0 and f"V{nvcc_version}" in probe.stdout.replace(",", "").split()
        )
    _check_training(checks)
    if profile == _Profile.ALL:
        _check_distributed_backends(checks, result, nvidia)


def _preflight(profile: _Profile) -> dict:
    """Inspect the selected native runtime without running kernel tests."""
    checks = {
        "Linux x86_64 native runtime": platform.system() == "Linux" and platform.machine() == "x86_64",
        "Python 3.12": sys.version_info[:2] == (3, 12),
        "no inherited Python import overlay": not (os.environ.get("PYTHONPATH") or os.environ.get("PYTHONHOME")),
    }
    pins = _locked_versions(profile)
    distributions = {}
    for name, pin in pins.items():
        try:
            version = metadata.version(name)
        except metadata.PackageNotFoundError:
            checks[f"{name}=={pin} installed"] = False
        else:
            distributions[name] = {"version": version}
            checks[f"{name}=={pin}"] = (version if "+" in pin else version.partition("+")[0]) == pin

    directories = [Path(value).resolve() for value in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep) if value]
    checks["CUDA linker stubs excluded from runtime search paths"] = all(
        "stubs" not in directory.parts
        and all("stubs" not in library.resolve().parts for library in directory.glob("libcuda.so*"))
        for directory in directories
    )
    result = {"schema_version": 1, "profile": profile, "qualification": "not-run", "distributions": distributions}
    # Do not import native builders/modules on an ineligible host or bad environment.
    if all(checks.values()):
        _check_native(profile, pins, checks, result)
    blockers = [description for description, ok in checks.items() if not ok]
    return result | {
        "checks": [{"check": description, "ok": ok} for description, ok in checks.items()],
        "blockers": blockers,
        "status": _PreflightStatus.BLOCKED if blockers else _PreflightStatus.READY,
    }


def _cuda_build_env(venv, driver, env, nvcc_version):
    env = env.copy()
    nvidia = venv / "lib/python3.12/site-packages/nvidia"
    cuda = Path(env.get("CUDA_HOME") or nvidia / "cu13").resolve()
    if not (cuda / "bin/nvcc").is_file():
        raise ValueError(f"nvcc not found under {cuda}; CUDA_HOME must point to the CUDA {nvcc_version} toolkit")
    links = venv / "build-links"
    links.mkdir(exist_ok=True)
    for name, target in (
        ("libcuda.so", driver),
        ("libcudart.so", nvidia / "cu13/lib/libcudart.so.13"),
        ("libnvrtc.so", nvidia / "cu13/lib/libnvrtc.so.13"),
    ):
        if not target.is_file():
            raise ValueError(f"Missing locked CUDA library: {target}")
        link = links / name
        if link.is_symlink():
            link.unlink()
        link.symlink_to(target)
    env["CUDA_HOME"] = str(cuda)
    for key, paths in (
        ("CPATH", (cuda / "include", cuda / "include/cccl")),
        ("CPLUS_INCLUDE_PATH", (cuda / "include/cccl",)),
        ("LIBRARY_PATH", (links,)),
    ):
        env[key] = os.pathsep.join(filter(None, (*map(str, paths), env.get(key))))
    # Select the discovered driver ahead of system linker placeholders for DeepEP.
    env["LDFLAGS"] = f"-L{shlex.quote(str(links))} {env.get('LDFLAGS', '')}".rstrip()
    return env


def _driver_for_build(python: Path, env: dict[str, str], abi: tuple[str, str]) -> Path:
    """Check the build interpreter's Torch ABI and locate the driver it actually loads."""
    # cuda.pathfinder comes with the locked CUDA stack, not the bootstrap interpreter.
    probe = subprocess.check_output(
        [
            python,
            "-I",
            "-c",
            (
                "import torch; from cuda.pathfinder import load_nvidia_dynamic_lib; "
                "from nuxs._native import require_hopper; require_hopper(); "
                "print(torch.__version__, torch.version.cuda, load_nvidia_dynamic_lib('cuda').abs_path)"
            ),
        ],
        cwd=ROOT,
        env=env,
        text=True,
    )
    torch_version, cuda_version, library = probe.strip().split(maxsplit=2)
    if (torch_version, cuda_version) != abi:
        raise ValueError(f"Torch/CUDA ABI mismatch: expected {abi}, got {(torch_version, cuda_version)}")
    driver = Path(library).resolve()
    if not driver.is_file() or "stubs" in driver.parts:
        raise ValueError("Expose the real NVIDIA driver libcuda.so.1, not CUDA stubs")
    return driver


def _check_rdma_headers(compiler, env):
    headers = subprocess.run(
        [*compiler, "-E", "-x", "c++", "-"],
        input="#include <infiniband/mlx5dv.h>\n",
        text=True,
        env=env,
        stdout=subprocess.DEVNULL,
        check=False,
    )
    if headers.returncode:
        raise ValueError("install the RDMA headers providing infiniband/mlx5dv.h (libibverbs-dev on Ubuntu)")


def setup(*, profile: _Profile = _Profile.ALL, wheel_dir: Path | None = None) -> None:
    """Install and preflight the selected native profile."""
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        raise ValueError("the native stack requires Linux x86-64 and Hopper (SM90); use the CPU quickstart here")
    if wheel_dir is not None:
        wheel_dir = wheel_dir.resolve()
        if wheel_dir.exists():
            raise ValueError(f"Wheel output directory already exists: {wheel_dir}")
        wheel_dir.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(key, None)
    settings = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]
    uv = shutil.which("uv")
    if uv is None:
        raise ValueError(f"install uv {settings['uv']['required-version']} first")
    env["UV_PROJECT_ENVIRONMENT"] = str(NATIVE_ENV)
    sync = [uv, "sync", "--frozen", "--python", "3.12", "--project", str(ROOT), "--extra", profile]
    sync += ["--group", "native-build", "--no-install-package", "nuxs-kernels"]
    if profile == _Profile.TRAINING:
        sync += ["--no-editable"]
    else:
        compiler = shlex.split(env.get("CXX", "c++"))
        if not compiler or not shutil.which(compiler[0]):
            raise ValueError("install a CUDA 13-compatible host C++ compiler (c++ or CXX)")
        _check_rdma_headers(compiler, env)
    pins = _locked_versions(profile)
    for name in _ARCHIVE_PATHS if profile == _Profile.ALL else ("quack",):
        materialize_source(name)

    # QuACK is a Python wheel. Only the distributed extensions need Torch
    # installed before the build, a host C++ toolchain and CUDA linker aliases.
    python = NATIVE_ENV / "bin/python"
    preflight = [python, "-P", Path(__file__).resolve(), _Command.PREFLIGHT, "--profile", profile]
    subprocess.run(sync, cwd=ROOT, env=env, check=True)
    abi = _torch_abi(pins)
    if profile == _Profile.ALL:
        driver = _driver_for_build(python, env, abi)
        env = _cuda_build_env(NATIVE_ENV, driver, env, pins["nvidia-cuda-nvcc"])
    _build_wheels(uv, python, env, wheel_dir, profile, settings["nuxs"]["deep-gemm"], abi, preflight)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    installer = commands.add_parser(_Command.INSTALL, help="Install and preflight the selected native profile")
    installer.add_argument("--profile", type=_Profile, choices=list(_Profile), default=_Profile.ALL)
    installer.add_argument("--wheel-dir", type=Path, help="Export NuXS and native wheels to a new directory")

    commands.add_parser(_Command.MATERIALIZE, help="Assemble pinned overlay sources without building extensions")
    preflight = commands.add_parser(_Command.PREFLIGHT, help="Check the installed native profile and emit JSON")
    preflight.add_argument("--profile", type=_Profile, choices=list(_Profile), default=_Profile.ALL)
    commands.add_parser(_Command.TEST, help="Run the fused training tests on one Hopper GPU")
    args = parser.parse_args()

    try:
        match _Command(args.command):
            case _Command.PREFLIGHT:
                report = _preflight(args.profile)
                print(json.dumps(report, indent=2))
                return _Exit.BLOCKED if report["status"] is _PreflightStatus.BLOCKED else _Exit.SUCCESS
            case _Command.MATERIALIZE:
                for dependency in _ARCHIVE_PATHS:
                    materialize_source(dependency)
            case _Command.INSTALL:
                setup(profile=args.profile, wheel_dir=args.wheel_dir)
            case _Command.TEST:
                python = NATIVE_ENV / "bin/python"
                if not python.is_file():
                    raise ValueError("run `uv --no-config run setup_native.py install --profile training` first")
                preflight = [python, "-P", __file__, _Command.PREFLIGHT, "--profile", _Profile.TRAINING]
                result = subprocess.run(preflight, cwd=ROOT, check=False)
                if result.returncode:
                    return result.returncode
                return subprocess.run(
                    [python, "-m", "pytest", "-m", "cuda", "tests/training/fused"], cwd=ROOT, check=False
                ).returncode
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        parser.exit(_Exit.BLOCKED, f"Native {args.command} blocked: {error}\n")
    return _Exit.SUCCESS


if __name__ == "__main__":
    raise SystemExit(main())
