"""Real, opt-in DeepGEMM SM90 execution with explicit group and graph ownership.

The full native build patches only the SM90 routed gates (DeepGEMM, MIT). The adapter borrows
all groups, consumes one natural weight layer at a time, and never substitutes a
reference backend. Use one CUDA stream for every layer/captured graph sharing a
workspace. Fatal CUDA/native failures quarantine resources until process exit.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import socket
from importlib import metadata
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

import torch
import torch.distributed as dist

from ..._native import VERSIONS, require_hopper, require_runtime
from ...contract import (
    GATED_ACTIVATIONS,
    BackendUnavailableError,
    ExecutionRoutes,
    LogicalRoutes,
    MoEOutput,
    NullExpertConfig,
    UnsupportedProfileError,
)
from . import (
    DEEPGEMM_COMMIT,
    GATED_SM90_HEADER_SHA256,
    MegaMoESpec,
    MegaMoETopology,
    NaturalWeights,
    RowLimit,
    SharedExpertWeights,
    SharedLayout,
    TPRowPlan,
    WorkspaceLifetime,
    WorkspaceState,
    route_values_valid,
    stage_owned_rows,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType
    from typing import Protocol

    from . import _WeightPairs

    class _SymmetricBuffer(Protocol):
        x: torch.Tensor
        x_sf: torch.Tensor
        topk_idx: torch.Tensor
        topk_weights: torch.Tensor

        def destroy(self) -> None: ...


class _SourceIdentity(TypedDict):
    commit: str
    install: str
    package: str
    activations: tuple[str, ...]
    torch: str
    cuda: str | None
    extension_sha256: str
    sm90_header_sha256: str


_QUARANTINED_WORKSPACES: list[object] = []


def _gather[T](group: dist.ProcessGroup, value: T) -> list[T]:
    values = [value] * group.size()
    dist.all_gather_object(values, value, group=group)
    return values


def _agree(group: dist.ProcessGroup, value: object, error: Exception | None) -> None:
    failure = None if error is None else (type(error).__name__, str(error))
    statuses = _gather(group, (value, failure))
    errors = [item[1] for item in statuses if item[1] is not None]
    if errors:
        if any(item[0] == "BackendUnavailableError" for item in errors):
            kind = BackendUnavailableError
        elif all(item[0] in ("UnsupportedProfileError", "ValueError", "TypeError") for item in errors):
            kind = UnsupportedProfileError
        else:
            kind = RuntimeError
        raise kind(f"collective MegaMoE admission failed: {errors}") from error
    if any(item[0] != value for item in statuses):
        raise UnsupportedProfileError("MegaMoE static metadata differs across ranks")


def deepgemm_source_identity() -> _SourceIdentity:
    """Verify the gated SM90 header and extension against the bundled DeepGEMM receipt."""
    try:
        dist = metadata.distribution("nuxs-kernels")
        if dist.version != VERSIONS["nuxs-kernels"]:
            raise ValueError("wrong nuxs-kernels version")
        location = dist.locate_file("nuxs_kernels/deep_gemm")
        if not isinstance(location, (str, PathLike)):
            raise TypeError("DeepGEMM must be installed on the filesystem")
        package = Path(location).resolve()
        header = package / "include/deep_gemm/impls/sm90_fp8_mega_moe.cuh"
        header_sha256 = hashlib.sha256(header.read_bytes()).hexdigest()
        if header_sha256 != GATED_SM90_HEADER_SHA256:
            raise ValueError("wrong SM90 MegaMoE header")

        receipt = json.loads((package / "_null_expert_build.json").read_text())
        (extension,) = package.glob("_C.*.so")
        if (
            receipt.get("commit") != DEEPGEMM_COMMIT
            or receipt.get("torch") != torch.__version__
            or receipt.get("cuda") != torch.version.cuda
            or receipt.get("sm90_header_sha256") != header_sha256
            or receipt.get("extension_sha256") != hashlib.sha256(extension.read_bytes()).hexdigest()
        ):
            raise ValueError("DeepGEMM wheel receipt does not match the pinned revision, ABI, header and extension")
        return {
            **receipt,
            "commit": DEEPGEMM_COMMIT,
            "install": "wheel",
            "package": str(package),
            "activations": GATED_ACTIVATIONS,
        }
    except (OSError, ValueError, TypeError, AttributeError, metadata.PackageNotFoundError) as error:
        raise BackendUnavailableError(f"requires the pinned DeepGEMM build: {error}") from error


def _load_native() -> tuple[ModuleType, Callable[..., tuple[torch.Tensor, torch.Tensor]]]:
    require_runtime("vllm", "nuxs-kernels")
    try:
        identity = deepgemm_source_identity()
        native = importlib.import_module("nuxs_kernels.deep_gemm")
        if native.__file__ is None or Path(native.__file__).resolve().parent != Path(identity["package"]):
            raise BackendUnavailableError("imported DeepGEMM differs from the pinned distribution")
        for name in ("get_symm_buffer_for_sm90_mega_moe", "transform_weights_for_mega_moe_sm90", "fp8_mega_moe"):
            if not callable(getattr(native, name)):
                raise TypeError(f"{name} is not callable")
        from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8

        if not callable(per_token_group_quant_fp8) or not callable(torch.ops._C.per_token_group_fp8_quant):
            raise TypeError("vLLM fused group128 quantization is unavailable")
    except (ImportError, OSError, AttributeError, TypeError, RuntimeError) as error:
        raise BackendUnavailableError(
            "requires pinned SM90 DeepGEMM and vLLM fused FP8 quantization; no fallback"
        ) from error
    return native, per_token_group_quant_fp8


class MegaMoEWorkspace:
    """One shared symmetric allocation and TP staging arena for serialized layers.

    Construct collectively outside capture. Device and Gloo control groups must
    have identical ordered membership. TP2/TP8 additionally require matching TP
    membership/rank order. Groups are borrowed and are never destroyed here.
    """

    def __init__(  # noqa: C901, PLR0912 - All ranks must validate and agree before collective allocation.
        self,
        spec: MegaMoESpec,
        group: dist.ProcessGroup,
        *,
        control_group: dist.ProcessGroup,
        topology: MegaMoETopology | None = None,
        tp_group: dist.ProcessGroup | None = None,
        max_model_rows: int | None = None,
        row_limit: RowLimit = RowLimit.DEFAULT_16K,
    ) -> None:
        if not dist.is_initialized() or group.rank() < 0 or control_group.rank() < 0:
            raise UnsupportedProfileError("initialized member device/control groups are required")
        if dist.get_backend(control_group) != "gloo" or control_group.size() != group.size():
            raise UnsupportedProfileError("startup control group must be matching Gloo EP membership")
        self.lifetime = WorkspaceLifetime()
        self.spec, self.group, self.control_group = spec, group, control_group
        self.topology = topology or MegaMoETopology(1, spec.ep_size, spec.ep_size)
        self.tp_group = tp_group
        self.max_model_rows = spec.max_tokens_per_rank if max_model_rows is None else max_model_rows
        self._resources: dict[object, object] = {}
        self._capture_token: object | None = None
        error = None
        native = quantizer = None
        try:
            self.device = require_hopper()
            if torch.cuda.is_current_stream_capturing():
                raise UnsupportedProfileError("workspace allocation must precede capture")
            if dist.get_backend(group) != "nccl" or group.size() != spec.ep_size:
                raise UnsupportedProfileError("native group must be matching NCCL EP1/2/8")
            members = dist.get_process_group_ranks(group)
            if members != dist.get_process_group_ranks(control_group):
                raise UnsupportedProfileError("control/device group rank order differs")
            if type(self.max_model_rows) is not int or self.max_model_rows < 1:
                raise UnsupportedProfileError("max_model_rows must be a positive integer")
            self.topology.validate_spec(spec, self.max_model_rows)
            if self.topology.tp_size > 1:
                if (
                    tp_group is None
                    or dist.get_backend(tp_group) != "nccl"
                    or dist.get_process_group_ranks(tp_group) != members
                ):
                    raise UnsupportedProfileError("TP2/TP8 require identical ordered TP and EP device groups")
                if tp_group.rank() != group.rank():
                    raise UnsupportedProfileError("TP and EP local rank indices differ")
            elif tp_group is not None:
                raise UnsupportedProfileError("TP1 does not take an extra tensor-parallel group")
            if self.topology.tp8_profile is not None:
                self.topology.tp8_profile.spec(self.max_model_rows, row_limit)
            native, quantizer = _load_native()
        except Exception as failure:  # noqa: BLE001 - Send any local validation failure to the peer ranks.
            error = failure
        signature = (spec, self.topology, self.max_model_rows, row_limit)
        _agree(control_group, signature, error)
        assert native is not None
        assert quantizer is not None
        peers = _gather(control_group, (socket.gethostname(), self.device.index))
        error = None
        try:
            if len({peer[0] for peer in peers}) != 1 or len(set(peers)) != group.size():
                raise UnsupportedProfileError("MegaMoE requires distinct GPUs in one same-node direct-peer domain")
            for _, index in peers:
                if index != self.device.index and not torch.cuda.can_device_access_peer(self.device, index):
                    raise UnsupportedProfileError("every EP device must have direct peer access")
        except Exception as failure:  # noqa: BLE001 - Send any local peer-access failure to the other ranks.
            error = failure
        _agree(control_group, signature, error)
        self.native, self.quantizer = native, quantizer
        self.stream = torch.cuda.current_stream(self.device)
        try:
            # All gated variants use the same buffer layout; the executor selects the L1 specialization.
            self._buffer: _SymmetricBuffer = native.get_symm_buffer_for_sm90_mega_moe(
                group, spec.num_experts, spec.token_capacity, spec.top_k, spec.hidden_size, spec.intermediate_size
            )
            if self.topology.tp_size > 1:
                capacity = TPRowPlan(self.max_model_rows, group.rank(), self.topology.tp_size).rows_per_rank
                self._rows = (
                    torch.empty((capacity, spec.hidden_size), dtype=torch.bfloat16, device=self.device),
                    torch.empty((capacity, spec.top_k), dtype=torch.int64, device=self.device),
                    torch.empty((capacity, spec.top_k), dtype=torch.float32, device=self.device),
                )
                self._restored = torch.empty(
                    (capacity * self.topology.tp_size, spec.hidden_size), dtype=torch.bfloat16, device=self.device
                )
        except Exception:
            self._poison()
            raise

    def _check_stream(self) -> None:
        if torch.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError("shared workspace execution/capture/replay must use its construction stream")

    def _poison(self) -> None:
        if self.lifetime.state is not WorkspaceState.POISONED:
            self.lifetime.poison()
            _QUARANTINED_WORKSPACES.append(self)

    def close(self) -> None:
        """Release the workspace collectively after all graphs and layers close."""
        if self.lifetime.begin_close():
            try:
                torch.cuda.synchronize(self.device)
                dist.barrier(group=self.control_group)
                self._buffer.destroy()
                del self._buffer
                if self.topology.tp_size > 1:
                    del self._rows, self._restored
                self.lifetime.finish_close()
            except Exception:
                self._poison()
                raise


class MegaMoEExecutor:
    """One complete local expert bank, consuming natural source tensors at loading."""

    def __init__(self, workspace: MegaMoEWorkspace, weights: NaturalWeights, config: NullExpertConfig) -> None:
        self.workspace, self.config = workspace, config
        self._token = object()
        self._packed: _WeightPairs | None = None
        error = None
        pairs = None
        try:
            workspace.lifetime._open()
            workspace._check_stream()
            if workspace.lifetime.owner is not None or workspace.lifetime.graphs:
                raise UnsupportedProfileError("load all layers before concurrent execution or graph capture")
            if torch.cuda.is_current_stream_capturing():
                raise UnsupportedProfileError("load/transform weights before capture")
            workspace.spec.validate_config(config)
            if workspace.topology.tp8_profile is not None:
                workspace.topology.tp8_profile.validate_config(config)
            pairs = weights.pairs(workspace.spec)
            if pairs[0][0].device != workspace.device:
                raise UnsupportedProfileError("expert weights must reside on the current workspace GPU")
            for _, scales in pairs:
                if not bool(torch.isfinite(scales).all() & (scales > 0).all()):
                    raise UnsupportedProfileError("weight scales must be finite positive physical FP32 values")
        except Exception as failure:  # noqa: BLE001 - Send any local weight validation failure to the peer ranks.
            error = failure
        _agree(workspace.control_group, config, error)
        assert pairs is not None
        workspace._resources[self._token] = pairs
        error = None
        packed = None
        try:
            packed = workspace.native.transform_weights_for_mega_moe_sm90(*pairs)
            workspace._resources[self._token] = (pairs, packed)
            if packed[0][0].untyped_storage().data_ptr() == pairs[0][0].untyped_storage().data_ptr():
                raise RuntimeError("native gate/up transform must create nonaliasing interleaved storage")
            torch.cuda.synchronize(workspace.device)
        except Exception as failure:  # noqa: BLE001 - Send any local native transform failure to the peer ranks.
            error = failure
        try:
            _agree(workspace.control_group, config, error)
        except Exception:
            workspace._poison()
            raise
        workspace.lifetime.attach_layer(self._token)
        self._packed = packed
        self._original_gate_up = weights.retire()
        workspace._resources[self._token] = packed

    def require_source_retired(self) -> None:
        """Call after the loader returns; catches external owners of natural gate/up."""
        if self._original_gate_up() is not None:
            raise RuntimeError("natural gate/up still has an external owner; release it before loading another layer")

    def _check_open(self) -> _WeightPairs:
        if self._packed is None:
            raise RuntimeError("MegaMoE executor is closed")
        return self._packed

    def _validate(self, hidden: torch.Tensor, routes: LogicalRoutes | ExecutionRoutes) -> None:
        spec = self.workspace.spec
        if hidden.dtype != torch.bfloat16 or hidden.ndim != 2 or hidden.shape[1] != spec.hidden_size:
            raise UnsupportedProfileError("activations must be BF16 [T,H]")
        if hidden.device != self.workspace.device or not hidden.is_contiguous() or hidden.requires_grad:
            raise UnsupportedProfileError("inference requires contiguous, non-grad input on the workspace GPU")
        if hidden.shape[0] > spec.max_tokens_per_rank:
            raise UnsupportedProfileError("source row count exceeds fixed native capacity")
        if routes.weights.dtype != torch.float32 or routes.expert_ids.dtype not in (torch.int32, torch.int64):
            raise UnsupportedProfileError("routes require FP32 canonical scores and int32/int64 IDs")
        for value in (routes.weights, routes.expert_ids):
            if value.shape != (hidden.shape[0], spec.top_k) or value.device != hidden.device or value.requires_grad:
                raise UnsupportedProfileError("route shapes/devices must align with input and be inference-only")
        # No host count/value reads during replay; malformed GPU inputs are fatal,
        # not a recoverable rank-local exception during a native collective.
        valid = route_values_valid(routes, spec.num_experts, self.config.num_null_slots)
        torch._assert_async(valid, "MegaMoE requires finite canonical scores and distinct in-range real IDs")

    def _forward(
        self, hidden: torch.Tensor, routes: LogicalRoutes | ExecutionRoutes, packed: _WeightPairs
    ) -> torch.Tensor:
        self._validate(hidden, routes)
        workspace = self.workspace
        if torch.cuda.is_current_stream_capturing() and workspace._capture_token is None:
            raise RuntimeError("capture shared native resources through MegaMoEGraph")
        buffer = workspace._buffer
        count = hidden.shape[0]
        if count:
            _, scales = workspace.quantizer(
                hidden,
                group_size=128,
                eps=1e-4,
                dtype=torch.float8_e4m3fn,
                column_major_scales=False,
                tma_aligned_scales=False,
                out_q=buffer.x[:count],
                use_ue8m0=False,
            )
            buffer.x_sf[:count].copy_(scales)
        ids = routes.expert_ids
        if isinstance(routes, LogicalRoutes):
            ids = torch.where(ids < workspace.spec.num_experts, ids, -1)
        buffer.topk_idx[:count].copy_(ids)
        buffer.topk_weights[:count].copy_(routes.weights)
        output = torch.empty_like(hidden)
        # Even T=0 or all-null source ranks must service other ranks' experts.
        workspace.native.fp8_mega_moe(
            output, *packed, buffer, activation=self.config.activation, activation_clamp=None, fast_math=False
        )
        return output

    @torch.no_grad()
    def forward(self, hidden: torch.Tensor, routes: LogicalRoutes | ExecutionRoutes) -> torch.Tensor:
        """Run the routed experts on this rank's source rows using the shared workspace."""
        packed = self._check_open()
        workspace = self.workspace
        workspace._check_stream()
        workspace.lifetime.acquire(self._token)
        try:
            return self._forward(hidden, routes, packed)
        except Exception:
            workspace._poison()
            raise
        finally:
            workspace.lifetime.release(self._token)

    def close(self) -> None:
        """Detach the layer and release its packed weights after outstanding work completes."""
        if self._packed is not None:
            self.workspace.lifetime.detach_layer(self._token)
            try:
                torch.cuda.synchronize(self.workspace.device)
                self._packed = None
                self.workspace._resources.pop(self._token)
            except Exception:
                self.workspace._poison()
                raise


class MegaMoELayer:
    """Gather routed rows in token order. Only a TP-sharded shared expert needs an all-reduce.

    A replicated shared expert runs on each rank's own rows before the gather.
    A sharded expert runs on the full batch. Each rank applies the optional
    sigmoid gate before the ranks sum their contributions.
    """

    def __init__(
        self,
        executor: MegaMoEExecutor,
        *,
        shared: SharedExpertWeights | None = None,
        shared_intermediate_size: int = 0,
        shared_layout: SharedLayout = SharedLayout.REPLICATED,
    ) -> None:
        self.executor, self.shared, self.shared_layout = executor, shared, shared_layout
        workspace = executor.workspace
        error = None
        try:
            executor._check_open()
            if not isinstance(shared_layout, SharedLayout):
                raise UnsupportedProfileError("shared layout must be explicit")
            mode = executor.config.shared_expert_mode
            if (shared is None) != (mode == "absent"):
                raise UnsupportedProfileError("shared branch and routing configuration disagree")
            if (shared is None) != (shared_intermediate_size == 0):
                raise UnsupportedProfileError("shared width and shared weights disagree")
            if shared is not None:
                tp = workspace.topology.tp_size
                if shared_layout is SharedLayout.TP_SHARDED and shared_intermediate_size % tp:
                    raise UnsupportedProfileError("TP-sharded shared width must divide by TP")
                width = (
                    shared_intermediate_size // tp
                    if shared_layout is SharedLayout.TP_SHARDED
                    else shared_intermediate_size
                )
                shared.validate(workspace.spec.hidden_size, width, workspace.device, mode)
            if (
                workspace.topology.tp8_profile is not None
                and shared_intermediate_size != workspace.topology.tp8_profile.shared_intermediate_size
            ):
                raise UnsupportedProfileError("dedicated TP8 profile requires its exact shared width")
        # Send any local shared-expert validation failure to the peer ranks.
        except Exception as failure:  # noqa: BLE001
            error = failure
        _agree(workspace.control_group, (executor.config, shared_intermediate_size, shared_layout), error)
        self._token = object()

    @torch.no_grad()
    def forward(self, hidden: torch.Tensor, routes: LogicalRoutes | ExecutionRoutes) -> MoEOutput:
        """Combine routed and shared experts and return outputs in the original row order."""
        packed = self.executor._check_open()
        workspace = self.executor.workspace
        workspace._check_stream()
        if hidden.ndim != 2 or hidden.shape[0] > workspace.max_model_rows:
            raise UnsupportedProfileError("input exceeds original model-row capacity")
        workspace.lifetime.acquire(self._token)
        try:
            if workspace.topology.tp_size == 1:
                output = self.executor._forward(hidden, routes, packed)
                if self.shared is not None:
                    output = output + self.shared.forward(hidden)
            else:
                plan = TPRowPlan(hidden.shape[0], workspace.group.rank(), workspace.topology.tp_size)
                count = plan.rows_per_rank
                activations, ids, scores = workspace._rows
                storage = activations[:count], ids[:count], scores[:count]
                owned, selected = stage_owned_rows(
                    hidden, routes, plan, num_experts=workspace.spec.num_experts, out=storage
                )
                output = self.executor._forward(owned, selected, packed)
                if self.shared is not None and self.shared_layout is SharedLayout.REPLICATED:
                    output = output + self.shared.forward(owned)
                restored = workspace._restored[: workspace.topology.tp_size * count]
                dist.all_gather_into_tensor(restored, output.contiguous(), group=workspace.tp_group)
                output = restored[: hidden.shape[0]]
                if self.shared is not None and self.shared_layout is SharedLayout.TP_SHARDED:
                    shared = self.shared.forward(hidden)
                    dist.all_reduce(shared, group=workspace.tp_group)
                    output = output + shared
                else:
                    # Without the out-of-place sum, the next gather would overwrite this result.
                    output = output.clone()
            return MoEOutput(output)
        except Exception:
            workspace._poison()
            raise
        finally:
            workspace.lifetime.release(self._token)

    def close(self) -> None:
        """Close the routed executor and release this layer's shared weights."""
        self.executor.close()
        self.shared = None


class MegaMoEGraph:
    """Capture function(hidden, routes) and keep its static inputs alive until close."""

    def __init__(
        self,
        workspace: MegaMoEWorkspace,
        function: Callable[[torch.Tensor, LogicalRoutes | ExecutionRoutes], object],
        hidden: torch.Tensor,
        routes: LogicalRoutes | ExecutionRoutes,
    ) -> None:
        workspace._check_stream()
        if workspace._capture_token is not None or torch.cuda.is_current_stream_capturing():
            raise UnsupportedProfileError("nested or unmanaged CUDA capture is unsupported")
        self.workspace = workspace
        self._graph = torch.cuda.CUDAGraph()
        self.output = None
        workspace.lifetime.retain_graph(self, hidden, routes)
        workspace._capture_token = self
        try:
            with torch.cuda.graph(self._graph, stream=workspace.stream):
                self.output = function(hidden, routes)
        except Exception:
            workspace._poison()
            # Keep the reference: failed capture can leave unknown native work.
            raise
        finally:
            workspace._capture_token = None

    def replay(self) -> object:
        """Replay on the workspace stream. Clone results you need to keep before the next replay overwrites them."""
        if self._graph is None:
            raise RuntimeError("MegaMoE graph is closed")
        self.workspace._check_stream()
        self.workspace.lifetime.acquire(self)
        try:
            self._graph.replay()
        except Exception:
            self.workspace._poison()
            raise
        else:
            return self.output
        finally:
            self.workspace.lifetime.release(self)

    def close(self) -> None:
        """Drain and reset the graph before releasing its output and pinned inputs."""
        if self._graph is not None:
            self.workspace.lifetime._open()
            try:
                torch.cuda.synchronize(self.workspace.device)
                self._graph.reset()
                self._graph = self.output = None
                self.workspace.lifetime.release_graph(self)
            except Exception:
                self.workspace._poison()
                raise
