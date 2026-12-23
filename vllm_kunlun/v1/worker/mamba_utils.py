# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import dataclasses
import itertools
from collections.abc import Callable
from math import prod
from typing import Any

import torch
from vllm.config import CacheConfig
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    get_conv_copy_spec,
    is_conv_state_dim_first,
)
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, MambaSpec
from vllm.v1.utils import CpuGpuBuffer
from vllm.v1.worker.gpu_input_batch import CachedRequestState
from vllm.v1.worker.lora_model_runner_mixin import GPUInputBatch


@triton.jit
def batch_memcpy_kernel(src_ptrs, dst_ptrs, sizes, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)

    src_ptr = tl.load(src_ptrs + pid)
    dst_ptr = tl.load(dst_ptrs + pid)
    size = tl.load(sizes + pid)

    offsets = tl.arange(0, BLOCK_SIZE)
    for i in range(0, size, BLOCK_SIZE):
        mask = (i + offsets) < size

        curr_src_ptr = (src_ptr + i + offsets).to(tl.pointer_type(tl.uint8))
        curr_dst_ptr = (dst_ptr + i + offsets).to(tl.pointer_type(tl.uint8))

        data = tl.load(curr_src_ptr, mask=mask)
        tl.store(curr_dst_ptr, data, mask=mask)


def batch_memcpy(src_ptrs, dst_ptrs, sizes):
    batch = src_ptrs.shape[0]
    assert dst_ptrs.shape[0] == batch
    assert sizes.shape[0] == batch
    torch.ops.xspeedgate_ops.batch_memcpy(src_ptrs, dst_ptrs, sizes)


#     grid = (batch,)
#     BLOCK_SIZE = 1024
#     batch_memcpy_kernel[grid](src_ptrs, dst_ptrs, sizes, BLOCK_SIZE=BLOCK_SIZE)

# def _make_uint8_view_from_ptr(ptr: int, size: int, device: torch.device) -> torch.Tensor:
#    storage = torch._C._construct_storage_from_data_pointer(ptr, device, size)
#    tensor = torch.empty(0, dtype=torch.uint8, device=device)
#    return tensor.set_(storage, 0, (size,), (1,))


# def batch_memcpy(src_ptrs, dst_ptrs, sizes):
#    batch = src_ptrs.shape[0]
#    assert dst_ptrs.shape[0] == batch
#    assert sizes.shape[0] == batch
#    if batch == 0:
#        return
#
#    device = src_ptrs.device
#    src_ptrs_cpu = src_ptrs.detach().cpu().tolist()
#    dst_ptrs_cpu = dst_ptrs.detach().cpu().tolist()
#    sizes_cpu = sizes.detach().cpu().tolist()
#
#    for src_ptr, dst_ptr, size in zip(src_ptrs_cpu, dst_ptrs_cpu, sizes_cpu):
#        if size <= 0 or src_ptr == dst_ptr:
#            continue
#        src = _make_uint8_view_from_ptr(src_ptr, size, device)
#        dst = _make_uint8_view_from_ptr(dst_ptr, size, device)
#        dst.copy_(src, non_blocking=True)


@dataclasses.dataclass
class MambaSpecDecodeGPUContext:
    """GPU spec-decode state copies for hybrid Mamba models on Kunlun XPU.

    Upstream implements this with Triton kernels
    (``postprocess_mamba_fused_kernel`` / ``precopy_mamba_align_fused_kernel``),
    which Kunlun XPU cannot JIT-compile. Kunlun ships native equivalents in
    ``xspeedgate_ops`` with identical signatures, so this class keeps the
    upstream interface and dispatches to the native ops instead.

    Semantics are the upstream ones, unchanged:
    - postprocess: after verification, save the running state at the
      block-aligned position, shifting the conv window by ``accept_token_bias``
      and selecting the accepted column for temporal states.
    - precopy: before the forward pass, migrate each request's state from its
      previous block column into the new window block.

    Metadata layout matches ``_native_align_layout`` in
    ``v1/worker/gpu/model_states/mamba_hybrid.py``: 8 int arrays describing
    every (layer, state_type) tensor, plus per-group block-table pointers.
    """

    # Per-(layer, state_type) byte-copy metadata, indexed by state_idx.
    state_base_addrs: torch.Tensor
    state_block_strides: torch.Tensor
    state_elem_sizes: torch.Tensor
    state_inner_sizes: torch.Tensor
    state_conv_widths: torch.Tensor
    state_group_indices: torch.Tensor
    state_dim_row_count: torch.Tensor
    state_dim_row_stride: torch.Tensor

    block_size: int
    num_layers: int
    num_state_types: int
    mamba_group_ids: list[int]
    num_groups: int

    num_accepted_tokens_out: torch.Tensor

    block_table_ptrs: torch.Tensor
    block_table_stride_req: int = 0

    # Staging buffers the runner fills in _prepare_inputs / preprocess_mamba.
    mamba_state_idx_buf: CpuGpuBuffer | None = None
    num_scheduled_tokens_buf: CpuGpuBuffer | None = None
    num_computed_tokens_buf: CpuGpuBuffer | None = None
    num_draft_tokens_buf: CpuGpuBuffer | None = None
    precopy_src_col_buf: CpuGpuBuffer | None = None
    precopy_token_bias_buf: CpuGpuBuffer | None = None

    is_initialized: bool = False

    # SD conv states cannot express a window shift through the DS-shaped
    # precopy op, so they are copied as one flat scalar row (see
    # ``_conv_flat_metadata``). Populated alongside the main metadata.
    _conv_flat: list[tuple[int, list[torch.Tensor]]] = dataclasses.field(
        default_factory=list
    )
    # Temporal-only metadata for precopy: the native op's SD conv branch does
    # not implement window shifts, so conv states are excluded here and handled
    # through ``_conv_flat`` instead.
    _temporal_metadata: list[torch.Tensor] = dataclasses.field(default_factory=list)
    _state_tensors: list[torch.Tensor] = dataclasses.field(default_factory=list)

    @classmethod
    def create(
        cls,
        max_num_reqs: int,
        kv_cache_config: KVCacheConfig,
        num_state_types: int,
        device: torch.device,
        make_buffer: Callable[..., CpuGpuBuffer],
    ) -> "MambaSpecDecodeGPUContext":
        """Allocate buffers; byte metadata is filled in later."""
        mamba_group_ids, mamba_spec = get_mamba_groups(kv_cache_config)
        num_layers = sum(
            len(kv_cache_config.kv_cache_groups[gid].layer_names)
            for gid in mamba_group_ids
        )
        total_states = num_layers * num_state_types

        def _zeros(dtype):
            return torch.zeros(total_states, dtype=dtype, device=device)

        return cls(
            state_base_addrs=_zeros(torch.int64),
            state_block_strides=_zeros(torch.int64),
            state_elem_sizes=_zeros(torch.int32),
            state_inner_sizes=_zeros(torch.int64),
            state_conv_widths=_zeros(torch.int32),
            state_group_indices=_zeros(torch.int32),
            state_dim_row_count=_zeros(torch.int32),
            state_dim_row_stride=_zeros(torch.int64),
            block_size=mamba_spec.block_size,
            num_layers=num_layers,
            num_state_types=num_state_types,
            mamba_group_ids=mamba_group_ids,
            num_groups=len(mamba_group_ids),
            num_accepted_tokens_out=torch.zeros(
                max_num_reqs, dtype=torch.int32, device=device
            ),
            block_table_ptrs=torch.zeros(
                len(mamba_group_ids), dtype=torch.int64, device=device
            ),
            mamba_state_idx_buf=make_buffer(max_num_reqs, dtype=torch.int32),
            num_scheduled_tokens_buf=make_buffer(max_num_reqs, dtype=torch.int32),
            num_computed_tokens_buf=make_buffer(max_num_reqs, dtype=torch.int32),
            num_draft_tokens_buf=make_buffer(max_num_reqs, dtype=torch.int32),
            precopy_src_col_buf=make_buffer(max_num_reqs, dtype=torch.int32),
            precopy_token_bias_buf=make_buffer(max_num_reqs, dtype=torch.int32),
            is_initialized=False,
        )

    def _conv_flat_metadata(self, values, conv_groups):
        """Synthetic one-row DS view of the SD conv states for precopy.

        The native precopy op shifts the window only in its DS branch (per dim
        row). An SD conv state ``(state_len, dim)`` is equivalent to a single
        DS row of ``state_len * dim`` scalars with the bias scaled by ``dim``:
        source offset ``bias*dim*elem`` and length ``(state_len-bias)*dim*elem``
        are exactly the SD copy. Mirrors ``_native_align_layout``.
        """
        out = []
        dtypes = (
            torch.int64,
            torch.int64,
            torch.int64,
            torch.int64,
            torch.int32,
            torch.int32,
            torch.int32,
            torch.int64,
        )
        for inner_size, indices in conv_groups.items():
            flat = [[column[i] for i in indices] for column in values]
            flat[3] = [1] * len(indices)
            flat[4] = [values[4][i] * inner_size for i in indices]
            flat[6] = [1] * len(indices)
            flat[7] = [values[4][i] * inner_size * values[2][i] for i in indices]
            out.append(
                (
                    inner_size,
                    [
                        torch.tensor(v, dtype=dt, device=self.state_base_addrs.device)
                        for v, dt in zip(flat, dtypes)
                    ],
                )
            )
        return out

    def initialize_from_forward_context(
        self,
        kv_cache_config: KVCacheConfig,
        forward_context: dict[str, Any],
        mamba_state_copy_funcs: tuple[MambaStateCopyFunc, ...],
        block_tables: list[torch.Tensor],
    ) -> None:
        """Cache byte-layout metadata for every mamba state tensor.

        Idempotent: metadata is static after model load, so this runs once per
        worker.
        """
        if self.is_initialized:
            return

        values = [[] for _ in range(8)]
        conv_groups: dict[int, list[int]] = {}
        temporal_indices: list[int] = []
        state_tensors: list[torch.Tensor] = []
        idx = 0
        for group_local_idx, mamba_group_id in enumerate(self.mamba_group_ids):
            layer_names = kv_cache_config.kv_cache_groups[mamba_group_id].layer_names
            for layer_name in layer_names:
                attention = forward_context[layer_name]
                kv_caches: list[torch.Tensor] = attention.kv_cache
                for state_type_idx, state in enumerate(kv_caches):
                    is_conv = (
                        mamba_state_copy_funcs[state_type_idx] is get_conv_copy_spec
                    )
                    row = [
                        state.data_ptr(),
                        (state.stride(0) if state.dim() > 1 else state.numel())
                        * state.element_size(),
                        state.element_size(),
                        state.stride(1) if is_conv else state[0].numel(),
                        state.size(1) if is_conv else 0,
                        group_local_idx,
                        0,
                        0,
                    ]
                    if is_conv:
                        if is_conv_state_dim_first():
                            raise NotImplementedError(
                                "spec decode with the DS conv state layout is "
                                "not implemented on Kunlun XPU"
                            )
                        if state.dim() != 3 or state.stride(2) != 1:
                            raise ValueError(
                                "native SD copy requires contiguous conv token rows, "
                                f"got shape {tuple(state.shape)} "
                                f"stride {tuple(state.stride())}"
                            )
                        conv_groups.setdefault(state.size(2), []).append(idx)
                    else:
                        temporal_indices.append(idx)
                    for target, value in zip(values, row):
                        target.append(value)
                    state_tensors.append(state)
                    idx += 1

        dtypes = (
            torch.int64,
            torch.int64,
            torch.int32,
            torch.int64,
            torch.int32,
            torch.int32,
            torch.int32,
            torch.int64,
        )
        device = self.state_base_addrs.device
        (
            self.state_base_addrs,
            self.state_block_strides,
            self.state_elem_sizes,
            self.state_inner_sizes,
            self.state_conv_widths,
            self.state_group_indices,
            self.state_dim_row_count,
            self.state_dim_row_stride,
        ) = [torch.tensor(v, dtype=dt, device=device) for v, dt in zip(values, dtypes)]
        self._conv_flat = self._conv_flat_metadata(values, conv_groups)
        temporal = [m[temporal_indices].contiguous() for m in self._metadata()]
        if temporal:
            # Temporal copies vectorize with uint64 loads; match the dtype the
            # native op expects for the element-size column.
            temporal[2] = temporal[2].to(torch.int64)
        self._temporal_metadata = temporal
        # Keep the tensors alive: the metadata holds raw data_ptr() values.
        self._state_tensors = state_tensors

        assert (
            len(block_tables) == self.num_groups
        ), f"expected {self.num_groups} block tables, got {len(block_tables)}"
        strides = {bt.stride(0) for bt in block_tables}
        assert (
            len(strides) == 1
        ), f"all mamba block tables must share stride(0), got {strides}"
        self.block_table_stride_req = int(next(iter(strides)))
        for i, bt in enumerate(block_tables):
            self.block_table_ptrs[i] = bt.data_ptr()

        self.is_initialized = True

    def _metadata(self) -> list[torch.Tensor]:
        return [
            self.state_base_addrs,
            self.state_block_strides,
            self.state_elem_sizes,
            self.state_inner_sizes,
            self.state_conv_widths,
            self.state_group_indices,
            self.state_dim_row_count,
            self.state_dim_row_stride,
        ]

    def run_fused_postprocess(
        self,
        num_reqs: int,
        num_accepted_tokens_gpu: torch.Tensor,
        mamba_state_idx_gpu: torch.Tensor,
        num_scheduled_tokens_gpu: torch.Tensor,
        num_computed_tokens_gpu: torch.Tensor,
        num_draft_tokens_gpu: torch.Tensor,
    ) -> None:
        """Save the running state at the block-aligned position (native op)."""
        if num_reqs == 0 or not self.is_initialized:
            return

        # The op only overwrites entries where src_block == dest_block, so
        # seed it with the current counts to preserve the rest.
        self.num_accepted_tokens_out[:num_reqs].copy_(
            num_accepted_tokens_gpu[:num_reqs]
        )

        torch.ops.xspeedgate_ops.postprocess_mamba(
            num_accepted_tokens_gpu,
            mamba_state_idx_gpu,
            num_scheduled_tokens_gpu,
            num_computed_tokens_gpu,
            num_draft_tokens_gpu,
            self.block_table_ptrs,
            self.block_table_stride_req,
            *self._metadata(),
            self.num_accepted_tokens_out,
            None,  # idx_mapping: V1 decision arrays are already in req order
            num_reqs,
            self.block_size,
            False,  # precomputed_new_computed: V1 passes the real triple
            is_conv_state_dim_first(),
        )

    def run_fused_precopy(
        self,
        num_reqs: int,
        state_idx_gpu: torch.Tensor,
        src_col_gpu: torch.Tensor,
        token_bias_gpu: torch.Tensor,
        idx_mapping: torch.Tensor | None,
    ) -> None:
        """Migrate each request's previous running block into its new window."""
        if num_reqs == 0 or not self.is_initialized:
            return

        if self._temporal_metadata:
            torch.ops.xspeedgate_ops.precopy_mamba_align_fused_kernel(
                state_idx_gpu,
                src_col_gpu,
                token_bias_gpu,
                self.block_table_ptrs,
                self.block_table_stride_req,
                *self._temporal_metadata,
                idx_mapping,
                num_reqs,
                1024,
                is_conv_state_dim_first(),
                1,
            )
        # SD conv needs the flat one-row view with the bias scaled by the
        # contiguous row size (dim).
        for inner_size, conv_metadata in self._conv_flat:
            torch.ops.xspeedgate_ops.precopy_mamba_align_fused_kernel(
                state_idx_gpu,
                src_col_gpu,
                token_bias_gpu * inner_size,
                self.block_table_ptrs,
                self.block_table_stride_req,
                *conv_metadata,
                idx_mapping,
                num_reqs,
                1024,
                True,
                1,
            )


class _UnsupportedTritonKernel:
    """Importable placeholder for a Triton kernel that Kunlun does not run.

    Mimics the ``kernel[grid](...)`` launch interface so any accidental use
    fails with a clear message instead of an obscure ``TypeError``.
    """

    def __init__(self, name: str, reason: str):
        self._name = name
        self._reason = reason

    def _fail(self, *args, **kwargs):
        raise NotImplementedError(
            f"{self._name} is not supported on Kunlun XPU: {self._reason}"
        )

    def __getitem__(self, grid):
        return self._fail

    __call__ = _fail


# Only launched by ``MambaSpecDecodeGPUContext`` (spec decode + hybrid); the
# align path itself is implemented natively in ``model_states/mamba_hybrid.py``.
preprocess_mamba_align_fused_kernel = _UnsupportedTritonKernel(
    "preprocess_mamba_align_fused_kernel",
    "the fused align preprocess is only used by MambaSpecDecodeGPUContext "
    "(speculative decoding on a hybrid model), which is unimplemented.",
)


def get_mamba_groups(kv_cache_config: KVCacheConfig) -> tuple[list[int], MambaSpec]:
    mamba_group_ids: list[int] = []
    mamba_specs: list[MambaSpec] = []
    for i in range(len(kv_cache_config.kv_cache_groups)):
        kv_cache_spec = kv_cache_config.kv_cache_groups[i].kv_cache_spec
        if isinstance(kv_cache_spec, MambaSpec):
            mamba_group_ids.append(i)
            mamba_specs.append(kv_cache_spec)
    assert len(mamba_group_ids) > 0, "no mamba layers in the model"
    assert all(mamba_specs[0] == spec for spec in mamba_specs)
    return mamba_group_ids, mamba_specs[0]


@dataclasses.dataclass
class MambaCopyBuffers:
    src_ptrs: CpuGpuBuffer
    dst_ptrs: CpuGpuBuffer
    sizes: CpuGpuBuffer
    mamba_group_ids: list[int]
    mamba_spec: MambaSpec
    offset: int = 0

    @classmethod
    def create(
        cls,
        max_num_reqs: int,
        kv_cache_config: KVCacheConfig,
        copy_funcs: tuple[MambaStateCopyFunc, ...],
        make_buffer: Callable[..., CpuGpuBuffer],
    ) -> "MambaCopyBuffers":
        mamba_group_ids, mamba_spec = get_mamba_groups(kv_cache_config)
        entries_per_req = sum(
            len(kv_cache_config.kv_cache_groups[gid].layer_names)
            for gid in mamba_group_ids
        ) * len(copy_funcs)
        n = max_num_reqs * entries_per_req
        return cls(
            src_ptrs=make_buffer(n, dtype=torch.int64),
            dst_ptrs=make_buffer(n, dtype=torch.int64),
            sizes=make_buffer(n, dtype=torch.int64),
            mamba_group_ids=mamba_group_ids,
            mamba_spec=mamba_spec,
        )


def collect_mamba_copy_meta(
    copy_bufs: MambaCopyBuffers,
    kv_cache_config: KVCacheConfig,
    mamba_state_copy_funcs: tuple[MambaStateCopyFunc, ...],
    mamba_group_ids: list[int],
    src_block_idx: int,
    dest_block_idx: int,
    accept_token_bias: int,
    req_state: CachedRequestState,
    forward_context: dict[str, Any],
) -> None:
    if src_block_idx == dest_block_idx and accept_token_bias == 0:
        return

    src_ptrs_np = copy_bufs.src_ptrs.np
    dst_ptrs_np = copy_bufs.dst_ptrs.np
    sizes_np = copy_bufs.sizes.np
    offset = copy_bufs.offset

    for mamba_group_id in mamba_group_ids:
        block_ids = req_state.block_ids[mamba_group_id]
        dest_block_id = block_ids[dest_block_idx]
        layer_names = kv_cache_config.kv_cache_groups[mamba_group_id].layer_names
        for layer_name in layer_names:
            attention = forward_context[layer_name]
            kv_caches: list[torch.Tensor] = attention.kv_cache
            for state, state_copy_func in zip(kv_caches, mamba_state_copy_funcs):
                copy_spec = state_copy_func(
                    state, block_ids, src_block_idx, accept_token_bias + 1
                )

                src_ptrs_np[offset] = copy_spec.start_addr
                dst_ptrs_np[offset] = state[dest_block_id].data_ptr()
                sizes_np[offset] = copy_spec.num_elements * state.element_size()
                offset += 1

    copy_bufs.offset = offset


def do_mamba_copy_block(copy_bufs: MambaCopyBuffers):
    n = copy_bufs.offset
    if n == 0:
        return
    batch_memcpy(
        copy_bufs.src_ptrs.copy_to_gpu(n),
        copy_bufs.dst_ptrs.copy_to_gpu(n),
        copy_bufs.sizes.copy_to_gpu(n),
    )


def preprocess_mamba(
    scheduler_output: SchedulerOutput,
    kv_cache_config: KVCacheConfig,
    cache_config: CacheConfig,
    mamba_state_idx: dict[str, int],
    input_batch: GPUInputBatch,
    requests: dict[str, CachedRequestState],
    forward_context: dict[str, Any],
    mamba_state_copy_funcs: tuple[MambaStateCopyFunc, ...],
    copy_bufs: MambaCopyBuffers,
    align_ctx: MambaSpecDecodeGPUContext | None = None,
):
    """
    Copy the mamba state of previous step to the last
    (1 + num_speculative_blocks) block.
    """
    mamba_group_ids = copy_bufs.mamba_group_ids
    mamba_spec = copy_bufs.mamba_spec
    num_speculative_blocks = mamba_spec.num_speculative_blocks
    # TODO(Chen): we need to optimize this function a lot
    assert cache_config.enable_prefix_caching
    block_size = mamba_spec.block_size
    finished_req_ids = scheduler_output.finished_req_ids
    preempted_req_ids = scheduler_output.preempted_req_ids or set()
    # We need to clear mamba_state_idx for resumed requests. When requests are
    # force-preempted (e.g., during reset_prefix_cache / KV cache flush),
    # they appear in resumed_req_ids without a corresponding entry in
    # preempted_req_ids, leaving stale mamba_state_idx entries that can
    # point to block indices beyond the new (smaller) block allocation.
    resumed_req_ids = scheduler_output.scheduled_cached_reqs.resumed_req_ids
    for req_id in itertools.chain(finished_req_ids, preempted_req_ids, resumed_req_ids):
        mamba_state_idx.pop(req_id, None)

    copy_bufs.offset = 0
    for i, req_id in enumerate(input_batch.req_ids):
        req_state = requests[req_id]
        prev_state_idx = mamba_state_idx.get(req_id)
        if prev_state_idx is None:
            # new / resumed request, no previous state
            # if num_computed_tokens is 0, prev_state_idx will be -1
            prev_state_idx = (req_state.num_computed_tokens - 1) // block_size

        num_scheduled_tokens = scheduler_output.num_scheduled_tokens[req_id]
        num_blocks: int = (
            cdiv(req_state.num_computed_tokens + num_scheduled_tokens, block_size)
            + num_speculative_blocks
        )

        # We always save the current running state at the last
        # (1 + num_speculative_blocks) block.
        # A corner case worth mention here: assume we have block_size = 4 and
        # num_speculative_tokens = 2. The request is [A, B, C] and contains 2 draft
        # tokens [draft 1, draft 2]. Then we will have:
        # Block 0: [A, B, C, draft 1]
        # Block 1: [draft 2, TOFILL, TOFILL, TOFILL]
        # Block 2: speculative block
        # Block 3: speculative block
        # And use block 1 to save the running state.
        curr_state_idx = num_blocks - 1 - num_speculative_blocks
        mamba_state_idx[req_id] = curr_state_idx
        if prev_state_idx != -1 and prev_state_idx != curr_state_idx:
            collect_mamba_copy_meta(
                copy_bufs,
                kv_cache_config,
                mamba_state_copy_funcs,
                mamba_group_ids,
                prev_state_idx,
                curr_state_idx,
                input_batch.num_accepted_tokens_cpu[i] - 1,
                req_state,
                forward_context,
            )
            input_batch.num_accepted_tokens_cpu[i] = 1
    do_mamba_copy_block(copy_bufs)


# --- upstream helpers this module shadows ---------------------------------
# ``vllm.v1.worker.mamba_utils`` is redirected to this file, so the V1 model
# runner's spec-decode helpers (``stage_postprocess_inputs_to_gpu`` and
# friends) have to be reachable from here. They are pure Python with no Triton
# launch, so they are delegated to the real upstream module rather than copied:
# loading it by path keeps the semantics tied to the vLLM version in use.
_upstream_mamba_utils = None


def _upstream():
    """Load the real ``vllm.v1.worker.mamba_utils`` that this module shadows."""
    global _upstream_mamba_utils
    if _upstream_mamba_utils is None:
        import importlib.util
        import os
        import sys

        import vllm.v1.worker as _worker_pkg

        path = os.path.join(os.path.dirname(_worker_pkg.__file__), "mamba_utils.py")
        spec = importlib.util.spec_from_file_location(
            "_vllm_upstream_mamba_utils", path
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _upstream_mamba_utils = module
    return _upstream_mamba_utils


def stage_postprocess_inputs_to_gpu(*args, **kwargs):
    """Stage per-request inputs for the fused postprocess (upstream impl)."""
    return _upstream().stage_postprocess_inputs_to_gpu(*args, **kwargs)


def postprocess_mamba_align_gpu(*args, **kwargs):
    """Align-mode postprocess; drives ``ctx.run_fused_postprocess`` (upstream)."""
    return _upstream().postprocess_mamba_align_gpu(*args, **kwargs)


def postprocess_mamba_all(*args, **kwargs):
    """``mamba_cache_mode == "all"`` postprocess (upstream impl)."""
    return _upstream().postprocess_mamba_all(*args, **kwargs)


def preprocess_mamba_all_specdec(*args, **kwargs):
    """``mamba_cache_mode == "all"`` spec-decode preprocess (upstream impl)."""
    return _upstream().preprocess_mamba_all_specdec(*args, **kwargs)


def cleanup_mamba_state_idx(*args, **kwargs):
    """Drop finished/preempted requests from ``mamba_state_idx`` (upstream)."""
    return _upstream().cleanup_mamba_state_idx(*args, **kwargs)


@dataclasses.dataclass
class MambaBuffers:
    """Single owner for all mamba-specific runner buffers.

    ``preprocess`` is needed whenever ``mamba_cache_mode == "align"``;
    ``postprocess_align`` is needed only when align is combined with
    speculative decoding on a hybrid model, and is ``None`` otherwise.
    """

    preprocess: MambaCopyBuffers
    postprocess_align: MambaSpecDecodeGPUContext | None = None

    @classmethod
    def create(
        cls,
        max_num_reqs: int,
        kv_cache_config: KVCacheConfig,
        copy_funcs: tuple[MambaStateCopyFunc, ...],
        make_buffer: Callable[..., CpuGpuBuffer],
        device=None,
        with_postprocess_align: bool = False,
    ) -> "MambaBuffers":
        return cls(
            preprocess=MambaCopyBuffers.create(
                max_num_reqs, kv_cache_config, copy_funcs, make_buffer
            ),
            postprocess_align=(
                MambaSpecDecodeGPUContext.create(
                    max_num_reqs=max_num_reqs,
                    kv_cache_config=kv_cache_config,
                    num_state_types=len(copy_funcs),
                    device=device,
                    make_buffer=make_buffer,
                )
                if with_postprocess_align
                else None
            ),
        )


def get_hybrid_attention_mamba_layout(
    kv_cache_shape: tuple[int, ...],
    kv_cache_stride: tuple[int, ...],
    kv_cache_spec: AttentionSpec,
    block_dim: int,
    layer_idx: int,
    kernel_block_size: int,
) -> tuple[tuple[int, ...], int]:
    """
    Compute the stride and storage offset for the hybrid attention+mamba layout.

    Args:
        kv_cache_shape: The shape of the KV cache tensor.
        kv_cache_stride: The stride of the KV cache tensor.
        kv_cache_spec: The specification of the KV cache.
        layer_idx: The index of the layer.
        kernel_num_blocks: The number of kernel blocks.
        kernel_block_size: The size of the kernel block.
    Returns:
        A tuple containing the target stride and storage offset.
    """
    target_stride_list = list(kv_cache_stride)
    storage_offset = 0

    attn_pack_size = kv_cache_spec.pack_size
    # block_dim: 0 means (num_blocks, 2, ...); 1 means (2, num_blocks, ...).
    if block_dim != 0:
        # Hybrid attention+mamba uses (2, num_blocks, ...) logical shape but
        # (num_blocks, 2, ...) physical layout.
        assert kv_cache_shape[0] == 2, (
            "Fail to determine whether the layout is "
            "(2, num_blocks, ...) or (num_blocks, 2, ...) for "
            f"a tensor of shape {kv_cache_shape}"
        )
        assert block_dim == 1
        hidden_size = prod(kv_cache_shape[2:])
        target_stride_list[0] = hidden_size
        target_stride_list[1] = 2 * hidden_size
    # When multiple attention layers share one physical KV cache block
    # (attn_pack_size > 1), scale the block-dim stride by attn_pack_size
    # and compute this layer's element offset within the shared block.
    if attn_pack_size > 1:
        target_stride_list[block_dim] *= attn_pack_size
        dtype_size = get_dtype_size(kv_cache_spec.dtype)
        num_element_per_page = kv_cache_spec.page_size_bytes // dtype_size
        num_blocks_per_kv_block = kv_cache_spec.block_size // kernel_block_size
        num_element_per_attn_pack = (
            num_element_per_page // num_blocks_per_kv_block // attn_pack_size
        )
        attn_pack_idx = layer_idx % attn_pack_size
        storage_offset = attn_pack_idx * num_element_per_attn_pack
    return tuple(target_stride_list), storage_offset


def postprocess_mamba(
    scheduler_output: SchedulerOutput,
    kv_cache_config: KVCacheConfig,
    input_batch: GPUInputBatch,
    requests: dict[str, CachedRequestState],
    mamba_state_idx: dict[str, int],
    forward_context: dict[str, Any],
    mamba_state_copy_funcs: tuple[MambaStateCopyFunc, ...],
    copy_bufs: MambaCopyBuffers,
):
    """
    If a blocks is converted from partial block to full block in this step, copy the
    state from the block for running state to the new full block.
    """
    num_scheduled_tokens_dict = scheduler_output.num_scheduled_tokens
    scheduled_spec_decode_tokens_dict = scheduler_output.scheduled_spec_decode_tokens
    num_accepted_tokens_cpu = input_batch.num_accepted_tokens_cpu
    mamba_group_ids = copy_bufs.mamba_group_ids
    mamba_spec = copy_bufs.mamba_spec
    copy_bufs.offset = 0
    for i, req_id in enumerate(input_batch.req_ids):
        req_state = requests[req_id]
        num_computed_tokens = req_state.num_computed_tokens
        num_draft_tokens = len(scheduled_spec_decode_tokens_dict.get(req_id, []))
        num_scheduled_tokens = num_scheduled_tokens_dict[req_id]
        num_accepted_tokens = num_accepted_tokens_cpu[i]
        num_tokens_running_state = (
            num_computed_tokens + num_scheduled_tokens - num_draft_tokens
        )
        new_num_computed_tokens = num_tokens_running_state + num_accepted_tokens - 1
        aligned_new_computed_tokens = (
            new_num_computed_tokens // mamba_spec.block_size * mamba_spec.block_size
        )
        # TODO: how to ensure all blocks that cache_blocks called are cached here?
        if aligned_new_computed_tokens >= num_tokens_running_state:
            accept_token_bias = aligned_new_computed_tokens - num_tokens_running_state
            src_block_idx = mamba_state_idx[req_id]
            dest_block_idx = aligned_new_computed_tokens // mamba_spec.block_size - 1
            collect_mamba_copy_meta(
                copy_bufs,
                kv_cache_config,
                mamba_state_copy_funcs,
                mamba_group_ids,
                src_block_idx,
                dest_block_idx,
                accept_token_bias,
                req_state,
                forward_context,
            )
            if src_block_idx == dest_block_idx:
                num_accepted_tokens_cpu[i] = 1
    do_mamba_copy_block(copy_bufs)
