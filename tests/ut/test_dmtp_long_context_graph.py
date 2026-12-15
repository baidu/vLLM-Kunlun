# SPDX-License-Identifier: Apache-2.0
"""CPU checks for DMTP long-context staging and shared block masks."""

import importlib.util
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


@pytest.fixture
def graph_capture(stub_module_tree, monkeypatch):
    class KunlunAttentionBackend:
        pass

    support = SimpleNamespace(value=1)
    ops = stub_module_tree("kunlun_ops")
    for name, attrs in {
        "vllm.config.compilation": {"CUDAGraphMode": object},
        "vllm.logger": {"init_logger": logging.getLogger},
        "vllm.v1.attention.backend": {
            "AttentionCGSupport": SimpleNamespace(UNIFORM_BATCH=support)
        },
        "vllm.v1.worker.gpu.cudagraph_utils": {"CudaGraphManager": object},
        "vllm.v1.worker.gpu.input_batch": {"InputBatch": object},
        "vllm_kunlun.v1.attention.backends.kunlun_attn": {
            "KunlunAttentionBackend": KunlunAttentionBackend
        },
    }.items():
        stub_module_tree(name, **attrs)
    path = (
        Path(__file__).resolve().parents[2]
        / "vllm_kunlun/v1/worker/gpu/spec_decode/dflash2/cudagraph.py"
    )
    name = "vllm_kunlun.v1.worker.gpu.spec_decode.dflash2.cudagraph"
    loader = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(loader)
    monkeypatch.setitem(sys.modules, name, module)
    loader.loader.exec_module(module)

    def setup(window, prefill_attention):
        # Match torch.library.CustomOpDef's signature exposure.
        ops.prefill_attention = SimpleNamespace(_init_fn=prefill_attention)
        layer = SimpleNamespace(
            query_quant=None,
            calculate_kv_scales=False,
            layer_name="draft.layers.0",
        )
        group = SimpleNamespace(
            backend=KunlunAttentionBackend,
            get_metadata_builder=lambda _: SimpleNamespace(
                get_cudagraph_support=lambda *_: support
            ),
            kv_cache_spec=None,
        )
        manager = module.DFlash2CudaGraphManager.__new__(module.DFlash2CudaGraphManager)
        manager.needs_capture = lambda: True
        manager.speculator = SimpleNamespace(
            vllm_config=None,
            attn_groups=[[group]],
            model=SimpleNamespace(
                model=SimpleNamespace(
                    block_window=window,
                    layers=[SimpleNamespace(self_attn=SimpleNamespace(attn=layer))],
                )
            ),
        )
        return manager

    return setup


@pytest.mark.parametrize(
    "prefill,missing",
    [
        pytest.param(lambda *, mask: None, "max_query_len", id="mask-only"),
        (lambda *, mask, max_query_len: None, "max_context_len"),
        (lambda *, mask, max_context_len: None, "max_query_len"),
        (lambda *, max_query_len, max_context_len: None, "mask"),
        (lambda *, mask, max_query_len, max_context_len: None, None),
    ],
)
def test_block_window_prefill_requirements_in_eager_and_capture(
    dmtp, context_window, graph_capture, monkeypatch, prefill, missing
):
    manager = graph_capture(4096, prefill)
    if missing:
        with pytest.raises(RuntimeError, match=missing):
            manager.validate_capture()
    else:
        assert manager.validate_capture()

    # Eager setup skips graph validation. Exercise DMTP's own capability check.
    monkeypatch.setattr(
        dmtp.DFlash2Speculator, "set_attn", lambda *_: None, raising=False
    )
    monkeypatch.setattr(dmtp, "init_attn_backend", lambda *a, **kw: ([], None, None))
    spec, batch = context_window([5000], [10], device_lengths=[5000])
    spec.native_name, spec.draft_attn_layer_names = "native", {"native", "draft"}
    spec.vllm_config = None
    spec.model.model.block_window = spec.window
    spec.set_attn(None, None, spec.block_tables)
    assert spec._block_mask_enabled is (missing is None)
    spec._stage_context_window(batch, torch.tensor([0]))
    assert spec.separate_query is (missing is not None)


def test_capture_requires_mask_only_for_block_window(graph_capture):
    def prefill(*, max_query_len, max_context_len):
        pass

    assert graph_capture(None, prefill).validate_capture()
    with pytest.raises(RuntimeError, match="mask"):
        graph_capture(4096, prefill).validate_capture()


def test_mask_capture_needs_no_native_swa_or_alignment(graph_capture):
    def prefill(*, max_query_len, max_context_len, mask):
        pass

    assert graph_capture(4096, prefill).validate_capture()
    assert graph_capture(4097, prefill).validate_capture()


@pytest.mark.parametrize("window", [0, -1, 4096.5, True])
def test_mask_capture_rejects_invalid_window(graph_capture, window):
    def prefill(*, max_query_len, max_context_len, mask):
        pass

    with pytest.raises(RuntimeError, match="positive integer"):
        graph_capture(window, prefill).validate_capture()


@pytest.mark.parametrize(
    "dtype,mask_dtype",
    [
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.float32),
    ],
)
def test_block_mask_dtype_and_bias(dmtp, dtype, mask_dtype):
    md = SimpleNamespace(
        kv_lod_xpu=torch.tensor([0, 4105], dtype=torch.int32),
        block_tables=torch.arange(40).view(1, -1),
    )
    mask = dmtp.dmtp_window_metadata(md, 512, 4096, 8, 20480, dtype).block_window_mask
    assert mask.dtype == mask_dtype
    assert (mask[..., 0] == -10000).all()
    assert not mask[..., 1:].any()


@pytest.mark.parametrize("scale", [1, 2])
def test_dmtp_page_size_checks_width_and_stride_independently(dmtp, scale):
    # Shape [K/V, page, head, token, dim]. Hybrid caches interleave K and V.
    cache = torch.empty(2, 4, 1, 512, 8)
    if scale == 2:
        cache = torch.empty(4, 2, 1, 512, 8).transpose(0, 1)
    attn = SimpleNamespace(
        layer_name="draft.0",
        kv_cache=cache,
        impl=SimpleNamespace(_get_block_table_scale=lambda key: scale),
    )
    dmtp.validate_dmtp_page_size(attn, 512)
    with pytest.raises(ValueError, match="kernel block size"):
        dmtp.validate_dmtp_page_size(attn, 256)
    attn.impl._get_block_table_scale = lambda key: 3 - scale
    with pytest.raises(ValueError, match="block stride"):
        dmtp.validate_dmtp_page_size(attn, 512)


@pytest.mark.parametrize("page", [128, 512])
def test_shared_history_boundary_for_every_query(dmtp, page):
    anchors = [0, 2048, 4092, 4096, 4097, 8188, 8192, 15928, 20472]
    lengths = torch.tensor([0] + [a + 8 for a in anchors], dtype=torch.int32)
    lod = lengths.cumsum(0, dtype=torch.int32)
    table = torch.arange(len(anchors) * (20480 // page)).view(len(anchors), -1) + 10
    md = SimpleNamespace(kv_lod_xpu=lod.clone(), block_tables=table.clone())
    view = dmtp.dmtp_window_metadata(md, page, 4096, 8, 20480, torch.float16)
    for i, anchor in enumerate(anchors):
        length = int(view.kv_lod_xpu[i + 1] - view.kv_lod_xpu[i])
        first = max(0, anchor - 4096)
        count = (length + page - 1) // page
        start = first // page
        torch.testing.assert_close(
            view.block_tables[i, :count], table[i, start : start + count]
        )
        assert not view.block_tables[i, count:].any()
        pos = torch.arange(length) + start * page
        for mask in view.block_window_mask[i, 0]:
            torch.testing.assert_close(
                pos[mask[:length] == 0], torch.arange(first, anchor + 8)
            )
    torch.testing.assert_close(md.kv_lod_xpu, lod)
    torch.testing.assert_close(md.block_tables, table)
    md.block_tables = table[:, :-1]
    with pytest.raises(ValueError, match="block table"):
        dmtp.dmtp_window_metadata(md, page, 4096, 8, 20480, torch.float16)


@pytest.fixture
def context_window(dmtp):
    def setup(upper, block_counts, *, device_lengths=None, use_mask=True):
        spec = dmtp.DMTPSpeculator.__new__(dmtp.DMTPSpeculator)
        spec.window, spec.max_model_len, spec.num_query_per_req = 4096, 20480, 8
        spec.device, spec.separate_query = "cpu", False
        spec._block_mask_enabled, spec._separate_query_logged = use_mask, set()
        spec.draft_kv_cache_group_ids, spec._layer_group_idx = [0], [0] * 5
        spec.query_offsets = torch.arange(8)
        layers = [
            SimpleNamespace(self_attn=SimpleNamespace(context_pages=None))
            for _ in range(5)
        ]
        spec.model = SimpleNamespace(model=SimpleNamespace(layers=layers))
        width = max(block_counts) + 1
        table = torch.arange(len(upper) * width).view(len(upper), width) + 10
        for i, count in enumerate(block_counts):
            table[i, count:] = 9999  # Stale, unallocated entries.
        spec.block_tables = SimpleNamespace(
            num_blocks=SimpleNamespace(np=np.array([block_counts])),
            kernel_block_sizes=[512],
            input_block_tables=[table],
        )

        class HostOnlyBatch(SimpleNamespace):
            @property
            def seq_lens(self):
                pytest.fail("The CPU fast path must not access device lengths")

        batch_type = HostOnlyBatch if device_lengths is None else SimpleNamespace
        batch = batch_type(
            num_reqs=len(upper),
            idx_mapping_np=np.arange(len(upper)),
            seq_lens_cpu_upper_bound=torch.tensor(upper),
        )
        if device_lengths is not None:
            batch.seq_lens = torch.tensor(device_lengths)
        return spec, batch

    return setup


@pytest.mark.parametrize("upper,blocks", [([8192, 16384], [17, 33]), ([8188], [17])])
def test_long_context_graph_fast_path_uses_only_host_lengths(
    context_window, upper, blocks
):
    spec, batch = context_window(upper, blocks)
    spec._stage_context_window(batch, torch.zeros(len(upper)))
    assert spec._can_replay_query()
    assert all(
        layer.self_attn.context_pages is None for layer in spec.model.model.layers
    )


def test_rejection_brings_lookahead_within_all_allocated_groups(context_window):
    spec, batch = context_window([8190], [17], device_lengths=[8190])
    tables = spec.block_tables
    tables.num_blocks.np = np.array([[17], [32]])
    tables.kernel_block_sizes.append(256)
    tables.input_block_tables.append(torch.arange(33).view(1, -1) + 100)
    spec.draft_kv_cache_group_ids.append(1)
    spec._stage_context_window(batch, torch.tensor([6]))
    assert spec._can_replay_query()
    assert all(
        layer.self_attn.context_pages is None for layer in spec.model.model.layers
    )


@pytest.mark.parametrize(
    "length,blocks,use_mask,reason",
    [
        (4605, 9, True, "unallocated_lookahead"),
        (20475, 41, True, "near_max_model_len"),
        (5000, 10, False, "no_block_mask"),
    ],
)
def test_long_context_boundary_uses_only_owned_history(
    context_window, length, blocks, use_mask, reason
):
    spec, batch = context_window(
        [length], [blocks], device_lengths=[length], use_mask=use_mask
    )
    spec._stage_context_window(batch, torch.tensor([0]))
    assert not spec._can_replay_query()
    assert spec._separate_query_logged == {reason}
    torch.testing.assert_close(
        spec.true_query_positions[0], torch.arange(length, length + 8)
    )
    positions = torch.arange(length - spec.window, length)
    table = spec.block_tables.input_block_tables[0]
    for layer in spec.model.model.layers:
        [(pages, offsets)] = layer.self_attn.context_pages
        torch.testing.assert_close(pages, table[0, positions // 512])
        torch.testing.assert_close(offsets, positions % 512)
        assert not (pages == 9999).any()


def test_boundary_state_is_cleared_if_native_mtp_fails(context_window, monkeypatch):
    spec, batch = context_window([4605], [9], device_lengths=[4605])
    batch.idx_mapping = torch.tensor([0])

    def fail_after_staging(batch, hidden, anchors, rejected, dummy_run):
        spec._stage_context_window(batch, rejected)
        assert spec.separate_query
        raise RuntimeError("native MTP failed")

    monkeypatch.setattr(spec, "_update_native", fail_after_staging)
    with pytest.raises(RuntimeError, match="native MTP failed"):
        spec.propose(
            batch,
            None,
            None,
            None,
            None,
            torch.tensor([1]),
            torch.tensor([0]),
            torch.tensor([1]),
            torch.tensor([0]),
            None,
            None,
        )
    assert spec._can_replay_query()
    assert all(
        layer.self_attn.context_pages is None for layer in spec.model.model.layers
    )
