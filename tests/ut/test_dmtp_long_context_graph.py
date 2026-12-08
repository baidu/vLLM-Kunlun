# SPDX-License-Identifier: Apache-2.0
"""CPU checks for DMTP long-context staging and DFlash2 SWA capture."""

import importlib.util
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


@pytest.fixture
def graph_capture(stub_module_tree):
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
    loader = importlib.util.spec_from_file_location("_dflash_graph_under_test", path)
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)

    def setup(window, prefill_attention):
        # Match torch.library.CustomOpDef's signature exposure.
        ops.prefill_attention = SimpleNamespace(_init_fn=prefill_attention)
        layer = SimpleNamespace(
            impl=SimpleNamespace(sliding_window=window),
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
                    layers=[SimpleNamespace(self_attn=SimpleNamespace(attn=layer))]
                )
            ),
        )
        return manager

    return setup


def test_capture_requires_both_swa_keywords(graph_capture):
    def prefill(*, max_query_len, max_context_len):
        pass

    assert graph_capture(None, prefill).validate_capture()
    with pytest.raises(RuntimeError, match="swa_left.*swa_right"):
        graph_capture(4096, prefill).validate_capture()


def test_capture_accepts_swa_keywords_and_checks_alignment(graph_capture):
    def prefill(*, max_query_len, max_context_len, swa_left, swa_right):
        pass

    assert graph_capture(4096, prefill).validate_capture()
    with pytest.raises(RuntimeError, match="aligned to 32"):
        graph_capture(4097, prefill).validate_capture()


@pytest.fixture
def context_window(dmtp):
    def setup(upper, block_counts, *, device_lengths=None, use_swa=True):
        spec = dmtp.DMTPSpeculator.__new__(dmtp.DMTPSpeculator)
        spec.window, spec.max_model_len, spec.num_query_per_req = 4096, 20480, 8
        spec.device, spec.separate_query = "cpu", False
        spec._graph_swa_enabled, spec._separate_query_logged = use_swa, set()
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


@pytest.mark.parametrize(
    "upper,blocks", [([8192, 16384], [17, 33]), ([8188], [17])]
)
def test_long_context_graph_fast_path_uses_only_host_lengths(
    context_window, upper, blocks
):
    spec, batch = context_window(upper, blocks)
    spec._stage_context_window(batch, torch.zeros(len(upper)))
    assert spec._can_replay_query()
    assert all(layer.self_attn.context_pages is None for layer in spec.model.model.layers)


def test_rejection_brings_lookahead_within_all_allocated_groups(context_window):
    spec, batch = context_window([8190], [17], device_lengths=[8190])
    tables = spec.block_tables
    tables.num_blocks.np = np.array([[17], [32]])
    tables.kernel_block_sizes.append(256)
    tables.input_block_tables.append(torch.arange(33).view(1, -1) + 100)
    spec.draft_kv_cache_group_ids.append(1)
    spec._stage_context_window(batch, torch.tensor([6]))
    assert spec._can_replay_query()
    assert all(layer.self_attn.context_pages is None for layer in spec.model.model.layers)


@pytest.mark.parametrize(
    "length,blocks,use_swa,reason",
    [
        (4605, 9, True, "unallocated_lookahead"),
        (20475, 41, True, "near_max_model_len"),
        (5000, 10, False, "no_backend_swa"),
    ],
)
def test_long_context_boundary_uses_only_owned_history(
    context_window, length, blocks, use_swa, reason
):
    spec, batch = context_window(
        [length], [blocks], device_lengths=[length], use_swa=use_swa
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
    assert all(layer.self_attn.context_pages is None for layer in spec.model.model.layers)
