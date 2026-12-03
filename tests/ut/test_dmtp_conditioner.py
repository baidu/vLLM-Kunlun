# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU coverage for the DMTP draft embedding layout."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn


@pytest.fixture
def dmtp_model(stub_module):
    class DraftBackbone(nn.Module):
        def __init__(self, *, vllm_config, **kwargs):
            super().__init__()
            self.layers = vllm_config.layers

    stub_module(
        "vllm_kunlun.models.qwen3_dflash2",
        DFlash2Qwen3Attention=nn.Module,
        DFlash2Qwen3DecoderLayer=nn.Module,
        DFlash2Qwen3ForCausalLM=nn.Module,
        DFlash2Qwen3Model=DraftBackbone,
    )
    model_path = (
        Path(__file__).resolve().parents[2] / "vllm_kunlun" / "models" / "qwen3_dmtp.py"
    )
    spec = importlib.util.spec_from_file_location(
        "vllm_kunlun.models._dmtp_under_test", model_path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dmtp_conditioner_only_updates_t1(dmtp_model):
    conditioner = dmtp_model.T1Conditioner(width=2, rank=2, eps=1e-6)
    embeddings = torch.arange(32, dtype=torch.float32).view(16, 2)
    native_hidden = torch.tensor([[2.0, 0.0], [0.0, -3.0]])
    with torch.no_grad():
        conditioner.down.weight.copy_(torch.eye(2))
        conditioner.up.weight.copy_(torch.eye(2))
        output = conditioner(embeddings, native_hidden).view(2, 8, 2)

    blocks = embeddings.view(2, 8, 2)
    normalized = (
        native_hidden / (native_hidden.square().mean(-1, keepdim=True) + 1e-6).sqrt()
    )
    torch.testing.assert_close(output[:, 0], blocks[:, 0], rtol=0, atol=0)
    torch.testing.assert_close(
        output[:, 1], blocks[:, 1] + nn.functional.silu(normalized)
    )
    torch.testing.assert_close(output[:, 2:], blocks[:, 2:], rtol=0, atol=0)


@pytest.mark.parametrize("all_kunlun", [True, False])
def test_dmtp_swa_binding_keeps_full_attention_kv_spec(
    dmtp_model, stub_module_tree, all_kunlun
):
    class KunlunAttentionImpl:
        sliding_window = None

    stub_module_tree(
        "vllm_kunlun.v1.attention.backends.kunlun_attn",
        KunlunAttentionImpl=KunlunAttentionImpl,
    )
    layers = [
        SimpleNamespace(
            self_attn=SimpleNamespace(
                attn=SimpleNamespace(impl=KunlunAttentionImpl(), sliding_window=None)
            )
        )
        for _ in range(5)
    ]
    if not all_kunlun:
        layers[-1].self_attn.attn.impl = SimpleNamespace(sliding_window=None)

    config = SimpleNamespace(
        hidden_size=4,
        rope_parameters=None,
        partial_rotary_factor=0.25,
        max_position_embeddings=20480,
        dflash_config={
            "swa_window_size": 4096,
            "draft_layer_context_windows": [4096] * 5,
            "mtp_prefix_rank": 2,
            "mtp_prefix_eps": 1e-6,
        },
    )
    vllm_config = SimpleNamespace(
        layers=layers,
        model_config=SimpleNamespace(max_model_len=20480),
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(hf_config=config)
        ),
    )
    model = dmtp_model.DMTPBackbone(vllm_config=vllm_config)
    assert model.uses_backend_swa is all_kunlun
    for layer in model.layers:
        assert layer.self_attn.attn.impl.sliding_window == (4096 if all_kunlun else None)
        assert layer.self_attn.attn.sliding_window is None


def test_boundary_attention_rejects_graph_buffers(dmtp_model):
    attention = dmtp_model.DMTPAttention()
    attention.attn = SimpleNamespace(_kunlun_dflash_graph_buffers=object())
    attention.context_pages = []
    with pytest.raises(AssertionError, match="boundary attention"):
        attention.forward(None, None)
