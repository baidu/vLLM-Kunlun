# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for MoE sigmoid routing and block_statistic forwarding."""

import importlib.util
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_module(name: str, relative_path: str):
    path = REPO_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def ct_moe_module(stub_module_tree, monkeypatch):
    class BaseFusedMoEMethod:
        def __init__(self, moe):
            self.moe = moe

    stub_module_tree("compressed_tensors", CompressionFormat=SimpleNamespace())
    stub_module_tree("vllm.logger", init_logger=logging.getLogger)
    stub_module_tree(
        "vllm.model_executor.layers.fused_moe",
        FusedMoEConfig=object,
        FusedMoEMethodBase=BaseFusedMoEMethod,
        UnquantizedFusedMoEMethod=BaseFusedMoEMethod,
    )
    stub_module_tree(
        "vllm.model_executor.layers.quantization.compressed_tensors"
        ".compressed_tensors_moe.compressed_tensors_moe_w8a8_int8",
        CompressedTensorsW8A8Int8MoEMethod=BaseFusedMoEMethod,
    )
    stub_module_tree(
        "vllm.model_executor.layers.quantization.compressed_tensors"
        ".compressed_tensors_moe.compressed_tensors_moe_wna16",
        CompressedTensorsWNA16MoEMethod=BaseFusedMoEMethod,
    )
    stub_module_tree(
        "vllm.model_executor.layers.quantization.compressed_tensors"
        ".schemes.compressed_tensors_wNa16",
        WNA16_SUPPORTED_BITS=(4, 8),
    )
    stub_module_tree(
        "vllm.model_executor.layers.quantization.compressed_tensors.utils",
        should_ignore_layer=lambda *a, **k: False,
    )
    stub_module_tree("vllm.model_executor.utils", set_weight_attrs=lambda *a, **k: None)
    stub_module_tree("vllm_kunlun.ops._kunlun_ops", KunlunOps=SimpleNamespace())
    stub_module_tree(
        "vllm_kunlun.quantization.kernels.quant_ops",
        convert_packed_int4=lambda x: x,
        dequant_int4_native=lambda **k: None,
    )
    stub_module_tree(
        "vllm_kunlun.quantization.compressed_tensors.compressed_tensors",
        validate_int4_format=lambda *a, **k: None,
        validate_w4a8_int=lambda *a, **k: None,
    )

    # Avoid registering global torch custom ops when loading the module.
    def passthrough_custom_op(*args, **kwargs):
        def decorator(fn):
            fn.register_fake = lambda fake_fn: fake_fn
            return fn

        return decorator

    monkeypatch.setattr(torch.library, "custom_op", passthrough_custom_op)
    return _load_module(
        "vllm_kunlun.quantization.compressed_tensors._ct_moe_under_test",
        "vllm_kunlun/quantization/compressed_tensors/compressed_tensors_moe.py",
    )


def _install_fake_moe_ops(monkeypatch, calls):
    def moe_softmax_topk_norm(**kwargs):
        calls.append(("softmax", kwargs))

    def moe_sigmoid_group_topk_norm(**kwargs):
        calls.append(("sigmoid", kwargs))
        kwargs["topk_index"].zero_()
        kwargs["norm_score"].fill_(1.0 / kwargs["norm_score"].shape[-1])

    def moe_pre_small(topk_ids, num_experts, index_have_neg, sort_mode, x):
        m, k = topk_ids.shape
        return (
            torch.arange(m * k, dtype=torch.int32),
            torch.zeros(num_experts + 1, dtype=torch.int32),
            torch.zeros(m * k, x.shape[-1], dtype=x.dtype),
        )

    def quant2d(src, dst_q, dst_scale, force_sdnn=True):
        dst_q.zero_()
        dst_scale.fill_(1.0)

    def moe_fc(**kwargs):
        kwargs["y"].zero_()

    def silu_and_mul(out, inp):
        out.zero_()

    def moe_post(**kwargs):
        kwargs["y"].zero_()

    fake_c = SimpleNamespace(
        moe_softmax_topk_norm=moe_softmax_topk_norm,
        moe_sigmoid_group_topk_norm=moe_sigmoid_group_topk_norm,
        quant2d=quant2d,
        moe_fc=moe_fc,
        silu_and_mul=silu_and_mul,
        moe_post=moe_post,
    )
    fake_xsg = SimpleNamespace(moe_pre_small=moe_pre_small)
    monkeypatch.setattr(torch.ops, "_C", fake_c, raising=False)
    monkeypatch.setattr(torch.ops, "xspeedgate_ops", fake_xsg, raising=False)


def _make_method_and_layer(
    ct_moe_module,
    *,
    scoring_func="sigmoid",
    bias=None,
    num_expert_group=None,
    topk_group=None,
    routed_scaling_factor=1.0,
):
    moe_cfg = SimpleNamespace(experts_per_token=2)
    input_quant = SimpleNamespace(dynamic=True)
    method = ct_moe_module.KunlunCompressedTensorsW8A8Int8MoEMethod(
        weight_quant=SimpleNamespace(),
        input_quant=input_quant,
        moe=moe_cfg,
    )
    layer = SimpleNamespace(
        w13_weight=torch.zeros((8, 16, 4), dtype=torch.int8),
        w13_weight_scale=torch.ones((8, 16, 1), dtype=torch.float32),
        w2_weight=torch.zeros((8, 4, 8), dtype=torch.int8),
        w2_weight_scale=torch.ones((8, 4, 1), dtype=torch.float32),
        scoring_func=scoring_func,
        e_score_correction_bias=bias,
        num_expert_group=num_expert_group,
        topk_group=topk_group,
        routed_scaling_factor=routed_scaling_factor,
    )
    return method, layer


def test_w8a8_monolithic_reads_ungrouped_sigmoid_and_bias_from_layer(
    ct_moe_module, monkeypatch
):
    calls = []
    _install_fake_moe_ops(monkeypatch, calls)
    bias_1d = torch.arange(8, dtype=torch.bfloat16)
    method, layer = _make_method_and_layer(
        ct_moe_module,
        scoring_func="sigmoid",
        bias=bias_1d,
        num_expert_group=None,
        topk_group=None,
        routed_scaling_factor=1.0,
    )

    x = torch.zeros((2, 4), dtype=torch.bfloat16)
    router_logits = torch.zeros((2, 8), dtype=torch.bfloat16)
    # Mirror vLLM 0.25.1 RoutedExperts.forward_monolithic(layer, x, router_logits, input_ids)
    out = method.apply_monolithic(
        layer=layer,
        x=x,
        router_logits=router_logits,
        input_ids=None,
    )

    assert out.shape == (2, 4)
    assert len(calls) == 1
    kind, kwargs = calls[0]
    assert kind == "sigmoid"
    assert kwargs["n_group"] == 1
    assert kwargs["topk_group"] == 1
    assert kwargs["scale"] == 1.0
    assert kwargs["bias"].shape == (1, 8)
    assert kwargs["bias"].dtype == torch.float32
    assert kwargs["bias"].is_contiguous()
    torch.testing.assert_close(kwargs["bias"], bias_1d.float().reshape(1, 8))


def test_w8a8_monolithic_preserves_grouped_sigmoid_and_zero_bias_fallback(
    ct_moe_module, monkeypatch
):
    calls = []
    _install_fake_moe_ops(monkeypatch, calls)
    method, layer = _make_method_and_layer(
        ct_moe_module,
        scoring_func="sigmoid",
        bias=None,
        num_expert_group=4,
        topk_group=2,
        routed_scaling_factor=2.5,
    )

    method.apply_monolithic(
        layer=layer,
        x=torch.zeros((2, 4), dtype=torch.bfloat16),
        router_logits=torch.zeros((2, 8), dtype=torch.bfloat16),
    )

    assert len(calls) == 1
    kind, kwargs = calls[0]
    assert kind == "sigmoid"
    assert kwargs["n_group"] == 4
    assert kwargs["topk_group"] == 2
    assert kwargs["scale"] == 2.5
    assert kwargs["bias"].shape == (1, 8)
    assert kwargs["bias"].dtype == torch.float32
    assert torch.count_nonzero(kwargs["bias"]).item() == 0


def test_w8a8_monolithic_softmax_and_unsupported_scoring(ct_moe_module, monkeypatch):
    calls = []
    _install_fake_moe_ops(monkeypatch, calls)
    method, layer = _make_method_and_layer(ct_moe_module, scoring_func="softmax")

    method.apply_monolithic(
        layer=layer,
        x=torch.zeros((2, 4), dtype=torch.bfloat16),
        router_logits=torch.zeros((2, 8), dtype=torch.bfloat16),
    )
    assert len(calls) == 1
    assert calls[0][0] == "softmax"

    layer.scoring_func = "unsupported"
    with pytest.raises(ValueError, match="Unsupported scoring function"):
        method.apply_monolithic(
            layer=layer,
            x=torch.zeros((2, 4), dtype=torch.bfloat16),
            router_logits=torch.zeros((2, 8), dtype=torch.bfloat16),
        )


def test_custom_ops_moe_sigmoid_forwards_block_statistic_kwarg():
    source = (REPO_ROOT / "vllm_kunlun/ops/_custom_ops.py").read_text(encoding="utf-8")
    start = source.index('@custom_op("_C::moe_sigmoid_group_topk_norm"')
    end = source.index("moe_sigmoid_group_topk_norm.register_fake", start)
    section = source[start:end]

    assert "block_statistic=block_static" in section
    assert section.count("block_statistic=block_static") == 2
    assert "block_static=block_static" not in section
