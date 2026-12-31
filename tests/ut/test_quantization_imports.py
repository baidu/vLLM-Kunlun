"""Regression tests for GPTQ and MoeWNA16 module imports."""

import importlib.util
import logging
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_gptq_module(stub_module_tree, fused_moe_cls, moe_wna16_config_cls):
    """Load ``quantization/gptq.py`` against isolated vLLM stubs."""
    linear_calls = []
    removed_methods = []
    registered_methods = {}

    def register_quantization_config(name):
        def decorator(cls):
            registered_methods[name] = cls
            return cls

        return decorator

    def get_linear_quant_method(config, layer, prefix, linear_method_cls):
        linear_calls.append((config, layer, prefix, linear_method_cls))
        return ("linear_method", linear_method_cls)

    stub_module_tree("torch", Tensor=object, dtype=object)
    stub_module_tree("torch.nn", Module=object)
    stub_module_tree("torch.nn.parameter", Parameter=object)
    stub_module_tree("vllm.logger", init_logger=logging.getLogger)
    stub_module_tree(
        "vllm.model_executor.layers.fused_moe.layer", FusedMoE=fused_moe_cls
    )
    stub_module_tree(
        "vllm.model_executor.layers.quantization",
        register_quantization_config=register_quantization_config,
    )
    stub_module_tree(
        "vllm.model_executor.layers.quantization.auto_gptq",
        AutoGPTQConfig=type("AutoGPTQConfig", (), {}),
        AutoGPTQLinearMethod=type("AutoGPTQLinearMethod", (), {}),
    )
    stub_module_tree(
        "vllm.model_executor.layers.quantization.base_config",
        QuantizeMethodBase=object,
    )
    stub_module_tree(
        "vllm.model_executor.layers.quantization.utils.gptq_utils",
        get_linear_quant_method=get_linear_quant_method,
    )
    stub_module_tree(
        "vllm.model_executor.layers.quantization.moe_wna16",
        MoeWNA16Config=moe_wna16_config_cls,
    )
    stub_module_tree(
        "vllm_kunlun.quantization.utils",
        _remove_quantization_method=removed_methods.append,
    )

    path = REPO_ROOT / "vllm_kunlun" / "quantization" / "gptq.py"
    spec = importlib.util.spec_from_file_location(
        "vllm_kunlun.quantization._gptq_under_test", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, linear_calls, removed_methods, registered_methods


def test_gptq_fused_moe_uses_upstream_moe_wna16_config(stub_module_tree):
    """FusedMoE layers must delegate to vLLM's upstream ``MoeWNA16Config``."""

    class DummyFusedMoE:
        pass

    captured = {}
    sentinel_method = object()

    class StubMoeWNA16Config:
        @classmethod
        def from_config(cls, config):
            captured["config"] = config
            return cls()

        def get_quant_method(self, layer, prefix):
            captured["layer"] = layer
            captured["prefix"] = prefix
            return sentinel_method

    gptq_mod, linear_calls, removed, registered = _load_gptq_module(
        stub_module_tree, DummyFusedMoE, StubMoeWNA16Config
    )

    cfg = gptq_mod.KunlunGPTQConfig()
    cfg.weight_bits = 4
    cfg.group_size = 128
    layer = DummyFusedMoE()

    result = cfg.get_quant_method(layer, "model.layers.0.mlp.experts")

    assert result is sentinel_method
    assert captured["config"] == {
        "quant_method": "gptq",
        "bits": 4,
        "group_size": 128,
        "sym": True,
        "lm_head": False,
    }
    assert captured["layer"] is layer
    assert captured["prefix"] == "model.layers.0.mlp.experts"
    assert linear_calls == []
    assert removed == ["gptq"]
    assert registered["gptq"] is gptq_mod.KunlunGPTQConfig


def test_gptq_non_moe_layer_uses_linear_quant_method(stub_module_tree):
    """Non-MoE layers must continue delegating to ``KunlunGPTQLinearMethod``."""

    class DummyFusedMoE:
        pass

    class StubMoeWNA16Config:
        @classmethod
        def from_config(cls, config):
            raise AssertionError("MoeWNA16Config should not be used for linear layers")

    gptq_mod, linear_calls, _, _ = _load_gptq_module(
        stub_module_tree, DummyFusedMoE, StubMoeWNA16Config
    )

    cfg = gptq_mod.KunlunGPTQConfig()
    linear_layer = object()

    result = cfg.get_quant_method(linear_layer, "model.layers.0.self_attn.qkv_proj")

    assert result == ("linear_method", gptq_mod.KunlunGPTQLinearMethod)
    assert linear_calls == [
        (
            cfg,
            linear_layer,
            "model.layers.0.self_attn.qkv_proj",
            gptq_mod.KunlunGPTQLinearMethod,
        )
    ]


def test_moe_wna16_imports_dequant_int4_from_quantization_kernels(stub_module_tree):
    """``quantization/moe_wna16.py`` must import ``dequant_int4`` from its moved package."""
    sentinel_dequant_int4 = object()

    class StubMoeWNA16Method:
        pass

    stub_module_tree("torch", Tensor=object, dtype=object)
    stub_module_tree("torch.nn", Module=object)
    stub_module_tree("vllm.distributed", get_tp_group=lambda: None)
    stub_module_tree(
        "vllm.model_executor.layers.quantization.moe_wna16",
        MoeWNA16Method=StubMoeWNA16Method,
    )
    stub_module_tree(
        "vllm.model_executor.utils", set_weight_attrs=lambda *a, **kw: None
    )
    stub_module_tree("vllm_kunlun.ops._kunlun_ops", KunlunOps=SimpleNamespace())
    stub_module_tree(
        "vllm_kunlun.quantization.kernels.quant_ops",
        dequant_int4=sentinel_dequant_int4,
    )

    path = REPO_ROOT / "vllm_kunlun" / "quantization" / "moe_wna16.py"
    spec = importlib.util.spec_from_file_location(
        "vllm_kunlun.quantization._moe_wna16_under_test", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.dequant_int4 is sentinel_dequant_int4
    assert issubclass(module.KunlunMoeWNA16Method, StubMoeWNA16Method)
