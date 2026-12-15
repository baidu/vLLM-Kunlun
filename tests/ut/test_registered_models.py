# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for registered Kunlun models against vLLM 0.25.1 APIs."""

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "vllm_kunlun" / "models"


class _DummyLayer(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, x, *args, **kwargs):
        return (x, args[0]) if args else x


class _DummyLinear(_DummyLayer):
    def forward(self, x):
        return x, None


def _make_v0251_env(stub_module_tree, monkeypatch):
    """Install minimal vLLM 0.25.1 module stubs with exact public signatures."""
    rope_calls: list[dict] = []

    def get_rope(
        head_size: int,
        max_position: int,
        is_neox_style: bool = True,
        rope_parameters: dict | None = None,
        dtype: torch.dtype | None = None,
        dual_chunk_attention_config: dict | None = None,
    ):
        rope_calls.append(
            {
                "head_size": head_size,
                "max_position": max_position,
                "is_neox_style": is_neox_style,
                "rope_parameters": rope_parameters,
            }
        )
        return lambda positions, q, k: (q, k)

    def set_default_rope_theta(config, default_theta: float) -> None:
        if getattr(config, "rope_parameters", None) is None:
            config.rope_parameters = {"rope_type": "default"}
        config.rope_parameters.setdefault("rope_theta", default_theta)

    embed = lambda n, d, **kw: nn.Embedding(n, d)  # noqa: E731
    stubs = {
        "xspeedgate_ops": {},
        "transformers": {
            "PretrainedConfig": SimpleNamespace,
            "GptOssConfig": SimpleNamespace,
        },
        "vllm": {"ModelRegistry": SimpleNamespace(register_model=lambda *_: None)},
        "vllm.compilation.decorators": {
            "support_torch_compile": lambda *a, **kw: (
                a[0] if a and callable(a[0]) else (lambda cls: cls)
            )
        },
        "vllm.config": {
            "CacheConfig": object,
            "VllmConfig": object,
            "get_current_vllm_config": lambda: None,
        },
        "vllm.distributed": {
            "get_ep_group": lambda: SimpleNamespace(world_size=1, rank_in_group=0),
            "get_pp_group": lambda: SimpleNamespace(
                is_first_rank=True, is_last_rank=True
            ),
            "get_tensor_model_parallel_rank": lambda: 0,
            "get_tensor_model_parallel_world_size": lambda: 1,
            "tensor_model_parallel_all_gather": lambda x: x,
            "tensor_model_parallel_all_reduce": lambda x: x,
        },
        "vllm.logger": {
            "init_logger": lambda _: SimpleNamespace(info=lambda *a, **k: None)
        },
        "vllm.model_executor.custom_op": {"PluggableLayer": nn.Module},
        "vllm.model_executor.layers.activation": {"SiluAndMul": _DummyLayer},
        "vllm.model_executor.layers.attention": {"Attention": _DummyLayer},
        "vllm.model_executor.layers.fused_moe": {"FusedMoE": _DummyLayer},
        "vllm.model_executor.layers.fused_moe.layer": {"FusedMoE": _DummyLayer},
        "vllm.model_executor.layers.layernorm": {"RMSNorm": _DummyLayer},
        "vllm.model_executor.layers.linear": {
            "MergedColumnParallelLinear": _DummyLinear,
            "QKVParallelLinear": _DummyLinear,
            "RowParallelLinear": _DummyLinear,
        },
        "vllm.model_executor.layers.logits_processor": {"LogitsProcessor": _DummyLayer},
        "vllm.model_executor.layers.quantization": {"QuantizationConfig": object},
        "vllm.model_executor.layers.rotary_embedding": {"get_rope": get_rope},
        "vllm.model_executor.layers.vocab_parallel_embedding": {
            "ParallelLMHead": embed,
            "VocabParallelEmbedding": embed,
        },
        "vllm.model_executor.model_loader.weight_utils": {
            "default_weight_loader": lambda *a, **k: None,
            "maybe_remap_kv_scale_name": lambda name, _: name,
        },
        "vllm.model_executor.models.interfaces": {
            name: type(name, (), {})
            for name in (
                "MixtureOfExperts",
                "SupportsEagle3",
                "SupportsLoRA",
                "SupportsPP",
            )
        },
        "vllm.model_executor.models.utils": {
            "AutoWeightsLoader": object,
            "PPMissingLayer": _DummyLayer,
            "WeightsMapper": lambda **kw: kw,
            "extract_layer_index": lambda p: (
                int(p.split(".")[-1]) if p.split(".")[-1].isdigit() else 0
            ),
            "is_pp_missing_parameter": lambda *a: False,
            "make_empty_intermediate_tensors_factory": lambda k, h: (lambda b: {}),
            "make_layers": lambda n, fn, prefix="": (
                0,
                n,
                nn.ModuleList([fn(prefix=f"{prefix}.{i}") for i in range(n)]),
            ),
            "maybe_prefix": lambda p, n: f"{p}.{n}" if p else n,
            "sequence_parallel_chunk": lambda x: x,
        },
        "vllm.sequence": {"IntermediateTensors": dict},
        "vllm.transformers_utils.config": {
            "set_default_rope_theta": set_default_rope_theta
        },
        "vllm.utils": {"random_uuid": lambda: "0" * 16},
        "vllm.utils.math_utils": {"cdiv": lambda a, b: (a + b - 1) // b},
        "vllm.v1.attention.backend": {
            "AttentionType": SimpleNamespace(
                DECODER="decoder", ENCODER_ONLY="encoder_only"
            )
        },
    }
    for mod_name, attrs in stubs.items():
        stub_module_tree(mod_name, **attrs)
    return rope_calls


def _load_model_module(filename: str):
    path = MODELS_DIR / filename
    spec = importlib.util.spec_from_file_location(f"kunlun_ut_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_models_do_not_import_oot_layers_from_kunlun_ops():
    """Models must import OOT-dispatched layers from vllm (#432)."""
    forbidden = {
        "vllm_kunlun.ops.attention.layer",
        "vllm_kunlun.ops.vocab_parallel_embedding",
        "vllm_kunlun.ops.layernorm",
        "vllm_kunlun.ops.linear",
    }
    offenders = [
        f"{path.name}:{node.lineno}:{node.module}"
        for path in sorted(MODELS_DIR.glob("*.py"))
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.ImportFrom) and node.module in forbidden
    ]
    assert offenders == []


@pytest.mark.parametrize("legacy_attr", [False, True])
def test_seed_oss_instantiates_and_embeds_with_v0251_apis(
    stub_module_tree, monkeypatch, legacy_attr
):
    rope_calls = _make_v0251_env(stub_module_tree, monkeypatch)
    mod = _load_model_module("seed_oss.py")
    rope_cfg = (
        {"rope_theta": 500000.0}
        if legacy_attr
        else {"rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0}}
    )
    hf_config = SimpleNamespace(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        hidden_act="silu",
        rms_norm_eps=1e-6,
        max_position_embeddings=1024,
        tie_word_embeddings=False,
        **rope_cfg,
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config),
        cache_config=SimpleNamespace(sliding_window=None),
        quant_config=None,
        lora_config=None,
    )

    model = mod.SeedOssForCausalLM(vllm_config=vllm_config)
    assert model.embed_input_ids(torch.tensor([1, 2, 3])).shape == (3, 16)
    expected = 500000.0 if legacy_attr else 1000000.0
    assert rope_calls[0]["rope_parameters"]["rope_theta"] == expected


@pytest.mark.parametrize("legacy_scaling", [False, True])
def test_gpt_oss_instantiates_and_embeds_with_v0251_apis(
    stub_module_tree, monkeypatch, legacy_scaling
):
    rope_calls = _make_v0251_env(stub_module_tree, monkeypatch)
    mod = _load_model_module("gpt_oss.py")
    yarn = {
        "rope_type": "yarn",
        "factor": 32.0,
        "original_max_position_embeddings": 4096,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
    }
    rope_cfg = (
        {"rope_theta": 150000.0, "rope_scaling": yarn}
        if legacy_scaling
        else {"rope_parameters": {"rope_theta": 150000.0, **yarn}}
    )
    hf_config = SimpleNamespace(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        num_local_experts=4,
        num_experts_per_tok=2,
        sliding_window=128,
        max_position_embeddings=2048,
        tie_word_embeddings=False,
        **rope_cfg,
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config, max_model_len=2048),
        cache_config=None,
        quant_config=None,
        parallel_config=SimpleNamespace(
            enable_expert_parallel=False, use_sequence_parallel_moe=False
        ),
    )

    model = mod.GptOssForCausalLM(vllm_config=vllm_config)
    assert model.embed_input_ids(torch.tensor([0, 4])).shape == (2, 16)
    assert rope_calls[0]["rope_parameters"]["rope_type"] == "yarn"
    assert rope_calls[0]["rope_parameters"]["factor"] == 32.0


def test_mimo_v2_flash_attention_uses_v0251_get_rope(stub_module_tree, monkeypatch):
    rope_calls = _make_v0251_env(stub_module_tree, monkeypatch)
    mod = _load_model_module("mimo_v2_flash.py")
    mod.MiMoV2Attention(
        hidden_size=16,
        num_heads=4,
        num_kv_heads=2,
        head_dim=4,
        rope_theta=500000.0,
        max_position_embeddings=8192,
        partial_rotary_factor=0.5,
    )
    assert rope_calls[0]["rope_parameters"] == {
        "rope_type": "default",
        "rope_theta": 500000.0,
        "partial_rotary_factor": 0.5,
    }
