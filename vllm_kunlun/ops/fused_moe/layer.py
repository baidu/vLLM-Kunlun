"""
Kunlun optimized FusedMoE - replaces UnquantizedFusedMoEMethod
Uses monolithic mode to receive router_logits directly and call KunlunOps.fused_moe
"""

from functools import wraps

import kunlun_ops
import torch
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)


@CustomOp.register_oot(name="UnquantizedFusedMoEMethod")
class KunlunUnquantizedFusedMoEMethod(UnquantizedFusedMoEMethod):
    """
    Kunlun optimized UnquantizedFusedMoEMethod.

    Key design:
    - is_monolithic = True: FusedMoE calls apply_monolithic(layer, x, router_logits)
      instead of routing first and then calling apply(layer, x, topk_weights, topk_ids).
    - This passes router_logits directly to KunlunOps.fused_moe, which handles
      routing internally with device-optimized kernels.
    """

    def __init__(self, moe):
        super().__init__(moe)
        from vllm_kunlun.ops._kunlun_ops import KunlunOps

        self._kunlun_ops = KunlunOps

    @property
    def is_monolithic(self) -> bool:
        return True

    def _select_monolithic(self):
        """Override parent: parent's __init__ assigns
        ``self.apply_monolithic = self._select_monolithic()`` which would
        otherwise shadow the class-level ``apply_monolithic`` defined below
        with ``forward_monolithic_cuda``. Return the class method instead."""
        return KunlunUnquantizedFusedMoEMethod.apply_monolithic.__get__(self)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Skip _setup_kernel() since Kunlun does not need Triton kernels."""
        FusedMoEMethodBase.process_weights_after_loading(self, layer)

    def apply_monolithic(
        self,
        layer,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Monolithic mode entry point.
        When is_monolithic=True, FusedMoE.forward_impl calls this method
        directly with (layer, hidden_states, router_logits), bypassing
        the default routing logic.
        """
        ops = self._kunlun_ops

        if self.moe.use_ep:
            return ops.fused_moe_ep(
                x,
                layer.w13_weight,
                layer.w2_weight,
                router_logits,
                self.moe.ep_rank,
                self.moe.experts_per_token,
                renormalize=layer.renormalize,
                inplace=True,
                use_grouped_topk=layer.use_grouped_topk,
                num_expert_group=layer.num_expert_group,
                topk_group=layer.topk_group,
            )
        else:
            return ops.fused_moe(
                x,
                layer.w13_weight,
                layer.w2_weight,
                router_logits,
                self.moe.ep_rank,
                self.moe.experts_per_token,
                renormalize=layer.renormalize,
                inplace=True,
                use_grouped_topk=layer.use_grouped_topk,
                num_expert_group=layer.num_expert_group,
                topk_group=layer.topk_group,
                scoring_func=layer.scoring_func,
                e_score_correction_bias=layer.e_score_correction_bias,
                w1_bias=getattr(layer, "w13_bias", None),
                w2_bias=getattr(layer, "w2_bias", None),
            )


def _native_state(runner):
    """Prepare fixed inference weights after checkpoint loading, only once."""
    config = runner.moe_config
    layer = runner.routed_experts
    gate = runner.gate
    supported = (
        config.tp_size == 2
        and config.dp_size == 1
        and config.pcp_size == 1
        and not config.use_ep
        and not config.is_sequence_parallel
        and not config.is_lora_enabled
        and not runner.enable_dbo
        and runner.shared_experts is None
        and runner.shared_expert_gate is None
        and gate is not None
        and gate.bias is None
        and runner.routed_input_transform is None
        and runner.routed_output_transform is None
        and runner.routed_scaling_factor == 1.0
        and isinstance(layer.quant_method, KunlunUnquantizedFusedMoEMethod)
        and not layer.use_grouped_topk
        and layer.scoring_func == "softmax"
        and layer.renormalize
        and config.experts_per_token == 8
        and layer.e_score_correction_bias is None
        and all(getattr(layer, name, None) is None for name in ("w13_bias", "w2_bias"))
        and tuple(gate.weight.shape) == (128, 2048)
        and tuple(layer.w13_weight.shape) == (128, 768, 2048)
        and tuple(layer.w2_weight.shape) == (128, 2048, 384)
        and all(
            weight.dtype == torch.float16 and weight.is_contiguous()
            for weight in (layer.w13_weight, layer.w2_weight)
        )
    )
    if not supported:
        return None
    return (
        gate.weight.detach().float().contiguous(),
        layer.w13_weight,
        layer.w2_weight,
        kunlun_ops.moe_ffn_block,
    )


def patch_moe_runner(module) -> None:
    """Keep upstream model code intact and adapt its opaque MoE entry point."""
    from torch._library.fake_class_registry import FakeScriptObject
    from vllm.config import get_current_vllm_config
    from vllm.forward_context import get_forward_context, is_forward_context_available

    runner_cls = module.MoERunner
    if getattr(runner_cls, "_kunlun_native_prefill", False):
        return
    original_init = runner_cls.__init__
    original_forward = runner_cls._forward_impl

    def _has_prefill_tokens() -> bool:
        """Resolve the batch kind once per forward without reading device tensors."""
        if not is_forward_context_available():
            return False
        context = get_forward_context()
        cached = getattr(context, "_kunlun_has_prefill", None)
        if cached is not None:
            return cached
        metadata = context.attn_metadata
        if isinstance(metadata, dict):
            metadata = next(iter(metadata.values()), None)
        # List metadata belongs to speculative/DBO paths, not this fast path.
        prefills = getattr(metadata, "num_prefills", None)
        result = isinstance(prefills, int) and prefills > 0
        context._kunlun_has_prefill = result
        return result

    @wraps(original_init)
    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        config = get_current_vllm_config().model_config.hf_text_config
        self._kunlun_qwen3_moe = (
            config.model_type == "qwen3_moe" and config.hidden_act == "silu"
        )

    @wraps(original_forward)
    def forward(
        self, hidden_states, router_logits, shared_experts_input, input_ids=None
    ):
        if (
            self._kunlun_qwen3_moe
            and shared_experts_input is None
            and _has_prefill_tokens()
        ):
            if not hasattr(self, "_kunlun_native_state"):
                self._kunlun_native_state = _native_state(self)
            state = self._kunlun_native_state
            if (
                state is not None
                and hidden_states.dtype == torch.float16
                and hidden_states.ndim == 2
                and hidden_states.shape[1] == 2048
                and hidden_states.is_contiguous()
            ):
                gate, w1, w2, operation = state
                output = torch.empty_like(hidden_states)
                status = operation(
                    output,
                    hidden_states,
                    128,
                    8,
                    gate,
                    w1,
                    w2,
                    renormalize=True,
                    use_grouped_topk=False,
                    scoring_func="softmax",
                )
                if isinstance(status, int) and status != 0:
                    raise RuntimeError(f"moe_ffn_block returned {status}")
                return output
        return original_forward(
            self, hidden_states, router_logits, shared_experts_input, input_ids
        )

    # Upstream resolves strings through an import on every layer invocation.
    # Retain opaque/fake layer-name support without importing in the hot path.
    @torch.compiler.assume_constant_result
    def resolve_layer_name(layer_name):
        if type(layer_name) is str:
            return layer_name
        if isinstance(layer_name, module.LayerName):
            return layer_name.value
        if isinstance(layer_name, FakeScriptObject):
            return layer_name.real_obj.value
        return layer_name

    module._resolve_layer_name = resolve_layer_name
    runner_cls.__init__ = initialize
    runner_cls._forward_impl = forward
    runner_cls._kunlun_native_prefill = True
