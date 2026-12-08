# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused QKV split, Q/K RMSNorm and NeoX RoPE for Qwen3 MoE."""

import kunlun_ops
import torch
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.models.qwen3_moe import Qwen3MoeAttention
from vllm.utils.torch_utils import direct_register_custom_op

_split_norm_rope = kunlun_ops.split_norm_rope_neox


def _fused_qkv(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cache: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    qheads: int,
    kvheads: int,
    dim: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = qkv.shape[0]
    q = qkv.new_empty((rows, qheads, dim))
    k = qkv.new_empty((rows, kvheads, dim))
    v = qkv.new_empty((rows, kvheads, dim))
    status = _split_norm_rope(
        q,
        k,
        v,
        qkv.view(rows, qheads + 2 * kvheads, dim),
        cache,
        qw,
        kw,
        positions,
        rows,
        cache.shape[-2],
        qheads,
        kvheads,
        dim,
        dim,
        cache_align_to_gpu=False,
        eps=eps,
    )
    if isinstance(status, int) and status != 0:
        raise RuntimeError(f"split_norm_rope_neox returned {status}")
    return (
        q.view(rows, qheads * dim),
        k.view(rows, kvheads * dim),
        v.view(rows, kvheads * dim),
    )


def _fused_qkv_fake(qkv, positions, cache, qw, kw, qheads, kvheads, dim, eps):
    return (
        qkv.new_empty((qkv.shape[0], qheads * dim)),
        qkv.new_empty((qkv.shape[0], kvheads * dim)),
        qkv.new_empty((qkv.shape[0], kvheads * dim)),
    )


direct_register_custom_op(
    op_name="kunlun_qwen3_split_norm_rope",
    op_func=_fused_qkv,
    mutates_args=[],
    fake_impl=_fused_qkv_fake,
    dispatch_key="CUDA",
)


class KunlunQwen3MoeAttention(Qwen3MoeAttention):
    """Use the native fusion when the projection and RoPE layout are supported."""

    _kunlun_fused_qkv = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        weight = getattr(self.qkv_proj, "weight", None)
        rotary = self.rotary_emb
        self._use_fused_qkv = (
            isinstance(self.qkv_proj.quant_method, UnquantizedLinearMethod)
            and weight is not None
            and weight.dtype in (torch.float16, torch.bfloat16)
            and weight.ndim == 2
            and self.num_heads > 0
            and 0 < self.num_kv_heads <= 64
            and 0 < self.head_dim <= 256
            and self.head_dim % 2 == 0
            and weight.shape[0]
            == (self.num_heads + 2 * self.num_kv_heads) * self.head_dim
            and self.q_norm.weight.numel() == self.head_dim
            and self.k_norm.weight.numel() == self.head_dim
            and self.q_norm.weight.dtype == weight.dtype
            and self.k_norm.weight.dtype == weight.dtype
            and rotary.is_neox_style
            and rotary.rotary_dim == self.head_dim
            and self.q_norm.variance_epsilon == self.k_norm.variance_epsilon
            and not kwargs.get("dual_chunk_attention_config")
        )
        if self._use_fused_qkv and not hasattr(rotary, "_kunlun_folded_cache"):
            # The native non-MRoPE kernel consumes [2,1,L,D], not vLLM's
            # [L,D] concatenation of cos(D/2) and sin(D/2). Keep the source
            # cache unchanged because other layers may share this RoPE object.
            cos, sin = rotary.cos_sin_cache.chunk(2, dim=-1)
            rotary._kunlun_folded_cache = (
                torch.stack(
                    (torch.cat((cos, cos), dim=-1), torch.cat((sin, sin), dim=-1))
                )
                .unsqueeze(1)
                .contiguous()
            )

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        if not self._use_fused_qkv:
            return super().forward(positions, hidden_states)
        qkv, _ = self.qkv_proj(hidden_states)
        cache = self.rotary_emb._kunlun_folded_cache
        if cache.device != qkv.device or cache.dtype != qkv.dtype:
            cache = cache.to(device=qkv.device, dtype=qkv.dtype)
            self.rotary_emb._kunlun_folded_cache = cache
        q, k, v = torch.ops.vllm.kunlun_qwen3_split_norm_rope(
            qkv,
            positions,
            cache,
            self.q_norm.weight,
            self.k_norm.weight,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            self.q_norm.variance_epsilon,
        )
        attn_output = self.attn(q, k, v)
        output, _ = self.o_proj(attn_output)
        return output
