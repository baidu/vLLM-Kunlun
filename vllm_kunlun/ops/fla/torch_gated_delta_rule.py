# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Torch-native gated-delta-rule recurrence for the spec-decode path.

Why this exists
---------------
``kunlun_ops.fused_recurrent_gated_delta_rule_fwdv2`` accepts
``num_accepted_tokens`` for speculative decoding, but its per-token state
writes are wrong in that mode. Measured against a reference recurrence
(validated to ~1e-3 against the same op with ``num_accepted_tokens=None``):

    num_accepted_tokens=1  every state column correct
    num_accepted_tokens=2  column 0 wrong (error ~2.4)
    num_accepted_tokens=3  column 0 wrong
    num_accepted_tokens=4  column 0 wrong

Column 0 receives the state after token ``accepted-1`` instead of after token
0. Since the next step reads its initial state from column ``accepted-1``, the
corruption feeds forward and generation degenerates after a few steps.

So this module reimplements the recurrence in plain torch and is used only when
``num_accepted_tokens`` is given. The non-spec path keeps calling the native op,
which is correct and much faster.

Semantics (matching the upstream Triton kernel):
- initial state for request ``r`` is ``h0[h0_indices[r, accepted-1]]``
- after token ``t`` of request ``r``, the state is stored in
  ``h0[h0_indices[r, t]]``
- conv/temporal orientation: the native call passes ``is_h0_transposed=True``,
  i.e. the state is ``[V, K]`` per head
"""

import torch


def _recurrence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    h0: torch.Tensor,
    h0_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    use_qk_l2norm_in_kernel: bool,
) -> torch.Tensor:
    """Run the recurrence over a packed batch and write per-token states.

    ``q``/``k`` are ``(1, T, Hk, D)``, ``v`` is ``(1, T, Hv, D)`` and ``g`` /
    ``beta`` are ``(1, T, Hv)``. ``h0`` is updated in place. Returns ``o`` with
    the shape of ``v``.
    """
    T = q.shape[1]
    Hk = k.shape[2]
    Hv = v.shape[2]
    rep = Hv // Hk

    qf = q[0].float()
    kf = k[0].float()
    vf = v[0].float()
    gf = g[0].float()
    bf = beta[0].float()
    if use_qk_l2norm_in_kernel:
        qf = torch.nn.functional.normalize(qf, dim=-1)
        kf = torch.nn.functional.normalize(kf, dim=-1)

    o = torch.zeros_like(vf)

    if cu_seqlens is None:
        bounds = [(0, T)]
    else:
        cs = cu_seqlens.tolist()
        bounds = [(cs[i], cs[i + 1]) for i in range(len(cs) - 1)]

    for r, (start, end) in enumerate(bounds):
        if end <= start:
            continue
        cols = h0_indices[r]
        if num_accepted_tokens is not None:
            accepted = int(num_accepted_tokens[r])
            src_col = int(cols[accepted - 1]) if accepted >= 1 else int(cols[0])
        else:
            src_col = int(cols[0])

        # [V, K] per head, matching is_h0_transposed=True.
        S = h0[src_col].float().clone()
        for t in range(end - start):
            gi = start + t
            kt = kf[gi].repeat_interleave(rep, dim=0)
            qt = qf[gi].repeat_interleave(rep, dim=0)
            vt = vf[gi]

            S = S * gf[gi].exp().view(Hv, 1, 1)
            mem = torch.einsum("hvk,hk->hv", S, kt)
            delta = (vt - mem) * bf[gi].view(Hv, 1)
            S = S + kt.unsqueeze(1) * delta.unsqueeze(2)
            o[gi] = torch.einsum("hvk,hk->hv", S, qt) * scale

            if t < cols.shape[0]:
                h0[int(cols[t])] = S.to(h0.dtype)

    return o.unsqueeze(0).to(v.dtype)


def fused_recurrent_gated_delta_rule_spec(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    ssm_state_indices: torch.Tensor | None,
    num_accepted_tokens: torch.Tensor,
    use_qk_l2norm_in_kernel: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Drop-in replacement for the native op's spec-decode branch."""
    if ssm_state_indices is None:
        raise ValueError("spec-decode recurrence requires ssm_state_indices")
    if beta is None:
        beta = torch.ones_like(q[..., 0])
    o = _recurrence(
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state,
        ssm_state_indices,
        num_accepted_tokens,
        cu_seqlens,
        use_qk_l2norm_in_kernel,
    )
    return o, initial_state
