# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Torch-native replacements for the EAGLE/MTP Triton kernels on Kunlun XPU.

Kunlun XPU cannot JIT-compile Triton kernels through the CUDA driver path
(``RuntimeError: Triton Error [CUDA]: CUDA_ERROR_NOT_SUPPORTED`` at
``driver.active.utils.load_binary``). The speculative-decoding draft path
dispatches several such kernels, so MTP fails on the first request even
though the engine itself starts.

Every function here is a faithful, vectorised re-implementation of the
corresponding upstream kernel in ``vllm.v1.spec_decode.utils``. They trade
launch overhead for portability: correctness is preserved, performance is
lower than the fused Triton versions. This is the intended trade-off for
bringing MTP up on Kunlun XPU.

Triggering: imported from ``vllm_kunlun.__init__`` post-import hook once
``vllm.v1.spec_decode.utils`` is loaded. Idempotent under fork() and
re-import via the ``_kunlun_triton_free`` flag on the module.
"""

import logging

import torch
from vllm.v1.spec_decode import utils as _upstream

logger = logging.getLogger("vllm_kunlun")

PADDING_SLOT_ID = _upstream.PADDING_SLOT_ID


def eagle_step_update_slot_mapping_and_metadata(
    positions_1d: torch.Tensor,
    block_table_tensor: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int,
    max_model_len: int,
    out_clamped_positions: torch.Tensor,
    out_slot_mapping: torch.Tensor,
    input_batch_size: int | None = None,
) -> None:
    """Torch version of ``eagle_step_slot_mapping_metadata_kernel``.

    One program per request upstream; here the whole batch is vectorised.
    ``seq_lens`` is updated in place, matching the kernel's side effect.
    """
    batch_size = positions_1d.shape[0]
    if input_batch_size is None:
        input_batch_size = batch_size
    n_blocks_per_req = block_table_tensor.shape[1]

    new_position = positions_1d + 1
    exceeds_max = new_position >= max_model_len
    clamped_position = torch.where(exceeds_max, 0, new_position)

    block_number = clamped_position // block_size
    block_number = torch.clamp(block_number, max=n_blocks_per_req - 1)
    block_id = block_table_tensor.gather(1, block_number.long().unsqueeze(1)).squeeze(1)
    slot_id = block_id * block_size + (clamped_position % block_size)
    slot_id = torch.where(exceeds_max, PADDING_SLOT_ID, slot_id)

    new_seq_len = torch.where(exceeds_max, 1, seq_lens + 1)
    new_seq_len = torch.clamp(new_seq_len, max=max_model_len)

    out_clamped_positions.copy_(clamped_position)
    out_slot_mapping[:batch_size].copy_(slot_id)
    if input_batch_size > batch_size:
        out_slot_mapping[batch_size:input_batch_size].fill_(PADDING_SLOT_ID)
    seq_lens.copy_(new_seq_len)


def eagle_prepare_inputs_padded(
    cu_num_draft_tokens: torch.Tensor,
    valid_sampled_tokens_count: torch.Tensor,
    query_start_loc: torch.Tensor,
    token_indices_to_sample: torch.Tensor,
    num_rejected_tokens: torch.Tensor,
    num_reqs: int,
) -> None:
    """Torch version of ``eagle_prepare_inputs_padded_kernel``."""
    cu = cu_num_draft_tokens[:num_reqs]
    prev = torch.zeros_like(cu)
    prev[1:] = cu[:-1]
    num_draft_tokens = cu - prev

    valid_count = valid_sampled_tokens_count[:num_reqs]
    rejected = num_draft_tokens + 1 - valid_count
    rejected = torch.where(num_draft_tokens > 0, rejected, 0)

    q_last_tok_idx = query_start_loc[1 : num_reqs + 1] - 1
    token_indices_to_sample[:num_reqs].copy_(q_last_tok_idx - rejected)
    num_rejected_tokens[:num_reqs].copy_(rejected)


def eagle_prepare_next_token_padded(
    sampled_token_ids: torch.Tensor,
    discard_request_mask: torch.Tensor,
    backup_next_token_ids: torch.Tensor,
    next_token_ids: torch.Tensor,
    valid_sampled_tokens_count: torch.Tensor,
    vocab_size: int,
    num_reqs: int,
) -> None:
    """Torch version of ``eagle_prepare_next_token_padded_kernel``.

    Valid tokens are contiguous from position 0 and rejected ones are -1, so
    the last valid token is at ``valid_count - 1``.
    """
    tokens = sampled_token_ids[:num_reqs]
    is_valid = (tokens != -1) & (tokens < vocab_size)
    valid_count = is_valid.sum(dim=1)

    last_valid_index = (valid_count - 1).clamp(min=0)
    last_valid_token = tokens.gather(1, last_valid_index.long().unsqueeze(1)).squeeze(1)
    has_valid = valid_count > 0

    backup = backup_next_token_ids[:num_reqs]
    result = torch.where(has_valid, last_valid_token, backup)
    result = torch.where(discard_request_mask[:num_reqs], backup, result)
    counts = torch.where(discard_request_mask[:num_reqs], 0, valid_count)

    next_token_ids[:num_reqs].copy_(result)
    valid_sampled_tokens_count[:num_reqs].copy_(counts)


def _make_padded_inputs_launcher():
    """Mimic ``kernel[grid](...)`` for the proposer's direct kernel imports."""

    class _Launcher:
        def __getitem__(self, grid):
            def _run(
                cu_num_draft_tokens,
                valid_sampled_tokens_count,
                query_start_loc,
                token_indices_to_sample,
                num_rejected_tokens,
                num_reqs,
            ):
                return eagle_prepare_inputs_padded(
                    cu_num_draft_tokens,
                    valid_sampled_tokens_count,
                    query_start_loc,
                    token_indices_to_sample,
                    num_rejected_tokens,
                    num_reqs,
                )

            return _run

    return _Launcher()


def _make_next_token_launcher():
    class _Launcher:
        def __getitem__(self, grid):
            def _run(
                sampled_token_ids,
                discard_request_mask,
                backup_next_token_ids,
                next_token_ids,
                valid_sampled_tokens_count,
                vocab_size,
                num_sampled_tokens_per_req,
                num_reqs,
                stride_sampled_token_ids,
                BLOCK_SIZE_TOKENS,
            ):
                return eagle_prepare_next_token_padded(
                    sampled_token_ids,
                    discard_request_mask,
                    backup_next_token_ids,
                    next_token_ids,
                    valid_sampled_tokens_count,
                    vocab_size,
                    num_reqs,
                )

            return _run

    return _Launcher()


def _patch_proposer(proposer) -> None:
    """Rebind the kernel names the proposer imported by value."""
    proposer.eagle_step_update_slot_mapping_and_metadata = (
        eagle_step_update_slot_mapping_and_metadata
    )
    proposer.eagle_prepare_inputs_padded_kernel = _make_padded_inputs_launcher()
    proposer.eagle_prepare_next_token_padded_kernel = _make_next_token_launcher()


# Idempotent monkey-patch: safe under fork() and re-import.
if not getattr(_upstream, "_kunlun_triton_free", False):
    _upstream.eagle_step_update_slot_mapping_and_metadata = (
        eagle_step_update_slot_mapping_and_metadata
    )
    # ``llm_base_proposer`` imports the kernels by name at module load, so
    # rebinding only ``spec_decode.utils`` leaves the proposer holding the
    # original Triton objects. Rebind there too.
    import sys

    proposer = sys.modules.get("vllm.v1.spec_decode.llm_base_proposer")
    if proposer is not None:
        _patch_proposer(proposer)
    _upstream.eagle_prepare_inputs_padded = eagle_prepare_inputs_padded
    _upstream.eagle_prepare_next_token_padded = eagle_prepare_next_token_padded
    _upstream._kunlun_triton_free = True
    logger.info(
        "[KunlunPlugin] spec_decode.utils: Triton kernels replaced with "
        "torch-native implementations (slot mapping, padded next-token, "
        "padded inputs, copy/expand)"
    )
