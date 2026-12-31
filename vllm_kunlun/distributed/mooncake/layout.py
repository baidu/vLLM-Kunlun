# Copyright (c) 2026 Baidu, Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kunlun HND KV-cache layout helpers for vLLM V1 Mooncake PD disaggregation.

Kunlun attention backends declare a 5D HND logical KV-cache shape
``(2, num_blocks, num_kv_heads, block_size, head_size)`` where the leading
dimension separates K and V.  Depending on vLLM V1's allocator mode, the
backing memory uses one of two physical stride layouts:

1. **Layer-local**: K pool followed by V pool
   (``kv_stride >= num_blocks * half_block`` and ``block_stride == half_block``).
2. **Hybrid / unified interleaved**: K and V interleaved inside each physical
   page (``kv_stride == half_block`` and ``block_stride >= 2 * half_block``),
   optionally padded when shared with larger Mamba/GDN pages.

Upstream ``TransferTopology`` inspects only ``get_kv_cache_shape()[0] == 2``
and therefore computes ``kv_block_len = block_stride * elem_size`` (or
``block_len // 2`` for Mamba-hybrid models).  In hybrid-interleaved layouts
that overestimates the per-half payload bytes, causing K transfers to overwrite
V and V transfers on the final block to overflow past the registered storage
buffer (or misaligning V's offset on padded hybrid pages).

The helpers here detect Kunlun hybrid-interleaved 5D HND tensors and clamp
``kv_block_len`` to the exact single-half byte length ``half_block * elem_size``
while keeping ``block_len = block_stride * elem_size`` intact.  This preserves
exact block addressing for both homogeneous and heterogeneous TP and disables
unsafe cross-block coalescing automatically.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def _has_dense_inner_hnd_strides(cache: Any) -> bool:
    """Return whether dims ``(heads, block_size, head_size)`` are dense."""
    _, _, heads, block_size, head_size = cache.shape
    inner_shape = (heads, block_size, head_size)
    inner_strides = (block_size * head_size, head_size, 1)
    return all(
        size <= 1 or actual == expected
        for size, actual, expected in zip(
            inner_shape, cache.stride()[2:], inner_strides
        )
    )


def is_kunlun_hybrid_interleaved_hnd(cache: Any) -> bool:
    """Return True if ``cache`` is a Kunlun 5D hybrid-interleaved HND tensor."""
    if not hasattr(cache, "ndim") or cache.ndim != 5 or cache.shape[0] != 2:
        return False
    _, _, heads, block_size, head_size = cache.shape
    half_block = heads * block_size * head_size
    if half_block <= 0:
        return False
    if not _has_dense_inner_hnd_strides(cache):
        return False
    kv_stride, block_stride = cache.stride()[:2]
    return kv_stride == half_block and block_stride >= 2 * half_block


def kunlun_half_block_bytes(cache: Any) -> int:
    """Return the byte size of one K or V block for a 5D Kunlun HND cache."""
    if not hasattr(cache, "ndim") or cache.ndim != 5 or cache.shape[0] != 2:
        raise ValueError(
            "Expected a 5D Kunlun HND KV cache [2, blocks, heads, tokens, dim], "
            f"got shape={getattr(cache, 'shape', None)}"
        )
    _, _, heads, block_size, head_size = cache.shape
    return heads * block_size * head_size * cache.element_size()


def validate_kunlun_kv_caches(kv_caches: dict[str, Any]) -> None:
    """Fail fast if a 5D Kunlun HND KV cache has unsupported non-dense strides."""
    for layer_name, cache in kv_caches.items():
        if not hasattr(cache, "ndim") or cache.ndim != 5 or cache.shape[0] != 2:
            continue
        _, num_blocks, heads, block_size, head_size = cache.shape
        half_block = heads * block_size * head_size
        if half_block <= 0:
            raise ValueError(
                f"Layer {layer_name!r} has empty KV-cache dimensions: "
                f"{tuple(cache.shape)}"
            )
        if not _has_dense_inner_hnd_strides(cache):
            raise ValueError(
                f"Layer {layer_name!r} requires dense inner HND strides "
                f"(heads, block_size, head_size) for Mooncake KV transfer, "
                f"got shape={tuple(cache.shape)}, stride={cache.stride()}"
            )
        kv_stride, block_stride = cache.stride()[:2]
        is_layer_local = (
            block_stride == half_block and kv_stride >= num_blocks * half_block
        )
        is_hybrid_interleaved = (
            kv_stride == half_block and block_stride >= 2 * half_block
        )
        if not (is_layer_local or is_hybrid_interleaved):
            raise ValueError(
                f"Layer {layer_name!r} has unsupported Kunlun KV-cache strides "
                f"for Mooncake transfer: shape={tuple(cache.shape)}, "
                f"stride={cache.stride()}"
            )


def adjust_kunlun_registered_kv_block_lens(
    worker: Any, kv_caches: dict[str, Any]
) -> int:
    """Fix ``worker.kv_block_len_per_layer`` for Kunlun hybrid-interleaved caches.

    Returns the number of registered region entries updated.  The operation is
    idempotent and leaves layer-local, MLA, and Mamba registrations untouched.
    """
    registered_names = getattr(worker, "registered_layer_names", None)
    kv_block_lens = getattr(worker, "kv_block_len_per_layer", None)
    if not registered_names or not kv_block_lens:
        return 0

    updated = 0
    for idx, layer_name in enumerate(registered_names):
        raw_cache = kv_caches.get(layer_name)
        if raw_cache is None or not is_kunlun_hybrid_interleaved_hnd(raw_cache):
            continue
        half_bytes = kunlun_half_block_bytes(raw_cache)
        if kv_block_lens[idx] != half_bytes:
            kv_block_lens[idx] = half_bytes
            updated += 1

    if updated:
        logger.info(
            "Kunlun Mooncake PD: normalized kv_block_len for %d hybrid-interleaved "
            "HND region(s) to single-half payload bytes.",
            updated,
        )
    return updated
