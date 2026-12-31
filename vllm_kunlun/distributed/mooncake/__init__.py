# Copyright (c) 2026 Baidu, Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kunlun XPU Mooncake PD disaggregation integration for vLLM V1."""

from .layout import (
    adjust_kunlun_registered_kv_block_lens,
    is_kunlun_hybrid_interleaved_hnd,
    kunlun_half_block_bytes,
    validate_kunlun_kv_caches,
)


def __getattr__(name: str):
    if name in ("KunlunMooncakeConnector", "patch_mooncake_connector"):
        from . import connector

        return getattr(connector, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "KunlunMooncakeConnector",
    "adjust_kunlun_registered_kv_block_lens",
    "is_kunlun_hybrid_interleaved_hnd",
    "kunlun_half_block_bytes",
    "patch_mooncake_connector",
    "validate_kunlun_kv_caches",
]
