# Copyright (c) 2026 Baidu, Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kunlun XPU adapter for vLLM V1 Mooncake PD disaggregation connector."""

from __future__ import annotations

import functools
import logging
from types import ModuleType
from typing import Any

from .layout import (
    adjust_kunlun_registered_kv_block_lens,
    validate_kunlun_kv_caches,
)

logger = logging.getLogger(__name__)


def patch_mooncake_connector(module: ModuleType) -> None:
    """Patch ``MooncakeConnectorWorker.register_kv_caches`` for Kunlun HND layout.

    Installed transparently via the Kunlun plugin import hook so standard
    ``--kv-transfer-config '{"kv_connector": "MooncakeConnector", ...}'``
    handles Kunlun hybrid-interleaved HND caches safely without overflowing
    or overwriting V blocks.
    """
    worker_cls = getattr(module, "MooncakeConnectorWorker", None)
    if worker_cls is None:
        return
    original = getattr(worker_cls, "register_kv_caches", None)
    if original is None or getattr(original, "_kunlun_mooncake_patched", False):
        return

    @functools.wraps(original)
    def _kunlun_register_kv_caches(self, kv_caches: dict[str, Any]):
        validate_kunlun_kv_caches(kv_caches)
        result = original(self, kv_caches)
        adjust_kunlun_registered_kv_block_lens(self, kv_caches)
        return result

    _kunlun_register_kv_caches._kunlun_mooncake_patched = True
    worker_cls.register_kv_caches = _kunlun_register_kv_caches
    logger.info(
        "[KunlunPlugin] patched MooncakeConnectorWorker.register_kv_caches "
        "for Kunlun HND KV-cache layouts"
    )


def _load_upstream_mooncake_connector():
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
        MooncakeConnector as UpstreamMooncakeConnector,
    )

    return UpstreamMooncakeConnector


try:
    _UpstreamMooncakeConnector = _load_upstream_mooncake_connector()
except ImportError:
    _UpstreamMooncakeConnector = object  # type: ignore[assignment,misc]


class KunlunMooncakeConnector(_UpstreamMooncakeConnector):  # type: ignore[valid-type,misc]
    """vLLM V1 Mooncake PD connector adapted for Kunlun HND KV caches."""

    def __init__(self, vllm_config, role, kv_cache_config=None):
        if _UpstreamMooncakeConnector is object:
            raise ImportError(
                "KunlunMooncakeConnector requires vLLM with "
                "vllm.distributed.kv_transfer.kv_connector.v1.mooncake."
            )
        super().__init__(vllm_config, role, kv_cache_config)

    def register_kv_caches(self, kv_caches: dict[str, Any]):
        validate_kunlun_kv_caches(kv_caches)
        result = super().register_kv_caches(kv_caches)
        if getattr(self, "connector_worker", None) is not None:
            adjust_kunlun_registered_kv_block_lens(self.connector_worker, kv_caches)
        return result


__all__ = [
    "KunlunMooncakeConnector",
    "patch_mooncake_connector",
]
