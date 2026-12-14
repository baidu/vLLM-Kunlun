# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native MTP prefix-cache group selection at scheduler initialization."""

from types import SimpleNamespace

import pytest

from vllm_kunlun.registration import compat_patches


@pytest.mark.parametrize(
    "prefix,has_mamba,marked,expected",
    [
        pytest.param(True, True, set(), {1, 2}, id="skip-mamba-snapshot"),
        pytest.param(True, True, {2}, {2}, id="preserve-explicit-groups"),
        pytest.param(False, True, set(), set(), id="prefix-caching-disabled"),
        pytest.param(True, False, set(), set(), id="attention-only"),
    ],
)
def test_native_mtp_eagle_groups(
    module_factory, stub_module, prefix, has_mamba, marked, expected
):
    class MambaSpec:
        pass

    class Scheduler:
        def __init__(self, vllm_config, kv_cache_config):
            # Capture what vLLM sees when it constructs the cache manager.
            self.eagle_group_ids = {
                i
                for i, group in enumerate(kv_cache_config.kv_cache_groups)
                if group.is_eagle_group
            }
            self.spec = vars(vllm_config.speculative_config).copy()

    stub_module("vllm.v1.kv_cache_interface", MambaSpec=MambaSpec)
    module = module_factory(Scheduler=Scheduler)
    compat_patches._apply_scheduler_prefix_cache_patch(module)

    specs = [MambaSpec() if has_mamba else object(), object(), object()]
    groups = [
        SimpleNamespace(kv_cache_spec=spec, is_eagle_group=i in marked)
        for i, spec in enumerate(specs)
    ]
    kv_config = SimpleNamespace(kv_cache_groups=groups, has_mamba_layers=has_mamba)
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(method="mtp", num_speculative_tokens=3),
        cache_config=SimpleNamespace(enable_prefix_caching=prefix),
    )
    scheduler = module.Scheduler(config, kv_cache_config=kv_config)

    assert scheduler.eagle_group_ids == expected
    assert scheduler.spec == {"method": "mtp", "num_speculative_tokens": 3}
