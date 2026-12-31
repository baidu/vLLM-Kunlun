"""Hardware-free unit tests for Kunlun Mooncake V1 PD disaggregation support."""

from types import SimpleNamespace

import pytest

from vllm_kunlun.distributed.mooncake.connector import patch_mooncake_connector
from vllm_kunlun.distributed.mooncake.layout import (
    adjust_kunlun_registered_kv_block_lens,
    is_kunlun_hybrid_interleaved_hnd,
    kunlun_half_block_bytes,
    validate_kunlun_kv_caches,
)
from vllm_kunlun.registration import bootstrap, compat_patches


class FakeTensor:
    """Minimal stride/shape descriptor avoiding a hard torch dependency."""

    def __init__(self, shape, strides, elem_size=2, base_offset=0):
        self.shape = tuple(shape)
        self._strides = tuple(strides)
        self._elem_size = elem_size
        self._base_offset = base_offset
        self.ndim = len(self.shape)

    def stride(self, dim=None):
        if dim is None:
            return self._strides
        return self._strides[dim]

    def element_size(self):
        return self._elem_size

    def data_ptr(self):
        return self._base_offset

    def __getitem__(self, idx):
        return FakeTensor(
            self.shape[1:],
            self._strides[1:],
            elem_size=self._elem_size,
            base_offset=self._base_offset + idx * self._strides[0] * self._elem_size,
        )


def _layer_local_hnd(num_blocks=4, heads=2, block_size=16, head_size=64, elem_size=2):
    half = heads * block_size * head_size
    strides = (num_blocks * half, half, block_size * head_size, head_size, 1)
    return FakeTensor((2, num_blocks, heads, block_size, head_size), strides, elem_size)


def _hybrid_interleaved_hnd(
    num_blocks=4, heads=2, block_size=16, head_size=64, elem_size=2, pad_elems=0
):
    half = heads * block_size * head_size
    block_stride = 2 * half + pad_elems
    strides = (half, block_stride, block_size * head_size, head_size, 1)
    return FakeTensor((2, num_blocks, heads, block_size, head_size), strides, elem_size)


def test_detects_hybrid_interleaved_and_padded_hnd():
    layer_local = _layer_local_hnd()
    hybrid = _hybrid_interleaved_hnd()
    padded_hybrid = _hybrid_interleaved_hnd(pad_elems=4096)
    mla_3d = FakeTensor((4, 64, 576), (64 * 576, 576, 1), elem_size=2)
    non_dense = FakeTensor((2, 4, 2, 16, 64), (2048, 4096, 1024, 128, 1), elem_size=2)

    assert not is_kunlun_hybrid_interleaved_hnd(layer_local)
    assert is_kunlun_hybrid_interleaved_hnd(hybrid)
    assert is_kunlun_hybrid_interleaved_hnd(padded_hybrid)
    assert not is_kunlun_hybrid_interleaved_hnd(mla_3d)
    assert not is_kunlun_hybrid_interleaved_hnd(non_dense)
    assert kunlun_half_block_bytes(hybrid) == 2 * 16 * 64 * 2


def test_validate_kunlun_kv_caches_accepts_valid_and_rejects_bad_strides():
    valid = {
        "layers.0.attn": _layer_local_hnd(),
        "layers.1.attn": _hybrid_interleaved_hnd(),
        "layers.2.attn": _hybrid_interleaved_hnd(pad_elems=2048),
        "layers.3.mla": FakeTensor((4, 64, 576), (64 * 576, 576, 1), elem_size=2),
        "layers.4.mamba": (
            FakeTensor((4, 3, 128), (384, 128, 1), elem_size=2),
            FakeTensor((4, 8, 16, 16), (2048, 256, 16, 1), elem_size=2),
        ),
    }
    validate_kunlun_kv_caches(valid)

    bad_inner = {
        "layers.0.attn": FakeTensor(
            (2, 4, 2, 16, 64), (2048, 4096, 1024, 128, 1), elem_size=2
        )
    }
    with pytest.raises(ValueError, match="dense inner HND strides"):
        validate_kunlun_kv_caches(bad_inner)

    bad_outer = {
        "layers.0.attn": FakeTensor(
            (2, 4, 2, 16, 64), (1024, 4096, 1024, 64, 1), elem_size=2
        )
    }
    with pytest.raises(ValueError, match="unsupported Kunlun KV-cache strides"):
        validate_kunlun_kv_caches(bad_outer)


def test_adjust_kv_block_lens_fixes_hybrid_interleaved_and_is_idempotent():
    layer_local = _layer_local_hnd()
    hybrid = _hybrid_interleaved_hnd()
    padded_hybrid = _hybrid_interleaved_hnd(pad_elems=4096)
    mla = FakeTensor((4, 64, 576), (64 * 576, 576, 1), elem_size=2)
    mamba = (FakeTensor((4, 3, 128), (384, 128, 1), elem_size=2), object())

    kv_caches = {
        "layers.0.local": layer_local,
        "layers.1.hybrid": hybrid,
        "layers.2.padded_mamba_attn": padded_hybrid,
        "layers.3.mla": mla,
        "layers.4.mamba": mamba,
    }
    # Reproduce upstream MooncakeConnectorWorker.register_kv_caches outputs:
    # - local (split K/V): block_len=4096, kv_block_len=4096
    # - hybrid (split K/V): block_len=8192, kv_block_len=8192 (BUG: double!)
    # - padded hybrid (mamba blocks-first): block_len=16384, kv_block_len=8192 (BUG!)
    # - mla: 73728, mamba: 768
    worker = SimpleNamespace(
        registered_layer_names=[
            "layers.0.local",
            "layers.0.local",
            "layers.1.hybrid",
            "layers.1.hybrid",
            "layers.2.padded_mamba_attn",
            "layers.3.mla",
            "layers.4.mamba",
        ],
        block_len_per_layer=[4096, 4096, 8192, 8192, 16384, 73728, 768],
        kv_block_len_per_layer=[4096, 4096, 8192, 8192, 8192, 73728, 768],
    )

    updated = adjust_kunlun_registered_kv_block_lens(worker, kv_caches)

    assert updated == 3
    assert worker.block_len_per_layer == [4096, 4096, 8192, 8192, 16384, 73728, 768]
    assert worker.kv_block_len_per_layer == [4096, 4096, 4096, 4096, 4096, 73728, 768]
    # Idempotency check
    assert adjust_kunlun_registered_kv_block_lens(worker, kv_caches) == 0


@pytest.mark.parametrize("pad_elems", [0, 512])
def test_patched_worker_prevents_hybrid_interleaved_overwrite_and_overflow(
    module_factory, pad_elems
):
    """End-to-end byte-level check on hybrid-interleaved (and padded) HND pages."""
    num_blocks, heads, block_size, head_size, elem_size = 4, 2, 16, 64, 2
    half_elems = heads * block_size * head_size
    half_bytes = half_elems * elem_size
    block_stride_bytes = (2 * half_elems + pad_elems) * elem_size

    class FakeMooncakeWorker:
        def register_kv_caches(self, kv_caches):
            self.kv_caches_base_addr = []
            self.block_len_per_layer = []
            self.kv_block_len_per_layer = []
            self.registered_layer_names = []
            for layer_name, cache in kv_caches.items():
                for half_idx in (0, 1):
                    region = cache[half_idx]
                    block_len = region.stride(0) * region.element_size()
                    self.kv_caches_base_addr.append(region.data_ptr())
                    self.block_len_per_layer.append(block_len)
                    self.kv_block_len_per_layer.append(block_len)
                    self.registered_layer_names.append(layer_name)

    mod = module_factory("fake_mooncake", MooncakeConnectorWorker=FakeMooncakeWorker)
    patch_mooncake_connector(mod)

    src_desc = _hybrid_interleaved_hnd(
        num_blocks, heads, block_size, head_size, elem_size, pad_elems=pad_elems
    )
    dst_desc = _hybrid_interleaved_hnd(
        num_blocks, heads, block_size, head_size, elem_size, pad_elems=pad_elems
    )

    prefill_worker = mod.MooncakeConnectorWorker()
    decode_worker = mod.MooncakeConnectorWorker()
    prefill_worker.register_kv_caches({"layers.0.attn": src_desc})
    decode_worker.register_kv_caches({"layers.0.attn": dst_desc})

    assert prefill_worker.block_len_per_layer == [
        block_stride_bytes,
        block_stride_bytes,
    ]
    assert prefill_worker.kv_block_len_per_layer == [half_bytes, half_bytes]

    # Allocate exact backing buffers and verify every block K/V transfers cleanly.
    total_bytes = num_blocks * block_stride_bytes
    src_buf = bytearray(total_bytes)
    dst_buf = bytearray(total_bytes)
    for bid in range(num_blocks):
        k_off = bid * block_stride_bytes
        v_off = k_off + half_bytes
        src_buf[k_off : k_off + half_bytes] = bytes([(bid * 2 + 1) % 251]) * half_bytes
        src_buf[v_off : v_off + half_bytes] = bytes([(bid * 2 + 2) % 251]) * half_bytes

    for region_idx in range(len(prefill_worker.registered_layer_names)):
        base = prefill_worker.kv_caches_base_addr[region_idx]
        stride_b = prefill_worker.block_len_per_layer[region_idx]
        copy_len = prefill_worker.kv_block_len_per_layer[region_idx]
        for bid in range(num_blocks):
            start = base + bid * stride_b
            end = start + copy_len
            assert end <= total_bytes
            dst_buf[start:end] = src_buf[start:end]

    assert dst_buf == src_buf


def test_compat_patch_hooks_and_factory_registration(module_factory):
    class DummyWorker:
        def register_kv_caches(self, kv_caches):
            pass

    mooncake_mod = module_factory(
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector",
        MooncakeConnectorWorker=DummyWorker,
    )
    assert not compat_patches._mooncake_connector_applied(mooncake_mod)
    compat_patches._apply_mooncake_connector_patch(mooncake_mod)
    assert compat_patches._mooncake_connector_applied(mooncake_mod)
    patched_fn = mooncake_mod.MooncakeConnectorWorker.register_kv_caches
    # Second call is a no-op
    compat_patches._apply_mooncake_connector_patch(mooncake_mod)
    assert mooncake_mod.MooncakeConnectorWorker.register_kv_caches is patched_fn

    class DummyFactory:
        _registry = {}

        @classmethod
        def register_connector(cls, name, module_path, class_name):
            cls._registry[name] = (module_path, class_name)

    factory_mod = module_factory(
        "vllm.distributed.kv_transfer.kv_connector.factory",
        KVConnectorFactory=DummyFactory,
    )
    assert not compat_patches._kunlun_mooncake_factory_applied(factory_mod)
    compat_patches._apply_kunlun_mooncake_factory_patch(factory_mod)
    assert compat_patches._kunlun_mooncake_factory_applied(factory_mod)
    assert DummyFactory._registry["KunlunMooncakeConnector"] == (
        "vllm_kunlun.distributed.mooncake.connector",
        "KunlunMooncakeConnector",
    )

    hook_targets = {target for target, _, _ in compat_patches.DEFAULT_HOOKS}
    assert (
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector"
        in hook_targets
    )
    assert "vllm.distributed.kv_transfer.kv_connector.factory" in hook_targets


def test_bootstrap_patches_current_device_index(fake_torch, logger):
    fake_torch.cuda.current_device = lambda: 5

    bootstrap.patch_memory_info(logger)

    assert (
        fake_torch.accelerator.current_device_index
        is bootstrap._kunlun_current_device_index
    )
    assert fake_torch.accelerator.current_device_index() == 5
