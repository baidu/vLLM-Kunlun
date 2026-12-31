"""Unit tests for ``KunlunCommunicator`` state management."""

import importlib.util
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_communicator_class(stub_module_tree):
    """Load ``KunlunCommunicator`` with isolated torch and vLLM stubs."""

    class FakeStream:
        def synchronize(self):
            pass

    class StubDeviceCommunicatorBase:
        def __init__(self, cpu_group, device, device_group, unique_name):
            self.cpu_group = cpu_group
            self.device = device
            self.device_group = device_group
            self.unique_name = unique_name
            self.available = True

        def all_reduce(self, input_):
            return input_

    class StubCudaCommunicator(StubDeviceCommunicatorBase):
        pass

    stub_module_tree(
        "torch",
        zeros=lambda *args, **kwargs: "zero_tensor",
        cuda=SimpleNamespace(
            device=lambda dev: nullcontext(),
            Stream=FakeStream,
        ),
    )
    stub_module_tree(
        "vllm.distributed.device_communicators.base_device_communicator",
        DeviceCommunicatorBase=StubDeviceCommunicatorBase,
    )
    stub_module_tree(
        "vllm.distributed.device_communicators.cuda_communicator",
        CudaCommunicator=StubCudaCommunicator,
    )

    path = REPO_ROOT / "vllm_kunlun" / "distributed" / "kunlun_communicator.py"
    spec = importlib.util.spec_from_file_location(
        "vllm_kunlun.distributed._kunlun_communicator_under_test", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.KunlunCommunicator


def _make_communicator(stub_module_tree):
    cls = _load_communicator_class(stub_module_tree)
    return cls(
        device="cuda:0",
        device_group="dev_group",
        cpu_group="cpu_group",
        unique_name="tp:0",
    )


def test_change_state_restores_on_normal_exit(stub_module_tree):
    """Normal exit restores both ``disabled`` and ``stream``."""
    comm = _make_communicator(stub_module_tree)
    orig_stream = comm.stream
    alt_stream = object()

    with comm.change_state(enable=False, stream=alt_stream):
        assert comm.disabled is True
        assert comm.stream is alt_stream

    assert comm.disabled is False
    assert comm.stream is orig_stream


def test_change_state_restores_on_exception(stub_module_tree):
    """An exception inside the context must not leak ``disabled`` or ``stream``."""
    comm = _make_communicator(stub_module_tree)
    orig_stream = comm.stream
    alt_stream = object()

    with (
        pytest.raises(RuntimeError, match="boom"),
        comm.change_state(enable=False, stream=alt_stream),
    ):
        assert comm.disabled is True
        assert comm.stream is alt_stream
        raise RuntimeError("boom")

    assert comm.disabled is False
    assert comm.stream is orig_stream


def test_change_state_defaults_enable_and_stream_to_none(stub_module_tree):
    """Callers may omit ``enable`` or ``stream`` and fall back to defaults."""
    comm = _make_communicator(stub_module_tree)
    orig_stream = comm.stream
    comm.disabled = True
    comm.available = True

    with comm.change_state():
        assert comm.disabled is False
        assert comm.stream is orig_stream

    assert comm.disabled is True
    assert comm.stream is orig_stream

    with comm.change_state(enable=False):
        assert comm.disabled is True
        assert comm.stream is orig_stream

    assert comm.disabled is True
    assert comm.stream is orig_stream
