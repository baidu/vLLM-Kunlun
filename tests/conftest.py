"""Shared fixtures for the vllm_kunlun unit tests.

The suite checks Python logic and CPU tensor adaptation without a device or
vendor operator packages. Tests install upstream module and operator stubs
before loading the real override modules.

Fixtures provided here:

``sys_modules_guard``  Undo ``sys.modules`` edits made during a test.
``stub_module``        Create an empty module and register it.
``module_factory``     Create a module object without registering it.
``fake_torch``         Minimal torch stand-in installed as ``sys.modules``.
``weak_ref_env``       ``fake_torch`` plus everything ``register_weak_ref_tensor``
                       needs to succeed.
``envs_module``        ``vllm_kunlun/platforms/envs.py`` loaded standalone.
``logger``             Plain logger for the helpers that take one.
"""

import importlib.util
import logging
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from vllm_kunlun.registration import bootstrap

REPO_ROOT = Path(__file__).resolve().parent.parent


class FakeLibrary:
    """Record ``torch.library.Library`` calls instead of touching torch.

    Registering an operator for real is global process state that cannot be
    undone reliably, so the tests assert on what would have been registered.
    """

    def __init__(self, namespace: str, kind: str) -> None:
        self.namespace = namespace
        self.kind = kind
        self.defined: list[str] = []
        self.impls: list[tuple] = []

    def define(self, schema: str) -> None:
        self.defined.append(schema)

    def impl(self, name: str, func, dispatch_key: str) -> None:
        self.impls.append((name, func, dispatch_key))


class FakeDevice:
    """Stand-in for ``torch.device``; only ``index`` is ever read."""

    def __init__(self, index=None) -> None:
        self.index = index


@pytest.fixture(autouse=True)
def vllm_kunlun_logger_visible_to_caplog():
    """Undo vllm's logger configuration for the duration of a test.

    ``vllm.logger.init_logger`` sets ``propagate = False`` and pins a level on
    the loggers it configures, and merely collecting this suite is enough to
    import vllm. After that, records emitted under ``vllm_kunlun`` never reach
    the root handler ``caplog`` installs, and ``caplog.at_level(DEBUG)`` -- which
    only raises the *root* level -- cannot re-enable the debug records either.
    Both make ``caplog.text`` come back empty, which is why those assertions
    pass file by file and fail only when the whole suite runs in one process.
    """
    log = logging.getLogger("vllm_kunlun")
    saved = (log.propagate, log.level)
    log.propagate = True
    log.setLevel(logging.NOTSET)
    yield
    log.propagate, log.level = saved


@pytest.fixture
def sys_modules_guard():
    """Restore ``sys.modules`` after a test that installs stub modules.

    Only hand-built stubs are evicted on teardown, recognised by having neither
    ``__spec__`` nor ``__file__``. Dropping *every* entry that appeared during
    the test also evicts modules pytest imports lazily; because
    ``_pytest.fixtures`` and ``_pytest.python`` import each other, re-importing
    one of them mid-session yields a half-initialised module, and pytest then
    dies with ``INTERNALERROR ... cannot import name 'FixtureLookupError'`` the
    next time it has to render a failure.
    """
    saved = dict(sys.modules)
    yield sys.modules
    for name in set(sys.modules) - set(saved):
        module = sys.modules[name]
        if (
            getattr(module, "__spec__", None) is None
            and getattr(module, "__file__", None) is None
        ):
            del sys.modules[name]
    for name, module in saved.items():
        if sys.modules.get(name) is not module:
            sys.modules[name] = module


@pytest.fixture
def module_factory():
    """Return a factory for standalone module objects (not importable)."""

    def make(name: str = "fake_module", **attributes) -> ModuleType:
        module = ModuleType(name)
        for attribute, value in attributes.items():
            setattr(module, attribute, value)
        return module

    return make


@pytest.fixture
def stub_module(sys_modules_guard, module_factory):
    """Return a factory that also registers the module in ``sys.modules``."""

    def make(name: str, **attributes) -> ModuleType:
        module = module_factory(name, **attributes)
        sys.modules[name] = module
        return module

    return make


@pytest.fixture
def fake_torch(sys_modules_guard):
    """Install a minimal torch stub for the deferred ``import torch`` calls.

    ``created_libraries`` collects every ``torch.library.Library`` the code
    under test asked for, in creation order.
    """
    created: list[FakeLibrary] = []

    def make_library(namespace: str, kind: str) -> FakeLibrary:
        library = FakeLibrary(namespace, kind)
        created.append(library)
        return library

    torch = ModuleType("torch")
    torch.created_libraries = created
    torch.library = SimpleNamespace(Library=make_library)
    torch.ops = SimpleNamespace(
        xspeedgate_ops=SimpleNamespace(
            weak_ref_tensor=SimpleNamespace(default="xspeedgate_ops::weak_ref_tensor")
        )
    )
    torch.device = FakeDevice
    torch.cuda = SimpleNamespace(
        current_device=lambda: 0,
        mem_get_info=lambda index: (index, 1024),
    )
    torch.accelerator = SimpleNamespace()
    sys.modules["torch"] = torch
    return torch


@pytest.fixture
def weak_ref_env(fake_torch, stub_module, monkeypatch):
    """Set up a working environment for ``register_weak_ref_tensor``.

    ``monkeypatch`` also resets the module-level Library reference, so the
    idempotency guard starts from a clean state and is restored afterwards.
    """
    stub_module("xspeedgate_ops")
    monkeypatch.setattr(bootstrap, "version", lambda name: "1.5.1+87067b3.torch29")
    monkeypatch.setattr(bootstrap, "_WEAK_REF_TENSOR_LIBRARY", None)
    return fake_torch


@pytest.fixture
def envs_module():
    """Load ``platforms/envs.py`` directly from its path.

    ``vllm_kunlun.platforms.__init__`` imports the platform class, which needs
    torch and vllm.  ``envs.py`` has no intra-package imports, so loading the
    file on its own keeps these tests hardware-free.
    """
    path = REPO_ROOT / "vllm_kunlun" / "platforms" / "envs.py"
    spec = importlib.util.spec_from_file_location("vllm_kunlun_envs_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def logger():
    """Logger for helpers that take one; assert on records via ``caplog``."""
    return logging.getLogger("vllm_kunlun.tests")


@pytest.fixture
def native_ops(monkeypatch):
    """Replace device operators without registering global Torch schemas."""
    import torch

    operators = SimpleNamespace()
    monkeypatch.setattr(torch.ops, "xspeedgate_ops", operators)
    return operators


@pytest.fixture
def stub_module_tree(stub_module, monkeypatch):
    """Build importable module hierarchies and restore them after each test."""
    from vllm_kunlun.registration import import_hooks

    modules = {}
    # Keep installed import hooks from rebinding the test stubs.
    monkeypatch.setattr(import_hooks, "dispatch_hooks", lambda: None)

    def make(name, **attributes):
        parts = name.split(".")
        for index in range(1, len(parts) + 1):
            current = ".".join(parts[:index])
            if current not in modules:
                modules[current] = stub_module(current, __path__=[])
                if index > 1:
                    setattr(
                        modules[".".join(parts[: index - 1])],
                        parts[index - 1],
                        modules[current],
                    )
        for key, value in attributes.items():
            setattr(modules[name], key, value)
        return modules[name]

    return make


@pytest.fixture
def dmtp(stub_module_tree):
    class BaseSpeculator:
        @classmethod
        def _validate_config(cls, config):
            pass

    for name, attrs in {
        "kunlun_ops": {},
        "safetensors": {"safe_open": None},
        "vllm.compilation.backends": {"set_model_tag": nullcontext},
        "vllm.config": {"set_current_vllm_config": nullcontext},
        "vllm.config.compilation": {"CUDAGraphMode": SimpleNamespace(NONE=0)},
        "vllm.distributed": {"get_tp_group": None},
        "vllm.forward_context": {"set_forward_context": nullcontext},
        "vllm.logger": {"init_logger": logging.getLogger},
        "vllm.model_executor.model_loader.utils": {
            "process_weights_after_loading": None
        },
        "vllm.model_executor.models.qwen3_5_mtp": {
            "Qwen3_5MultiTokenPredictor": object
        },
        "vllm.utils.torch_utils": {"set_default_torch_dtype": nullcontext},
        "vllm.v1.worker.gpu.attn_utils": {
            "build_attn_metadata": None,
            "init_attn_backend": None,
        },
        "vllm.v1.worker.gpu.cudagraph_utils": {
            "AttentionState": lambda *args: args,
            "CudaGraphManager": object,
        },
        "vllm_kunlun.v1.worker.gpu.spec_decode.dflash2.speculator": {
            "DFlash2Speculator": BaseSpeculator
        },
    }.items():
        stub_module_tree(name, **attrs)
    path = REPO_ROOT / "vllm_kunlun/v1/worker/gpu/spec_decode/dmtp.py"
    spec = importlib.util.spec_from_file_location(
        "vllm_kunlun.v1.worker.gpu.spec_decode._dmtp_under_test", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def load_kunlun_override(stub_module_tree):
    """Load a real override against a stub upstream module."""

    def load(relative_path, upstream_name, **attributes):
        upstream = stub_module_tree(upstream_name, **attributes)
        path = REPO_ROOT / "vllm_kunlun" / relative_path
        name = "kunlun_ut_" + relative_path.replace("/", "_").replace(".py", "")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, upstream

    return load
