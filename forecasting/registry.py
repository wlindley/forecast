from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
import importlib
import pkgutil
from types import ModuleType
from typing import TypeVar

from forecasting.base import (
    CodecLookup,
    DirectForecasterRegistration,
    Forecaster,
    ForecasterCodec,
    ForecasterFactory,
    ForecasterRegistration,
    TrainableForecaster,
    TrainableForecasterFactory,
    TrainableForecasterRegistration,
)
from forecasting.models import ForecasterSpec

_TModel = TypeVar("_TModel", Forecaster, TrainableForecaster)
_BUILTIN_PACKAGES: tuple[str, ...] = ("forecasting.baselines", "forecasting.trainable")


def _register_entry(
    specs: dict[str, ForecasterSpec], factories: dict[str, Callable[[Mapping[str, object]], _TModel]],
    spec: ForecasterSpec, factory: Callable[[Mapping[str, object]], _TModel], kind: str,
) -> None:
    if not isinstance(spec, ForecasterSpec):
        raise TypeError(f"spec must be ForecasterSpec, got {type(spec).__name__}")
    if spec.name in specs:
        raise ValueError(f"Duplicate {kind} registration: {spec.name!r}")
    specs[spec.name] = spec
    factories[spec.name] = factory


def _create_entry(
    factories: dict[str, Callable[[Mapping[str, object]], _TModel]], name: str,
    params: Mapping[str, object] | None, expected: type[object],
) -> _TModel:
    if name not in factories:
        raise KeyError(name)
    instance = factories[name](params or {})
    if not isinstance(instance, expected):
        raise TypeError(f"Factory for {name!r} returned {type(instance).__name__}, expected {expected.__name__}")
    if instance.spec.name != name:
        raise ValueError(f"Factory for {name!r} returned mismatched spec.name={instance.spec.name!r}")
    return instance


class ForecasterRegistry(CodecLookup):

    def __init__(self) -> None:
        self._specs: dict[str, ForecasterSpec] = {}
        self._factories: dict[str, ForecasterFactory] = {}
        self._trainable_specs: dict[str, ForecasterSpec] = {}
        self._trainable_factories: dict[str, TrainableForecasterFactory] = {}
        self._codecs: dict[tuple[str, str], ForecasterCodec] = {}

    def register(self, spec: ForecasterSpec, factory: ForecasterFactory) -> None:
        _register_entry(self._specs, self._factories, spec, factory, "forecaster")

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._specs)

    @property
    def specs(self) -> tuple[ForecasterSpec, ...]:
        return tuple(self._specs.values())

    def get_spec(self, name: str) -> ForecasterSpec:
        return self._specs[name]

    def create(self, name: str, params: Mapping[str, object] | None = None) -> Forecaster:
        return _create_entry(self._factories, name, params, Forecaster)

    def register_trainable(self, spec: ForecasterSpec, factory: TrainableForecasterFactory) -> None:
        _register_entry(self._trainable_specs, self._trainable_factories, spec, factory, "trainable forecaster")

    @property
    def trainable_names(self) -> tuple[str, ...]:
        return tuple(self._trainable_specs)

    @property
    def trainable_specs(self) -> tuple[ForecasterSpec, ...]:
        return tuple(self._trainable_specs.values())

    def get_trainable_spec(self, name: str) -> ForecasterSpec:
        return self._trainable_specs[name]

    def create_trainable(self, name: str, params: Mapping[str, object] | None = None) -> TrainableForecaster:
        return _create_entry(self._trainable_factories, name, params, TrainableForecaster)

    def register_codec(self, codec: ForecasterCodec) -> None:
        if not isinstance(codec, ForecasterCodec):
            raise TypeError(f"codec must implement ForecasterCodec, got {type(codec).__name__}")
        key = (codec.model_name, codec.model_version)
        if key in self._codecs:
            raise ValueError(f"Duplicate codec registration: {key!r}")
        self._codecs[key] = codec

    @property
    def codec_keys(self) -> tuple[tuple[str, str], ...]:
        return tuple(self._codecs)

    def get_codec(self, model_name: str, model_version: str) -> ForecasterCodec:
        return self._codecs[(model_name, model_version)]


def _extract_module_registrations(module: ModuleType) -> tuple[ForecasterRegistration, ...]:
    has_single = hasattr(module, "REGISTRATION")
    has_multi = hasattr(module, "REGISTRATIONS")
    if has_single and has_multi:
        raise ValueError(f"Module {module.__name__!r} defines both REGISTRATION and REGISTRATIONS")
    if not has_single and not has_multi:
        raise ValueError(f"Module {module.__name__!r} must define REGISTRATION or REGISTRATIONS")
    raw: object = getattr(module, "REGISTRATIONS") if has_multi else (getattr(module, "REGISTRATION"),)
    if not isinstance(raw, tuple) or not raw:
        raise TypeError(f"{module.__name__}.REGISTRATIONS must be a non-empty tuple of ForecasterRegistration")
    result: list[ForecasterRegistration] = []
    for item in raw:
        if not isinstance(item, (DirectForecasterRegistration, TrainableForecasterRegistration)):
            raise TypeError(
                f"{module.__name__} registration must be DirectForecasterRegistration or "
                f"TrainableForecasterRegistration, got {type(item).__name__}"
            )
        result.append(item)
    return tuple(result)


def _discover_package_modules(package: ModuleType) -> list[tuple[str, str]]:
    pkg_path = getattr(package, "__path__", None)
    if pkg_path is None:
        raise TypeError(f"package must be a Python package with __path__, got {package!r}")
    out: list[tuple[str, str]] = []
    for modinfo in sorted(pkgutil.iter_modules(pkg_path, prefix=f"{package.__name__}."), key=lambda info: info.name):
        leaf = modinfo.name.rsplit(".", 1)[-1]
        if not leaf.startswith("_"):
            out.append((leaf, modinfo.name))
    return out


def discover_registrations(package: ModuleType) -> tuple[ForecasterRegistration, ...]:
    discovered: list[ForecasterRegistration] = []
    for _, mod_name in _discover_package_modules(package):
        module = importlib.import_module(mod_name)
        discovered.extend(_extract_module_registrations(module))
    return tuple(discovered)


def _apply_registration(registry: ForecasterRegistry, registration: ForecasterRegistration) -> None:
    if isinstance(registration, DirectForecasterRegistration):
        registry.register(registration.spec, registration.factory)
    else:
        registry.register_trainable(registration.spec, registration.factory)
    for codec in registration.codecs:
        registry.register_codec(codec)


def _register_module(registry: ForecasterRegistry, mod_name: str) -> None:
    for registration in _extract_module_registrations(importlib.import_module(mod_name)):
        _apply_registration(registry, registration)


def _load_selective(registry: ForecasterRegistry, packages: list[ModuleType], needed: set[str]) -> None:
    if not needed:
        return
    loaded: set[str] = set()
    all_mods: list[tuple[str, str]] = [pair for pkg in packages for pair in _discover_package_modules(pkg)]
    for leaf, mod_name in all_mods:
        if leaf in needed:
            _register_module(registry, mod_name)
            loaded.add(mod_name)
    registered = set(registry.names) | set(registry.trainable_names)
    if needed.issubset(registered):
        return
    for _, mod_name in all_mods:
        if mod_name not in loaded:
            _register_module(registry, mod_name)


def default_registry(model_names: Collection[str] | None = None) -> ForecasterRegistry:
    registry = ForecasterRegistry()
    packages = [importlib.import_module(name) for name in _BUILTIN_PACKAGES]
    if model_names is not None:
        _load_selective(registry, packages, set(model_names))
        return registry
    for package in packages:
        for registration in discover_registrations(package):
            _apply_registration(registry, registration)
    return registry
