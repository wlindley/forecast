from __future__ import annotations

from collections.abc import Callable, Mapping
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
_BUILTIN_PACKAGES: tuple[str, ...] = ("forecasting.baselines",)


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
        self._availability: dict[str, Callable[[], bool] | None] = {}
        self._trainable_specs: dict[str, ForecasterSpec] = {}
        self._trainable_factories: dict[str, TrainableForecasterFactory] = {}
        self._trainable_availability: dict[str, Callable[[], bool] | None] = {}
        self._codecs: dict[tuple[str, str], ForecasterCodec] = {}

    def register(
        self,
        spec: ForecasterSpec,
        factory: ForecasterFactory,
        *,
        availability_check: Callable[[], bool] | None = None,
    ) -> None:
        if availability_check is not None and not callable(availability_check):
            raise TypeError(f"availability_check must be callable or None, got {type(availability_check).__name__}")
        _register_entry(self._specs, self._factories, spec, factory, "forecaster")
        self._availability[spec.name] = availability_check

    def is_available(self, name: str) -> bool:
        if name not in self._specs:
            raise KeyError(name)
        check = self._availability.get(name)
        return True if check is None else bool(check())

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._specs)

    @property
    def available_names(self) -> tuple[str, ...]:
        return tuple(name for name in self._specs if self.is_available(name))

    @property
    def specs(self) -> tuple[ForecasterSpec, ...]:
        return tuple(self._specs.values())

    @property
    def available_specs(self) -> tuple[ForecasterSpec, ...]:
        return tuple(spec for name, spec in self._specs.items() if self.is_available(name))

    def get_spec(self, name: str) -> ForecasterSpec:
        return self._specs[name]

    def create(self, name: str, params: Mapping[str, object] | None = None) -> Forecaster:
        return _create_entry(self._factories, name, params, Forecaster)

    def register_trainable(
        self,
        spec: ForecasterSpec,
        factory: TrainableForecasterFactory,
        *,
        availability_check: Callable[[], bool] | None = None,
    ) -> None:
        if availability_check is not None and not callable(availability_check):
            raise TypeError(f"availability_check must be callable or None, got {type(availability_check).__name__}")
        _register_entry(self._trainable_specs, self._trainable_factories, spec, factory, "trainable forecaster")
        self._trainable_availability[spec.name] = availability_check

    def is_trainable_available(self, name: str) -> bool:
        if name not in self._trainable_specs:
            raise KeyError(name)
        check = self._trainable_availability.get(name)
        return True if check is None else bool(check())

    @property
    def trainable_names(self) -> tuple[str, ...]:
        return tuple(self._trainable_specs)

    @property
    def available_trainable_names(self) -> tuple[str, ...]:
        return tuple(name for name in self._trainable_specs if self.is_trainable_available(name))

    @property
    def trainable_specs(self) -> tuple[ForecasterSpec, ...]:
        return tuple(self._trainable_specs.values())

    @property
    def available_trainable_specs(self) -> tuple[ForecasterSpec, ...]:
        return tuple(spec for name, spec in self._trainable_specs.items() if self.is_trainable_available(name))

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


def discover_registrations(package: ModuleType) -> tuple[ForecasterRegistration, ...]:
    pkg_path = getattr(package, "__path__", None)
    if pkg_path is None:
        raise TypeError(f"package must be a Python package with __path__, got {package!r}")
    modules = sorted(
        pkgutil.iter_modules(pkg_path, prefix=f"{package.__name__}."),
        key=lambda info: info.name,
    )
    discovered: list[ForecasterRegistration] = []
    for modinfo in modules:
        leaf = modinfo.name.rsplit(".", 1)[-1]
        if leaf.startswith("_"):
            continue
        module = importlib.import_module(modinfo.name)
        discovered.extend(_extract_module_registrations(module))
    return tuple(discovered)


def _apply_registration(registry: ForecasterRegistry, registration: ForecasterRegistration) -> None:
    if isinstance(registration, DirectForecasterRegistration):
        registry.register(registration.spec, registration.factory, availability_check=registration.availability_check)
    else:
        registry.register_trainable(
            registration.spec, registration.factory, availability_check=registration.availability_check
        )
    for codec in registration.codecs:
        registry.register_codec(codec)


def default_registry() -> ForecasterRegistry:
    registry = ForecasterRegistry()
    for package_name in _BUILTIN_PACKAGES:
        package = importlib.import_module(package_name)
        for registration in discover_registrations(package):
            _apply_registration(registry, registration)
    return registry
