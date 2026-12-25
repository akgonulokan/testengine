from __future__ import annotations

import importlib
import pkgutil
from typing import TypeVar

from src.strategies.base import validate_param_spec

T = TypeVar("T", bound=type)

_REGISTRY: dict[str, type] = {}


def register(cls: T) -> T:
    name = getattr(cls, "name", None)
    if not isinstance(name, str) or not name:
        raise ValueError("Strateji sinifi bos olmayan bir 'name' tanimlamali.")
    if name in _REGISTRY:
        raise ValueError(
            f"Strateji adi zaten kayitli: {name}. "
            f"Mevcut: {', '.join(sorted(_REGISTRY))}."
        )
    validate_param_spec(cls)
    _REGISTRY[name] = cls
    return cls


def get(name: str) -> type:
    try:
        return _REGISTRY[name]
    except KeyError:
        available = ", ".join(sorted(_REGISTRY)) or "-"
        raise KeyError(
            f"Bilinmeyen strateji: {name}. Kayitli stratejiler: {available}."
        ) from None


def list_strategies() -> list[str]:
    return sorted(_REGISTRY)


def discover(package: str = "src.strategies") -> list[str]:
    module = importlib.import_module(package)
    package_paths = getattr(module, "__path__", None)
    if package_paths is None:
        raise ValueError(f"{package} bir paket degil.")
    for info in pkgutil.iter_modules(package_paths):
        name = info.name
        if name in ("base", "registry") or name.startswith("_"):
            continue
        importlib.import_module(f"{package}.{name}")

    return list_strategies()
