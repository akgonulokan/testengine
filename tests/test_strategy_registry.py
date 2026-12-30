from __future__ import annotations

from dataclasses import dataclass

import pytest

from src.strategies.registry import discover, get, list_strategies, register
from tests._strategies import EmaCrossParams, EmaCrossStrategy


def test_get_returns_registered_fixture():
    assert get("ema_cross") is EmaCrossStrategy


def test_list_strategies_is_sorted_and_contains_fixture():
    names = list_strategies()
    assert names == sorted(names)
    assert "ema_cross" in names


def test_register_returns_same_class():
    @dataclass(frozen=True)
    class Params:
        period: int = 5

    class Temp:
        name = "temp_register_ok"
        params_cls = Params
        frozen = ("period",)
        tunable = ()

    assert register(Temp) is Temp
    assert get("temp_register_ok") is Temp


def test_duplicate_name_rejected():
    @dataclass(frozen=True)
    class Params:
        period: int = 5

    class Duplicate:
        name = "ema_cross"
        params_cls = Params
        frozen = ("period",)
        tunable = ()

    with pytest.raises(ValueError, match="ema_cross"):
        register(Duplicate)
    assert get("ema_cross") is EmaCrossStrategy


def test_unknown_name_raises_keyerror_with_available_names():
    with pytest.raises(KeyError) as excinfo:
        get("does_not_exist")
    message = str(excinfo.value)
    assert "does_not_exist" in message
    assert "ema_cross" in message


def test_register_rejects_invalid_param_spec():
    @dataclass(frozen=True)
    class Params:
        a: int = 1
        b: int = 2

    class Broken:
        name = "temp_broken_spec"
        params_cls = Params
        frozen = ("a", "b")
        tunable = ("b",)

    with pytest.raises(ValueError, match="frozen"):
        register(Broken)
    with pytest.raises(KeyError):
        get("temp_broken_spec")


def test_discover_scans_src_strategies():
    before = set(list_strategies())
    names = discover()
    assert names == sorted(names)
    assert set(names) >= before
    assert "ema_cross" in names


def _write_probe_package(tmp_path, module_name: str, class_name: str, strategy_name: str):
    package = tmp_path / f"pkg_{module_name}"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / f"{module_name}.py").write_text(
        "from dataclasses import dataclass\n"
        "from src.strategies.registry import register\n"
        "@dataclass(frozen=True)\n"
        f"class {class_name}Params:\n"
        "    period: int = 5\n"
        "@register\n"
        f"class {class_name}:\n"
        f"    name = {strategy_name!r}\n"
        f"    params_cls = {class_name}Params\n"
        "    frozen = ('period',)\n"
        "    tunable = ()\n"
        "    def __init__(self, params=None):\n"
        "        self.params = params or self.params_cls()\n"
        "    def build_features(self, frame):\n"
        "        return frame\n",
        encoding="utf-8",
    )
    return package.name


def test_discover_imports_module_from_package(tmp_path, monkeypatch):
    package = _write_probe_package(tmp_path, "probe", "Probe", "discover_probe")
    monkeypatch.syspath_prepend(str(tmp_path))
    names = discover(package=package)
    assert "discover_probe" in names
    assert get("discover_probe").__name__ == "Probe"


def test_discover_is_idempotent(tmp_path, monkeypatch):
    package = _write_probe_package(tmp_path, "probe_idem", "ProbeIdem", "discover_probe_idem")
    monkeypatch.syspath_prepend(str(tmp_path))
    first = discover(package=package)
    second = discover(package=package)
    assert first == second
    assert "discover_probe_idem" in second


def test_fixture_params_match_declared_spec():
    validate_names = set(EmaCrossParams.__dataclass_fields__)
    assert set(EmaCrossStrategy.frozen) | set(EmaCrossStrategy.tunable) == validate_names
    assert not (set(EmaCrossStrategy.frozen) & set(EmaCrossStrategy.tunable))
