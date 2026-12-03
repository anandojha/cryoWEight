"""OpenMM system construction, seeding MD, and basis state preparation."""

import importlib

_SUBMODULES = {"bstates", "build_system", "init_md"}
_ATTR_MAP = {
    "build_forcefield": "build_system",
    "load_or_build_system": "build_system",
    "build_bstates_single_context": "bstates",
    "run_init_md": "init_md",
}


def __getattr__(name):
    if name in _SUBMODULES:
        return importlib.import_module(f".{name}", __name__)
    if name in _ATTR_MAP:
        mod = importlib.import_module(f".{_ATTR_MAP[name]}", __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "bstates",
    "build_system",
    "init_md",
    "build_forcefield",
    "load_or_build_system",
    "build_bstates_single_context",
    "run_init_md",
]
