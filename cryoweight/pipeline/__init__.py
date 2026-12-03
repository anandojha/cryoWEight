"""End-to-end cryoWEight reweighting, evaluation, plotting, and outer-loop drivers."""

import importlib

_SUBMODULES = {"driver", "evaluate", "get_distribution", "plot_free_energy", "reweight"}


def __getattr__(name):
    if name in _SUBMODULES:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["driver", "evaluate", "get_distribution", "plot_free_energy", "reweight"]
