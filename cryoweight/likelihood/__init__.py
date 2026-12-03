"""Likelihood backends and expectation maximization weight solver.

Submodules are loaded lazily so environments that only install the CryoJAX
stack (without PyTorch or MDAnalysis) can run experimental_cryoem directly.
"""

import importlib

from .em import run_em_weights, weighted_ess

_SUBMODULES = {"cryoER_core", "dispatcher", "em", "experimental_cryoem"}
_DISPATCHER_ATTRS = {
    "FAMILIES",
    "LABELS",
    "cryoem",
    "cv",
    "distance_of",
    "is_experimental",
    "labels_of",
    "log_likelihood_of",
    "squared_distance",
}


def __getattr__(name):
    if name in _SUBMODULES:
        return importlib.import_module(f".{name}", __name__)
    if name in _DISPATCHER_ATTRS:
        mod = importlib.import_module(".dispatcher", __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "FAMILIES",
    "LABELS",
    "cryoER_core",
    "cryoem",
    "cv",
    "dispatcher",
    "distance_of",
    "em",
    "experimental_cryoem",
    "is_experimental",
    "labels_of",
    "log_likelihood_of",
    "run_em_weights",
    "squared_distance",
    "weighted_ess",
]
