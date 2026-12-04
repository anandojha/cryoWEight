"""cryoWEight conformational ensembles from cryo-EM particle images with weighted ensemble simulations."""

import importlib

__version__ = "0.2.0"
__author__ = "Anupam Anand Ojha"
__license__ = "MIT"

_SUBMODULES = {
    "build_system",
    "cli",
    "config",
    "configio",
    "cryoER_core",
    "cv",
    "cv_families",
    "get_distribution",
    "likelihood",
    "likelihoods",
    "md",
    "merge",
    "pipeline",
    "plot_free_energy",
    "reweight",
    "sample_bstates",
    "we",
}


def __getattr__(name):
    if name in _SUBMODULES:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["__version__", "__author__", "__license__"] + sorted(_SUBMODULES)
