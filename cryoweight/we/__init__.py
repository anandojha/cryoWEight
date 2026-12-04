"""Weighted ensemble anchoring, trajectory merging, basis state filtering, and WESTPA runner."""

import importlib

_SUBMODULES = {"anchor", "merge", "runner", "sample_bstates"}
_ATTR_MAP = {
    "compute_em_mab_anchor": "anchor",
    "patch_west_cfg_anchor": "anchor",
    "select_bottleneck_coords": "anchor",
    "sigma_priority": "anchor",
    "write_em_bottleneck_file": "anchor",
    "merge_westpa_last_frames": "merge",
    "detect_n_gpus": "runner",
    "run_westpa_local": "runner",
    "run_westpa_slurm": "runner",
    "westpa_done": "runner",
    "asymmetric_band_mask": "sample_bstates",
    "select_active_bstates": "sample_bstates",
}


def __getattr__(name):
    if name in _SUBMODULES:
        return importlib.import_module(f".{name}", __name__)
    if name in _ATTR_MAP:
        mod = importlib.import_module(f".{_ATTR_MAP[name]}", __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "anchor",
    "asymmetric_band_mask",
    "compute_em_mab_anchor",
    "detect_n_gpus",
    "merge",
    "merge_westpa_last_frames",
    "patch_west_cfg_anchor",
    "run_westpa_local",
    "run_westpa_slurm",
    "runner",
    "sample_bstates",
    "select_active_bstates",
    "select_bottleneck_coords",
    "sigma_priority",
    "westpa_done",
    "write_em_bottleneck_file",
]
