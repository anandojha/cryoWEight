"""Compatibility alias for cryoweight.pipeline.plot_free_energy."""

import importlib
import sys

_impl = importlib.import_module('cryoweight.pipeline.plot_free_energy')
if __name__ == "__main__":
    if hasattr(_impl, "load_config"):
        _impl.load_config()
    if hasattr(_impl, "main"):
        _impl.main()
else:
    sys.modules[__name__] = _impl
