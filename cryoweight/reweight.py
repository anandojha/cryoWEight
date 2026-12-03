"""Compatibility alias for cryoweight.pipeline.reweight."""

import importlib
import sys

_impl = importlib.import_module('cryoweight.pipeline.reweight')
if __name__ == "__main__":
    if hasattr(_impl, "load_config"):
        _impl.load_config()
    if hasattr(_impl, "main"):
        if 'cryoweight.pipeline.reweight' == "cryoweight.pipeline.reweight":
            _impl.main(run0="--run0" in sys.argv)
        else:
            _impl.main()
else:
    sys.modules[__name__] = _impl
