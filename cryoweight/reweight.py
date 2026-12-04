"""Compatibility alias for cryoweight.pipeline.reweight."""

import importlib
import sys

_impl = importlib.import_module('cryoweight.pipeline.reweight')
if __name__ == "__main__":
    _impl.load_config()
    _impl.main(run0="--run0" in sys.argv)
else:
    sys.modules[__name__] = _impl
