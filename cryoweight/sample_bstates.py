"""Compatibility alias for cryoweight.we.sample_bstates."""

import importlib
import sys

_impl = importlib.import_module('cryoweight.we.sample_bstates')
if __name__ == "__main__":
    if hasattr(_impl, "load_config"):
        _impl.load_config()
    if hasattr(_impl, "main"):
        if 'cryoweight.we.sample_bstates' == "cryoweight.pipeline.reweight":
            _impl.main(run0="--run0" in sys.argv)
        else:
            _impl.main()
else:
    sys.modules[__name__] = _impl
