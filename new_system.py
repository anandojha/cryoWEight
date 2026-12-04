#!/usr/bin/env python3
"""Entry point and compatibility alias for cryoweight.config.new_system."""

import importlib
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
_impl = importlib.import_module('cryoweight.config.new_system')
if __name__ == "__main__":
    _impl.main()
else:
    sys.modules[__name__] = _impl
