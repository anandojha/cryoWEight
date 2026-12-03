"""Unified command-line interface for cryoWEight.

Supports both the direct simulation workflow and utility subcommands:
    cryoweight --system <name> [--local] [init | iterate --range 2 4 | iterate --until-converged]
    cryoweight assemble --system <name> --dest <dir>
    cryoweight validate --system <name> --corpus <dir>
    cryoweight new-system --name <name> ...
    cryoweight eval --config <config.json> --reweight-dir <dir> [--score-half2]
"""

import sys

from ..config import assemble as assemble_mod
from ..config import new_system as new_system_mod
from ..pipeline import driver as driver_mod
from ..pipeline import evaluate as eval_mod


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "assemble":
        return assemble_mod.main(args[1:])
    if args and args[0] == "validate":
        rest = args[1:]
        if "--corpus" in rest:
            idx = rest.index("--corpus")
            rest[idx] = "--validate"
        return assemble_mod.main(rest)
    if args and args[0] == "new-system":
        return new_system_mod.main(args[1:])
    if args and args[0] == "eval":
        return eval_mod.main(args[1:])
    return driver_mod.main(args)


if __name__ == "__main__":
    main()
