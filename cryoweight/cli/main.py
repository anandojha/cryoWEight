"""Unified command-line interface for cryoWEight."""

import importlib
import sys

_HELP_TEXT = """usage: cryoweight [config.xml|config.json] [options] [command]

Iterative reweighting of WESTPA weighted ensemble MD against cryo-EM data.

workflow commands:
  init            Run initial reweighting and round 1 WE
  iterate         Run subsequent WE and reweighting rounds (--range, --runs, --until-converged)

utility commands:
  assemble        Build a standalone run tree from a system config
  validate        Compare an assembled run tree against a reference directory
  new-system      Create a new XML or JSON system configuration
  eval            Evaluate a completed experimental reweighting round

Run `cryoweight <command> --help` for command-specific options.
"""


def _normalize_validate_args(rest):
    out = []
    for tok in rest:
        if tok == "--corpus":
            out.append("--validate")
        elif tok.startswith("--corpus="):
            out.append("--validate=" + tok.split("=", 1)[1])
        else:
            out.append(tok)
    return out


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        print(_HELP_TEXT)
        return 0
    if args and args[0] == "assemble":
        mod = importlib.import_module("cryoweight.config.assemble")
        return mod.main(args[1:])
    if args and args[0] == "validate":
        mod = importlib.import_module("cryoweight.config.assemble")
        return mod.main(_normalize_validate_args(args[1:]))
    if args and args[0] == "new-system":
        mod = importlib.import_module("cryoweight.config.new_system")
        return mod.main(args[1:])
    if args and args[0] == "eval":
        mod = importlib.import_module("cryoweight.pipeline.evaluate")
        return mod.main(args[1:])
    mod = importlib.import_module("cryoweight.pipeline.driver")
    return mod.main(args)


if __name__ == "__main__":
    main()
