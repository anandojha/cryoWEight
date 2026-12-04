"""Pytest configuration for cryoWEight tests."""

import os
from pathlib import Path
import shutil
import sys

_PROJECT_ROOT = Path(__file__).parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def pytest_sessionfinish(session, exitstatus):
    """Remove runtime output directories created inside the repository root by tests."""
    runtime_targets = {"run1", "run2", "reweight_run0", "reweight_run1", "reweight_run2", "eval_cache"}
    skip_path_parts = {
        ".git",
        "build",
        "dist",
        "cryoweight.egg-info",
        ".github",
        "examples",
    }

    project_root = _PROJECT_ROOT.resolve()
    bases = {project_root}
    cwd = Path.cwd().resolve()
    try:
        cwd.relative_to(project_root)
        bases.add(cwd)
    except ValueError:
        pass

    for base in bases:
        if not base.is_dir():
            continue
        for root, dirs, _files in os.walk(str(base), topdown=True):
            dirs[:] = [d for d in dirs if d not in skip_path_parts]
            to_remove = [d for d in list(dirs) if d in runtime_targets]
            for d in to_remove:
                shutil.rmtree(Path(root) / d, ignore_errors=True)
                dirs.remove(d)
        pc = base / "__pycache__"
        if pc.is_dir():
            shutil.rmtree(pc, ignore_errors=True)
