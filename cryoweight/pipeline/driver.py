"""Unified WESTPA and cryo-EM iterative reweighting driver for synthetic and experimental data."""

import argparse
import ast
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from ..config import assemble
from ..config.configio import is_experimental_cfg, resolve_path
from ..md.init_md import run_init_md
from ..we.anchor import patch_west_cfg_anchor, select_bottleneck_coords, sigma_priority
from ..we.merge import merge_westpa_last_frames
from ..we.runner import detect_n_gpus, run_westpa, westpa_done
from .evaluate import evaluate_round
from .reweight_experimental import run_experimental_reweight_round

ROOT = os.getcwd()
DATA_DIR = "data"
SCRIPTS = "scripts"
WE_FILES = "WE_files"

CONFIG_SYSTEM = None
CFG = {}
RAW_CFG = {}
SIGMA_SIGN = "+"
FRESH = False
SIGMA_STRATEGY = "permissive"
TOPOLOGY_EXPLICIT = ""
TOPOLOGY_STRIPPED = ""
SSH_HOST = ""
LOCAL = False
N_WORKERS = 4
EVAL_HALF2 = False

_WE_ITEMS = (
    "common_files",
    "init.sh",
    "west.cfg",
    "env.sh",
    "run.sh",
    "submit_WE.sh",
    "westpa_scripts",
    "simtime.py",
)


def _resolve_sigma_sign(reweight_dir, cfg):
    """Direction of the target region relative to the prior ensemble mean along CV column 0."""
    weights, bins = [], []
    with open(os.path.join(reweight_dir, "output", "bin_crds_wght.txt"), encoding="utf-8") as handle:
        for line in handle:
            m = re.search(r"Bin (\d+),.*Weight: ([0-9.eE+-]+)", line)
            if m:
                bins.append(int(m.group(1)))
                weights.append(float(m.group(2)))
    total = sum(weights)
    mean_bin = sum(b * w for b, w in zip(bins, weights)) / total
    prior = float(cfg["bin_x_min"]) + (mean_bin + 0.5) * float(cfg["bin_width"])

    mode = cfg.get("select_mode", "thresh")
    if mode in ("thresh", "ge", "le"):
        target = float(cfg["x_thresh"])
    else:
        target = (float(cfg["x_lower"]) + float(cfg["x_upper"])) / 2.0
    sign = "+" if target >= prior else "-"
    print(
        f"sigma_sign auto: prior mean cv {prior:.2f}, target region at {target:.2f}, "
        f"resolved {sign!r}"
    )
    return sign


def _sigma_priority(sigma_strategy, sigma_sign):
    return sigma_priority(sigma_strategy, sigma_sign)


def _select_bottleneck_coords(bottleneck_file, sigma_strategy, sigma_sign):
    return select_bottleneck_coords(bottleneck_file, sigma_strategy, sigma_sign)


def _write_west_cfg_coords(cfg_path, x, y):
    patch_west_cfg_anchor(cfg_path, x, y)


def _sync_west_cfg_iterations(cfg_path, n_iterations):
    """Synchronize max_total_iterations in west.cfg with the active config."""
    if not n_iterations or not os.path.isfile(cfg_path):
        return
    with open(cfg_path, encoding="utf-8") as handle:
        text = handle.read()
    updated = re.sub(
        r"(max_total_iterations\s*:\s*)\d+",
        rf"\g<1>{int(n_iterations)}",
        text,
        count=1,
    )
    if updated != text:
        with open(cfg_path, "w", encoding="utf-8") as handle:
            handle.write(updated)


def _copy_we_tree(src_we, run_dir):
    for item in _WE_ITEMS:
        src = os.path.join(src_we, item)
        dst = os.path.join(run_dir, item)
        if not os.path.exists(src) or os.path.abspath(src) == os.path.abspath(dst):
            continue
        if os.path.isdir(src):
            if os.path.isdir(dst):
                shutil.rmtree(dst)
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        elif os.path.isfile(src):
            shutil.copy2(src, dst)
            if dst.endswith(".sh"):
                os.chmod(dst, 0o755)


def _stage_we_files(run_dir):
    """Copy local WE_files (with fresh config-rendered templates and zero data/ copy) into run_dir."""
    if os.path.isdir(WE_FILES):
        _copy_we_tree(WE_FILES, run_dir)
        # Re-render WESTPA templates from the active config so edits to config.xml/config.json take effect.
        if CONFIG_SYSTEM:
            with tempfile.TemporaryDirectory(prefix="cw_tmpl_") as tmp_dir:
                assemble.assemble(CONFIG_SYSTEM, tmp_dir, stage_data=False)
                for rel in (
                    "west.cfg",
                    "init.sh",
                    "simtime.py",
                    "submit_WE.sh",
                    os.path.join("westpa_scripts", "post_iter.sh"),
                ):
                    src = os.path.join(tmp_dir, WE_FILES, rel)
                    dst = os.path.join(run_dir, rel)
                    if os.path.isfile(src):
                        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
                        shutil.copy2(src, dst)
                        if dst.endswith(".sh"):
                            os.chmod(dst, 0o755)
    else:
        with tempfile.TemporaryDirectory(prefix="cw_we_") as tmp_dir:
            assemble.assemble(CONFIG_SYSTEM, tmp_dir, stage_data=False)
            _copy_we_tree(os.path.join(tmp_dir, WE_FILES), run_dir)

    _sync_west_cfg_iterations(os.path.join(run_dir, "west.cfg"), CFG.get("n_iterations"))

    common_dir = os.path.join(run_dir, "common_files")
    os.makedirs(common_dir, exist_ok=True)
    if RAW_CFG:
        if _is_experimental_active() and "seg_config" not in RAW_CFG:
            seg_data = assemble._experimental_seg_config(RAW_CFG)
            with open(os.path.join(common_dir, "seg_config.json"), "w", encoding="utf-8") as fh:
                json.dump(seg_data, fh, indent=2)
                fh.write("\n")
        elif "seg_config" in RAW_CFG:
            with open(os.path.join(common_dir, "seg_config.json"), "w", encoding="utf-8") as fh:
                json.dump(dict(RAW_CFG["seg_config"]), fh, indent=2)
                fh.write("\n")

    for src, name in (
        (os.path.join(assemble.PKG_ROOT, "md", "build_system.py"), "build_system.py"),
        (os.path.join(assemble.PKG_ROOT, "cv", "families.py"), "cv_families.py"),
    ):
        dst = os.path.join(common_dir, name)
        if not os.path.isfile(dst):
            shutil.copy2(src, dst)


def _ensure_scripts_staged(force=False):
    """Stage scripts/ in the working directory when missing or refreshed by init."""
    rc_path = os.path.join(SCRIPTS, "reweight_config.json")
    rw_path = os.path.join(SCRIPTS, "reweight.py")
    if force or not (os.path.isfile(rc_path) and os.path.isfile(rw_path)):
        assemble.stage_scripts(CONFIG_SYSTEM, ".")


def _remove_staged(paths):
    for path in paths:
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
        elif os.path.exists(path):
            os.remove(path)


def _stage_script(script, dst):
    """Copy a stage script, reweight_config.json, and staged package tree into dst."""
    added = []
    for name in (script, "reweight_config.json"):
        src, dest = os.path.join(SCRIPTS, name), os.path.join(dst, name)
        if os.path.exists(src) and not os.path.exists(dest):
            shutil.copy(src, dest)
            added.append(dest)
    pkg_src = os.path.join(SCRIPTS, "cryoweight")
    pkg_dst = os.path.join(dst, "cryoweight")
    if os.path.isdir(pkg_src) and not os.path.exists(pkg_dst):
        shutil.copytree(pkg_src, pkg_dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        added.append(pkg_dst)
    return added


def _stage_reweight_scripts(dst):
    """Copy reweight.py, reweight_config.json, and staged package tree into a reweight directory."""
    for name in ("reweight.py", "reweight_config.json"):
        src = os.path.join(SCRIPTS, name)
        if os.path.exists(src):
            shutil.copy(src, dst)
    pkg_src = os.path.join(SCRIPTS, "cryoweight")
    pkg_dst = os.path.join(dst, "cryoweight")
    if os.path.isdir(pkg_src):
        if os.path.exists(pkg_dst):
            shutil.rmtree(pkg_dst)
        shutil.copytree(pkg_src, pkg_dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def _resolve_run_placeholder(run_dir, run_name):
    """Replace the runx placeholder in reweight_config.json with the current WE run folder."""
    path = os.path.join(run_dir, "reweight_config.json")
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    if "runx" not in text:
        raise RuntimeError(f"no runx placeholder found in {path}")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text.replace("runx", run_name))


def _run_westpa(run_dir, tag, needs_init=True):
    """Initialize (when needed) and run one WESTPA weighted ensemble stage."""
    run_westpa(
        run_dir=run_dir,
        tag=tag,
        local=LOCAL,
        n_workers=N_WORKERS,
        ssh_host=SSH_HOST,
        needs_init=needs_init,
        run_fn=subprocess.run,
    )


def _westpa_done(run_dir, n_iterations):
    return westpa_done(run_dir, n_iterations)


def _merge_done(run_dir, experimental=False):
    merged = os.path.join(run_dir, "merged_WE")
    if experimental:
        return os.path.isfile(os.path.join(merged, "traj_all.dcd")) and os.path.isfile(
            os.path.join(merged, "merge_summary.json")
        )
    return os.path.isfile(os.path.join(merged, "traj.dcd")) and os.path.isfile(
        os.path.join(merged, "traj_all.dcd")
    )


def _reweight_done(re_dir, experimental=False):
    base_ok = os.path.isfile(os.path.join(re_dir, "bstates", "bstates.txt")) and os.path.isfile(
        os.path.join(re_dir, "output", "bottleneck_coordinates.txt")
    )
    if not experimental:
        return base_ok
    return base_ok and os.path.isfile(os.path.join(re_dir, "output", "round_summary.json"))


def _is_experimental_active():
    return is_experimental_cfg(RAW_CFG) or is_experimental_cfg(CFG)


def _stage_experimental_we_run(prev_re, run_dir):
    if os.path.isdir(run_dir):
        shutil.rmtree(run_dir)
    os.makedirs(run_dir)
    _stage_we_files(run_dir)
    shutil.copytree(os.path.join(prev_re, "bstates"), os.path.join(run_dir, "bstates"))

    inp = RAW_CFG.get("inputs") or {}
    open_pdb = Path(resolve_path(Path.cwd(), inp["open_pdb"]))
    if open_pdb.is_file():
        shutil.copy2(open_pdb, os.path.join(run_dir, "common_files", "bstate.pdb"))

    summary_path = Path(prev_re) / "output" / "round_summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text())
        x, y = summary["anchor"]["clamped_anchor"]
        _write_west_cfg_coords(os.path.join(run_dir, "west.cfg"), x, y)
    else:
        x, y = _select_bottleneck_coords(
            os.path.join(prev_re, "output", "bottleneck_coordinates.txt"),
            SIGMA_STRATEGY,
            SIGMA_SIGN,
        )
        _write_west_cfg_coords(os.path.join(run_dir, "west.cfg"), x, y)


def _run_experimental_init():
    cwd = Path.cwd()
    inp = RAW_CFG["inputs"]
    md_cfg = RAW_CFG["md"]
    proj = str(RAW_CFG.get("project", "init"))
    init_dir = cwd / "init_MD"
    init_dcd = init_dir / str(md_cfg.get("init_md_dcd", f"{proj}.dcd"))
    if FRESH or not init_dcd.is_file():
        open_pdb = Path(resolve_path(cwd, inp["open_pdb"]))
        run_init_md(RAW_CFG, init_dir, input_pdb=open_pdb, seed=1)

    r0 = cwd / "reweight_run0"
    if FRESH or not _reweight_done(r0, experimental=True):
        run_experimental_reweight_round(
            RAW_CFG, cwd, init_dcd, r0, seed=0, sigma_strategy=SIGMA_STRATEGY
        )
    if EVAL_HALF2:
        evaluate_round(RAW_CFG, cwd, r0, score_half2=True)

    run1 = cwd / "run1"
    max_iters = int(CFG["n_iterations"])
    if FRESH or not _westpa_done(run1, max_iters):
        needs_init = FRESH or not (run1 / "west.h5").is_file()
        if needs_init:
            _stage_experimental_we_run(str(r0), str(run1))
        _run_westpa(str(run1), "run1", needs_init=needs_init)

    if FRESH or not _merge_done(run1, experimental=True):
        open_pdb = Path(resolve_path(cwd, inp["open_pdb"]))
        seg_us = float(md_cfg["seg_steps"]) * float(md_cfg["timestep_ps"]) * 1e-6
        merge_westpa_last_frames(run1, open_pdb, seg_us)

    r1 = cwd / "reweight_run1"
    if FRESH or not _reweight_done(r1, experimental=True):
        run_experimental_reweight_round(
            RAW_CFG,
            cwd,
            run1 / "merged_WE" / "traj_all.dcd",
            r1,
            prev_reweight_dir=r0,
            seed=1,
            sigma_strategy=SIGMA_STRATEGY,
        )
    if EVAL_HALF2:
        evaluate_round(RAW_CFG, cwd, r1, score_half2=True)
    print("Initial experimental reweighting complete.")


def _run_experimental_iteration(idx):
    cwd = Path.cwd()
    inp = RAW_CFG["inputs"]
    md_cfg = RAW_CFG["md"]
    prev_re = cwd / f"reweight_run{idx - 1}"
    run_dir = cwd / f"run{idx}"
    re_dir = cwd / f"reweight_run{idx}"
    if not _reweight_done(prev_re, experimental=True):
        raise RuntimeError(f"Previous round {prev_re} is incomplete")

    max_iters = int(CFG["n_iterations"])
    if FRESH or not _westpa_done(run_dir, max_iters):
        needs_init = FRESH or not (run_dir / "west.h5").is_file()
        if needs_init:
            _stage_experimental_we_run(str(prev_re), str(run_dir))
        _run_westpa(str(run_dir), f"run{idx}", needs_init=needs_init)

    if FRESH or not _merge_done(run_dir, experimental=True):
        open_pdb = Path(resolve_path(cwd, inp["open_pdb"]))
        seg_us = float(md_cfg["seg_steps"]) * float(md_cfg["timestep_ps"]) * 1e-6
        merge_westpa_last_frames(run_dir, open_pdb, seg_us)

    if FRESH or not _reweight_done(re_dir, experimental=True):
        run_experimental_reweight_round(
            RAW_CFG,
            cwd,
            run_dir / "merged_WE" / "traj_all.dcd",
            re_dir,
            prev_reweight_dir=prev_re,
            seed=idx,
            sigma_strategy=SIGMA_STRATEGY,
        )
    if EVAL_HALF2:
        evaluate_round(RAW_CFG, cwd, re_dir, score_half2=True)
    print(f"run{idx}: experimental reweight complete")


def run_init_reweight_simulation():
    if _is_experimental_active():
        _run_experimental_init()
        return

    _ensure_scripts_staged(force=True)

    if CFG.get("run_get_distribution", True):
        staged = _stage_script("get_distribution.py", DATA_DIR)
        try:
            subprocess.run([sys.executable, "get_distribution.py"], cwd=DATA_DIR, check=True)
        finally:
            _remove_staged(staged)

    R0_DIR = "reweight_run0"
    if os.path.isdir(R0_DIR):
        shutil.rmtree(R0_DIR)
    os.makedirs(R0_DIR)
    shutil.copytree(DATA_DIR, os.path.join(R0_DIR, DATA_DIR))
    _stage_reweight_scripts(R0_DIR)
    subprocess.run([sys.executable, "reweight.py", "--run0"], cwd=R0_DIR, check=True)
    shutil.rmtree(os.path.join(R0_DIR, DATA_DIR))
    if os.path.isdir(os.path.join(R0_DIR, "__pycache__")):
        shutil.rmtree(os.path.join(R0_DIR, "__pycache__"))

    RUN1 = "run1"
    if os.path.isdir(RUN1):
        shutil.rmtree(RUN1)
    os.makedirs(RUN1)
    shutil.copytree(os.path.join(R0_DIR, "bstates"), os.path.join(RUN1, "bstates"))
    _stage_we_files(RUN1)

    global SIGMA_SIGN
    if SIGMA_SIGN == "auto":
        rc_path = os.path.join(SCRIPTS, "reweight_config.json")
        with open(rc_path, encoding="utf-8") as handle:
            rc = json.load(handle)
        SIGMA_SIGN = _resolve_sigma_sign(R0_DIR, rc)
        rc["sigma_sign"] = SIGMA_SIGN
        with open(rc_path, "w", encoding="utf-8") as handle:
            json.dump(rc, handle, indent=2)

    x, y = _select_bottleneck_coords(
        os.path.join(R0_DIR, "output", "bottleneck_coordinates.txt"), SIGMA_STRATEGY, SIGMA_SIGN
    )
    _write_west_cfg_coords(os.path.join(RUN1, "west.cfg"), x, y)
    _run_westpa(RUN1, "run1")

    staged = _stage_script("merge.py", RUN1)
    try:
        subprocess.run([sys.executable, "merge.py"], cwd=RUN1, check=True)
    finally:
        _remove_staged(staged)

    MERGED = os.path.join(RUN1, "merged_WE")
    for topo in (TOPOLOGY_EXPLICIT, TOPOLOGY_STRIPPED):
        shutil.copy(os.path.join(DATA_DIR, topo), os.path.join(MERGED, topo))
    staged = _stage_script("plot_free_energy.py", MERGED)
    try:
        subprocess.run([sys.executable, "plot_free_energy.py"], cwd=MERGED, check=True)
    finally:
        _remove_staged(staged)

    R1_DIR = "reweight_run1"
    if os.path.isdir(R1_DIR):
        shutil.rmtree(R1_DIR)
    os.makedirs(R1_DIR)
    shutil.copytree(DATA_DIR, os.path.join(R1_DIR, DATA_DIR))
    _stage_reweight_scripts(R1_DIR)
    _resolve_run_placeholder(R1_DIR, "run1")
    subprocess.run([sys.executable, "reweight.py"], cwd=R1_DIR, check=True)
    shutil.rmtree(os.path.join(R1_DIR, DATA_DIR))
    staged = _stage_script("sample_bstates.py", R1_DIR)
    try:
        subprocess.run([sys.executable, "sample_bstates.py"], cwd=R1_DIR, check=True)
    finally:
        _remove_staged(staged)
    if os.path.isdir(os.path.join(R1_DIR, "__pycache__")):
        shutil.rmtree(os.path.join(R1_DIR, "__pycache__"))
    print("Initial reweighting complete.")


def run_iterative_reweight_simulation(N):
    if _is_experimental_active():
        _run_experimental_iteration(N)
        return

    _ensure_scripts_staged(force=False)

    global SIGMA_SIGN
    if SIGMA_SIGN == "auto":
        with open(os.path.join(SCRIPTS, "reweight_config.json"), encoding="utf-8") as handle:
            rc = json.load(handle)
        if rc.get("sigma_sign") in ("+", "-"):
            SIGMA_SIGN = rc["sigma_sign"]
            print(f"sigma_sign auto: resolved {SIGMA_SIGN!r} from init")
        else:
            raise SystemExit("sigma_sign auto is resolved by init; run init before iterate")

    run_dir = f"run{N}"
    prev_re = f"reweight_run{N-1}"
    re_dir = f"reweight_run{N}"
    merged_dir = os.path.join(run_dir, "merged_WE")

    if FRESH or not _westpa_done(run_dir, CFG["n_iterations"]):
        if os.path.isdir(run_dir):
            shutil.rmtree(run_dir)
        os.makedirs(run_dir)
        shutil.copytree(os.path.join(prev_re, "bstates"), os.path.join(run_dir, "bstates"))
        _stage_we_files(run_dir)
        x, y = _select_bottleneck_coords(
            os.path.join(prev_re, "output", "bottleneck_coordinates.txt"),
            SIGMA_STRATEGY,
            SIGMA_SIGN,
        )
        _write_west_cfg_coords(os.path.join(run_dir, "west.cfg"), x, y)
        _run_westpa(run_dir, f"run{N}")
    else:
        print(f"run{N}: WESTPA run already complete, skipping")

    if FRESH or not _merge_done(run_dir):
        staged = _stage_script("merge.py", run_dir)
        try:
            subprocess.run([sys.executable, "merge.py"], cwd=run_dir, check=True)
        finally:
            _remove_staged(staged)
    else:
        print(f"run{N}: merge already complete, skipping")

    prev_run = f"run{N-1}"
    for topo in (TOPOLOGY_EXPLICIT, TOPOLOGY_STRIPPED):
        src_topo = os.path.join(prev_run, "merged_WE", topo)
        if not os.path.isfile(src_topo):
            src_topo = os.path.join(DATA_DIR, topo)
        shutil.copy(src_topo, os.path.join(merged_dir, topo))

    if FRESH or not os.path.isfile(os.path.join(merged_dir, CFG.get("output_file", "fes.png"))):
        staged = _stage_script("plot_free_energy.py", merged_dir)
        try:
            subprocess.run([sys.executable, "plot_free_energy.py"], cwd=merged_dir, check=True)
        finally:
            _remove_staged(staged)

    if not FRESH and _reweight_done(re_dir):
        print(f"run{N}: reweighting already complete, skipping")
        return
    if os.path.isdir(re_dir):
        shutil.rmtree(re_dir)
    os.makedirs(re_dir)
    shutil.copytree(DATA_DIR, os.path.join(re_dir, DATA_DIR))
    _stage_reweight_scripts(re_dir)
    _resolve_run_placeholder(re_dir, f"run{N}")
    subprocess.run([sys.executable, "reweight.py"], cwd=re_dir, check=True)
    shutil.rmtree(os.path.join(re_dir, DATA_DIR))
    staged = _stage_script("sample_bstates.py", re_dir)
    try:
        subprocess.run([sys.executable, "sample_bstates.py"], cwd=re_dir, check=True)
    finally:
        _remove_staged(staged)
    if os.path.isdir(os.path.join(re_dir, "__pycache__")):
        shutil.rmtree(os.path.join(re_dir, "__pycache__"))
    print(f"run{N}: reweight complete")


def _binned_distribution(reweight_dir):
    path = os.path.join(reweight_dir, "output", "mergd_bins_wght_rescld.txt")
    dist = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = ast.literal_eval(re.sub(r"np\.\w+\(([^()]*)\)", r"\1", line))
            key = tuple(row["Bin"])
            dist[key] = dist.get(key, 0.0) + sum(row["Weights"])
    total = sum(dist.values())
    return {b: w / total for b, w in dist.items()}


def _kl_divergence(curr_dir, prev_dir, eps=1e-12):
    p, q = _binned_distribution(curr_dir), _binned_distribution(prev_dir)
    support = set(p) | set(q)
    zp = sum(p.get(b, 0.0) + eps for b in support)
    zq = sum(q.get(b, 0.0) + eps for b in support)
    kl = 0.0
    for b in support:
        pb = (p.get(b, 0.0) + eps) / zp
        qb = (q.get(b, 0.0) + eps) / zq
        kl += pb * math.log(pb / qb)
    return kl


def _iterate_until_converged():
    try:
        threshold = float(CFG["kl_threshold"])
        max_iterations = int(CFG["max_iterations"])
    except KeyError as missing:
        raise SystemExit(
            f"--until-converged needs a convergence block in the system config "
            f"(kl_threshold, max_iterations); {missing} is not set."
        )
    for n in range(2, max_iterations + 1):
        run_iterative_reweight_simulation(n)
        kl = _kl_divergence(f"reweight_run{n}", f"reweight_run{n - 1}")
        print(f"iteration {n}: KL vs iteration {n - 1} = {kl:.4f} (threshold {threshold})")
        if kl < threshold:
            print(f"converged at iteration {n}")
            return
    print(f"not converged within max_iterations {max_iterations}")


def _expand_runs(args) -> list[int]:
    runs = set()
    if getattr(args, "range", None):
        a, b = args.range
        if a > b:
            a, b = b, a
        runs.update(range(a, b + 1))
    if getattr(args, "runs", None):
        tokens = args.runs.replace(",", " ").split()
        for tok in tokens:
            if "-" in tok:
                a, b = map(int, tok.split("-", 1))
                if a > b:
                    a, b = b, a
                runs.update(range(a, b + 1))
            else:
                runs.add(int(tok))
    if not runs:
        raise SystemExit("No runs specified. Pass --range START END and/or --runs.")
    return sorted(runs)


def _rewrite_leading_config_arg(raw_args):
    """Allow PySTARC-style `cryoweight config.xml ...` as shorthand for `--system config.xml`."""
    args = list(raw_args)
    if args and not args[0].startswith("-") and args[0] not in ("init", "iterate"):
        first = args[0]
        if first.endswith((".xml", ".json")) or os.path.isfile(first):
            return ["--system", first] + args[1:]
    return args


def _default_system_in_cwd():
    for name in ("config.xml", "config.json"):
        if os.path.isfile(name):
            return name
    return None


def main(argv=None):
    global CONFIG_SYSTEM, CFG, RAW_CFG, SIGMA_SIGN, TOPOLOGY_EXPLICIT, TOPOLOGY_STRIPPED, FRESH
    global SSH_HOST, LOCAL, N_WORKERS, SIGMA_STRATEGY, EVAL_HALF2

    parser = argparse.ArgumentParser(description="cryoWEight iterative WE and cryo-EM reweighting")
    parser.add_argument(
        "--system",
        default=os.environ.get("CRYOWEIGHT_SYSTEM"),
        help="Example name under examples/, or a path such as config.xml, config.json, or examples/chignolin.",
    )
    parser.add_argument(
        "--sigma-strategy",
        choices=["permissive", "moderate", "strict"],
        default=None,
        help="Bottleneck anchor strategy (default permissive).",
    )
    parser.add_argument(
        "--range",
        nargs=2,
        type=int,
        metavar=("START", "END"),
        default=None,
        help="Iterative range in auto mode (default 2 2).",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Run WESTPA locally via w_run instead of sbatch on ssh_host.",
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=4,
        help="w_run workers for --local (default 4; pass 0 to auto-detect GPU count).",
    )
    parser.add_argument(
        "--eval-half2",
        action="store_true",
        help="Evaluate each experimental reweighting round on withheld half2 particles.",
    )
    sub = parser.add_subparsers(dest="cmd")
    p_init = sub.add_parser("init", help="Run initial reweighting and round 1 WE")
    p_init.add_argument(
        "--sigma-strategy",
        choices=["permissive", "moderate", "strict"],
        default=argparse.SUPPRESS,
    )
    p_init.add_argument("--fresh", action="store_true")

    p_iter = sub.add_parser("iterate", help="Run iterative reweighting for selected rounds")
    p_iter.add_argument(
        "--range", nargs=2, type=int, metavar=("START", "END"), default=argparse.SUPPRESS
    )
    p_iter.add_argument("--runs", type=str)
    p_iter.add_argument("--fresh", action="store_true")
    p_iter.add_argument("--until-converged", action="store_true")
    p_iter.add_argument(
        "--sigma-strategy",
        choices=["permissive", "moderate", "strict"],
        default=argparse.SUPPRESS,
    )

    raw_args = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(_rewrite_leading_config_arg(raw_args))

    system_arg = args.system or _default_system_in_cwd()
    if not system_arg:
        raise SystemExit(
            "No system specified. Pass config.xml/config.json, --system <name>, or set $CRYOWEIGHT_SYSTEM."
        )
    CONFIG_SYSTEM = system_arg
    RAW_CFG = assemble.load_raw(CONFIG_SYSTEM)
    CFG = assemble.load_cfg(CONFIG_SYSTEM)
    SIGMA_SIGN = CFG["sigma_sign"]
    FRESH = bool(getattr(args, "fresh", False))
    TOPOLOGY_EXPLICIT = CFG["topology_explicit"]
    TOPOLOGY_STRIPPED = CFG["topology_stripped"]
    SSH_HOST = CFG["ssh_host"]
    LOCAL = bool(args.local)
    N_WORKERS = int(args.n_workers) if int(args.n_workers) > 0 else detect_n_gpus()
    EVAL_HALF2 = bool(args.eval_half2)

    SIGMA_STRATEGY = (
        getattr(args, "sigma_strategy", None)
        or os.environ.get("CRYOWEIGHT_SIGMA_STRATEGY")
        or CFG.get("sigma_strategy")
        or "permissive"
    )

    if args.cmd == "init":
        run_init_reweight_simulation()
    elif args.cmd == "iterate":
        if getattr(args, "until_converged", False):
            _iterate_until_converged()
            return
        for N in _expand_runs(args):
            run_iterative_reweight_simulation(N)
    else:
        a, b = args.range if args.range else (2, 2)
        print(
            f"Auto mode: init + iterate {a}-{b}, system={CONFIG_SYSTEM}, sigma-strategy={SIGMA_STRATEGY}"
        )
        run_init_reweight_simulation()
        for N in range(a, b + 1):
            run_iterative_reweight_simulation(N)
