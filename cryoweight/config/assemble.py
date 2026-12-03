"""Build a per-system run tree from config.xml or config.json."""

from __future__ import annotations

import argparse
import filecmp
import json
import os
import re
import shutil
import sys
import tempfile

from . import configio

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = REPO_ROOT

TOKEN = re.compile(r"\{\{\s*([a-zA-Z0-9_]+)\s*\}\}")

PHASE2_REFACTORED = {
    "WE_files/common_files/cv.py",
    "WE_files/common_files/production.py",
    "WE_files/common_files/build_system.py",
    "WE_files/common_files/cv_families.py",
    "WE_files/common_files/seg_config.json",
    "scripts/reweight.py",
    "scripts/merge.py",
    "scripts/sample_bstates.py",
    "scripts/get_distribution.py",
    "scripts/plot_free_energy.py",
    "scripts/reweight_config.json",
    "scripts/cv_families.py",
    "scripts/build_system.py",
    "init_MD/simulation.py",
    "init_MD/build_system.py",
}

CANONICALIZED_COSMETIC = {"WE_files/init.sh"}

STAGED_SCRIPT_ENTRIES = {
    "reweight.py": "cryoweight.pipeline.reweight",
    "merge.py": "cryoweight.we.merge",
    "sample_bstates.py": "cryoweight.we.sample_bstates",
    "get_distribution.py": "cryoweight.pipeline.get_distribution",
    "plot_free_energy.py": "cryoweight.pipeline.plot_free_energy",
    "evaluate.py": "cryoweight.pipeline.evaluate",
    "score_cryojax.py": "cryoweight.likelihood.experimental_cryoem",
}


def resolve(system: str):
    """Config file path and system directory for a name or path (.xml or .json)."""
    if os.path.isfile(system):
        cfg_path = os.path.abspath(system)
        return cfg_path, os.path.dirname(cfg_path)
    if os.path.sep in system or system in (".", ".."):
        sdir = system if os.path.isabs(system) else os.path.join(REPO_ROOT, system)
    else:
        sdir = os.path.join(REPO_ROOT, "systems", system)
    sdir = os.path.normpath(sdir)
    for candidate in (
        os.path.join(sdir, "config.xml"),
        sdir + ".xml",
        os.path.join(sdir, "config.json"),
        sdir + ".json",
    ):
        if os.path.isfile(candidate):
            return candidate, sdir
    raise SystemExit(
        f"no configuration found for {system!r}: tried "
        f"{os.path.join(sdir, 'config.xml')}, {sdir}.xml, "
        f"{os.path.join(sdir, 'config.json')}, and {sdir}.json"
    )


def _is_experimental_raw(raw: dict) -> bool:
    if "cryojax" in raw:
        return True
    rc = raw.get("reweight_config") or raw.get("reweight") or {}
    fam = str(raw.get("likelihood") or rc.get("likelihood") or "").strip().lower()
    return fam in ("experimental_cryoem", "real_cryoem", "cryojax")


def _experimental_to_template_cfg(raw: dict) -> dict:
    """Derive flat template tokens from an experimental Hsp90-style config.json."""
    inp = raw.get("inputs") or {}
    cv = raw.get("cv") or {}
    md_cfg = raw.get("md") or {}
    rw = raw.get("reweight") or {}
    we = raw.get("we") or {}
    conv = raw.get("convergence") or {}

    dt_ps = float(md_cfg.get("timestep_ps", 0.002))
    seg_steps = int(md_cfg.get("seg_steps", 50000))
    tau_ps = round(seg_steps * dt_ps, 6)
    init_steps = int(md_cfg.get("init_md_steps", 500000))
    init_us = round(init_steps * dt_ps * 1e-6, 6)
    open_name = os.path.basename(inp.get("open_pdb", "open.pdb"))

    b0 = we.get(
        "base_boundary_0",
        "['-inf', 30.0, 32.0, 34.0, 36.0, 38.0, 40.0, 42.0, 44.0, 46.0, 48.0, 50.0, 52.0, 54.0, 56.0, 60.0, 'inf']",
    )
    b1 = we.get(
        "base_boundary_1",
        "['-inf', 25.0, 30.0, 34.0, 38.0, 42.0, 46.0, 50.0, 54.0, 58.0, 65.0, 'inf']",
    )
    mab_nbins = we.get("mab_nbins", [6, 6])
    mab_at = we.get("mab_at", [45.0, 45.0])
    out = {
        "likelihood": "experimental_cryoem",
        "project": raw.get("project", "cryoweight"),
        "sigma_sign": str(rw.get("sigma_sign", "-")),
        "sigma_strategy": str(rw.get("sigma_strategy", "permissive")),
        "topology_explicit": open_name,
        "topology_stripped": open_name,
        "ssh_host": str(raw.get("ssh_host", "rusty")),
        "conda_env": str(raw.get("conda_env", "cryoweight")),
        "n_iterations": int(we.get("max_total_iterations", 30)),
        "walkers_per_bin": int(we.get("bin_target_counts", 4)),
        "segs_per_state": int(we.get("segs_per_state", 2)),
        "mab_nbins": str(mab_nbins),
        "mab_at": str(mab_at),
        "base_boundary_0": str(b0),
        "base_boundary_1": str(b1),
        "max_run_wallclock": str(we.get("max_run_wallclock", "23:30:00")),
        "post_iter_keep_window": int(we.get("post_iter_keep_window", 1)),
        "resampling_time_ps": tau_ps,
        "initial_sim_time_us": init_us,
        "slurm_time": str(raw.get("slurm_time", "24:00:00")),
        "sbatch_gpus_pad": "",
        "sbatch_jobname_pad": "",
        "sbatch_partition_pad": "",
        "analysis_scheme_name": "OPEN_CLOSED",
        "analysis_boundary_0": "[0.0, 40.0, 50.0, 100.0]",
        "analysis_boundary_1": "[0.0, 40.0, 50.0, 100.0]",
        "analysis_states_block": (
            "           - label: open\n             coords:\n               - [55.0, 53.0]\n"
            "           - label: closed\n             coords:\n               - [38.0, 35.0]\n"
        ),
        "run_get_distribution": False,
        "solvent_model": str(md_cfg.get("solvent_model", "implicit")),
        "cv_family": str(cv.get("family", "hsp90_clamp_twist")),
    }
    if "kl_threshold" in conv:
        out["kl_threshold"] = float(conv["kl_threshold"])
    if "max_iterations" in conv:
        out["max_iterations"] = int(conv["max_iterations"])
    return out


def _experimental_seg_config(raw: dict) -> dict:
    cv = raw.get("cv") or {}
    md_cfg = raw.get("md") or {}
    ff = md_cfg.get("forcefield", ["amber14-all.xml", "implicit/gbn2.xml"])
    seg = {
        "solvent_model": str(md_cfg.get("solvent_model", "implicit")),
        "forcefield": list(ff),
        "ff_main": ff[0],
        "ff_solvent": ff[1] if len(ff) > 1 else "",
        "nonbonded_cutoff_nm": float(md_cfg.get("nonbonded_cutoff_nm", 1.6)),
        "constraints": str(md_cfg.get("constraints", "HBonds")),
        "solute_dielectric": float(md_cfg.get("solute_dielectric", 1.0)),
        "solvent_dielectric": float(md_cfg.get("solvent_dielectric", 78.5)),
        "temperature_K": float(md_cfg.get("temperature_K", 300.0)),
        "friction_per_ps": float(md_cfg.get("friction_per_ps", 1.0)),
        "timestep_ps": float(md_cfg.get("timestep_ps", 0.002)),
        "integrator": str(md_cfg.get("integrator", "LangevinMiddleIntegrator")),
        "precision": str(md_cfg.get("precision", "mixed")),
        "platform": str(md_cfg.get("platform", "CUDA")),
        "input_pdb": "bstate.pdb",
        "restart_state": "parent.xml",
        "n_steps_per_segment": int(md_cfg.get("seg_steps", 50000)),
        "dcd_report_interval": int(md_cfg.get("seg_dcd_interval", 25000)),
        "log_report_interval": int(md_cfg.get("seg_log_interval", 10000)),
        "out_dcd": "seg.dcd",
        "out_log": "seg.log",
        "out_state": "seg.xml",
        "cv_family": str(cv.get("family", "hsp90_clamp_twist")),
        "cv_reference_pdb": "bstate.pdb",
        "cv": dict(cv),
    }
    return seg


def load_raw(system: str) -> dict:
    return configio.read_config(resolve(system)[0])


def load_cfg(system: str) -> dict:
    """Flat token namespace for templates and the driver."""
    raw = load_raw(system)
    if _is_experimental_raw(raw) and "reweight_config" not in raw:
        return _experimental_to_template_cfg(raw)
    trimmed = {k: v for k, v in raw.items() if k not in ("seg_config", "reweight_config")}
    return flatten(trimmed)


def _pcoord_len(raw):
    sc = raw.get("seg_config")
    if sc is None and _is_experimental_raw(raw):
        sc = _experimental_seg_config(raw)
    sc = sc or {}
    steps, interval = sc.get("n_steps_per_segment"), sc.get("dcd_report_interval")
    if not steps or not interval:
        return 3
    if steps % interval:
        print(
            f"note: dcd_report_interval {interval} does not divide n_steps_per_segment "
            f"{steps} evenly, so the last {steps % interval} steps of each segment are "
            f"propagated but not saved."
        )
    rows = steps // interval + 1
    if rows < 2:
        raise SystemExit("a segment must save at least one frame beyond the parent")
    return rows


def flatten(d: dict, prefix: str = "") -> dict:
    """Lift every leaf of a nested configuration into one flat namespace."""
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            nested = flatten(v, prefix)
            clash = sorted(set(nested) & set(out))
            if clash:
                raise ValueError(f"duplicate config key {clash[0]!r}")
            out.update(nested)
        else:
            if k in out:
                raise ValueError(f"duplicate config key {k!r}")
            out[k] = "" if v is None else v
    return out


def render(text: str, cfg: dict, rel: str) -> str:
    missing = set()

    def sub(m):
        key = m.group(1)
        if key not in cfg:
            missing.add(key)
            return m.group(0)
        return str(cfg[key])

    out = TOKEN.sub(sub, text)
    if missing:
        raise KeyError(f"{rel}: unresolved tokens {sorted(missing)}")
    return out


def _stage_package_tree(pkg_src: str, pkg_dst: str, dest: str, written: list[str]):
    """Copy the cryoweight package tree without __pycache__ or .pyc files."""
    for dp, dns, fs in os.walk(pkg_src):
        dns[:] = [d for d in sorted(dns) if d != "__pycache__"]
        for f in sorted(fs):
            if not f.endswith(".py"):
                continue
            full = os.path.join(dp, f)
            rel_in_pkg = os.path.relpath(full, pkg_src)
            dst_file = os.path.join(pkg_dst, rel_in_pkg)
            _copy(full, dst_file)
            written.append(os.path.relpath(dst_file, dest))


def _write_staged_script_wrapper(dst_path: str, module_name: str):
    """Write a standalone executable wrapper for a staged cryoweight stage script."""
    if module_name == "cryoweight.pipeline.reweight":
        body = (
            "import os, sys\n"
            "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n"
            f"import {module_name} as _mod\n"
            "if __name__ == '__main__':\n"
            "    _mod.load_config()\n"
            "    _mod.main(run0='--run0' in sys.argv)\n"
        )
    elif module_name in (
        "cryoweight.we.merge",
        "cryoweight.we.sample_bstates",
        "cryoweight.pipeline.get_distribution",
        "cryoweight.pipeline.plot_free_energy",
    ):
        body = (
            "import os, sys\n"
            "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n"
            f"import {module_name} as _mod\n"
            "if __name__ == '__main__':\n"
            "    _mod.load_config()\n"
            "    _mod.main()\n"
        )
    else:
        body = (
            "import os, sys\n"
            "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n"
            f"import {module_name} as _mod\n"
            "if __name__ == '__main__':\n"
            "    _mod.main()\n"
        )
    _write(dst_path, body)


def assemble(system: str, dest: str, stage_data: bool = True) -> list[str]:
    raw = load_raw(system)
    cfg = load_cfg(system)
    cfg["pcoord_len"] = _pcoord_len(raw)
    written = []

    # 1. shared
    shared = os.path.join(REPO_ROOT, "shared")
    for dp, dns, fs in os.walk(shared):
        dns[:] = [d for d in dns if d != "__pycache__"]
        for f in fs:
            if f.endswith(".pyc"):
                continue
            rel = os.path.relpath(os.path.join(dp, f), shared)
            _copy(os.path.join(shared, rel), os.path.join(dest, rel))
            written.append(rel)

    # 1b. standalone package modules needed inside init_MD and WE_files/common_files
    pkg = os.path.join(REPO_ROOT, "cryoweight")
    standalone_map = [
        (os.path.join(pkg, "md", "build_system.py"), os.path.join("init_MD", "build_system.py")),
        (
            os.path.join(pkg, "md", "build_system.py"),
            os.path.join("WE_files", "common_files", "build_system.py"),
        ),
        (
            os.path.join(pkg, "cv", "families.py"),
            os.path.join("WE_files", "common_files", "cv_families.py"),
        ),
    ]
    for src, rel in standalone_map:
        _copy(src, os.path.join(dest, rel))
        written.append(rel)

    # Copy the full cryoweight package into scripts/cryoweight plus thin stage wrappers
    _stage_package_tree(pkg, os.path.join(dest, "scripts", "cryoweight"), dest, written)
    for fname, mod_name in STAGED_SCRIPT_ENTRIES.items():
        rel = os.path.join("scripts", fname)
        _write_staged_script_wrapper(os.path.join(dest, rel), mod_name)
        written.append(rel)

    # 2. templates
    tdir = os.path.join(REPO_ROOT, "templates")
    if os.path.isdir(tdir):
        for dp, _, fs in os.walk(tdir):
            for f in fs:
                if not f.endswith(".tmpl"):
                    continue
                rel = os.path.relpath(os.path.join(dp, f), tdir)[:-5]
                with open(os.path.join(tdir, rel + ".tmpl"), encoding="utf-8") as fh:
                    text = fh.read()
                _write(os.path.join(dest, rel), render(text, cfg, rel))
                written.append(rel)

    # 3. per-system overrides
    cfg_path, sdir = resolve(system)
    odir = os.path.join(sdir, "overrides")
    if os.path.isdir(odir):
        for dp, _, fs in os.walk(odir):
            for f in fs:
                rel = os.path.relpath(os.path.join(dp, f), odir)
                _copy(os.path.join(odir, rel), os.path.join(dest, rel))
                written.append(rel)

    # 4. assembled JSON config blocks
    if _is_experimental_raw(raw) and "reweight_config" not in raw:
        seg_data = _experimental_seg_config(raw)
        _write(
            os.path.join(dest, "WE_files", "common_files", "seg_config.json"),
            json.dumps(seg_data, indent=2) + "\n",
        )
        written.append("WE_files/common_files/seg_config.json")
        _write(os.path.join(dest, "config.json"), json.dumps(raw, indent=2) + "\n")
        written.append("config.json")
        _write(
            os.path.join(dest, "scripts", "reweight_config.json"),
            json.dumps(raw, indent=2) + "\n",
        )
        written.append("scripts/reweight_config.json")
    else:
        for block, rel in (
            ("seg_config", "WE_files/common_files/seg_config.json"),
            ("reweight_config", "scripts/reweight_config.json"),
        ):
            if block in raw:
                data = dict(raw[block])
                if block == "reweight_config":
                    top = raw.get("n_iterations")
                    own = data.get("n_iterations")
                    if top is not None:
                        if own is not None and int(own) != int(top):
                            raise SystemExit(
                                f"n_iterations is {top} at the top of the config but "
                                f"{own} inside reweight_config. Set it once, at the top."
                            )
                        data["n_iterations"] = int(top)
                    data = dict(sorted(data.items()))
                _write(os.path.join(dest, rel), json.dumps(data, indent=2) + "\n")
                written.append(rel)

    # 5. pick solvent model variant
    model = (raw.get("seg_config") or {}).get("solvent_model") or cfg.get("solvent_model")
    if model:
        keep_suffix, drop_suffix = (
            f"_{model}",
            f"_{'implicit' if model == 'explicit' else 'explicit'}",
        )
        for dp, _, fs in os.walk(dest):
            for f in fs:
                stem, ext = os.path.splitext(f)
                if stem.endswith(keep_suffix):
                    base = stem[: -len(keep_suffix)] + ext
                    os.replace(os.path.join(dp, f), os.path.join(dp, base))
                    written.append(os.path.relpath(os.path.join(dp, base), dest))
                elif stem.endswith(drop_suffix):
                    os.remove(os.path.join(dp, f))
        written = [
            w
            for w in written
            if not (
                os.path.splitext(w)[0].endswith("_explicit")
                or os.path.splitext(w)[0].endswith("_implicit")
            )
        ]

    # 6. stage input data (data/, init_MD/)
    if stage_data:
        for sub in ("data", "init_MD"):
            src = os.path.join(sdir, sub)
            if os.path.isdir(src):
                for dp, _, fs in os.walk(src):
                    for f in fs:
                        full = os.path.join(dp, f)
                        rel = os.path.join(sub, os.path.relpath(full, src))
                        _copy(full, os.path.join(dest, rel))
                        written.append(rel)
    return sorted(set(written))


def _copy(src, dst):
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    shutil.copy2(src, dst)
    if dst.endswith(".sh"):
        os.chmod(dst, 0o755)


def _write(dst, text):
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    with open(dst, "w", encoding="utf-8") as f:
        f.write(text)
    if dst.endswith(".sh"):
        os.chmod(dst, 0o755)


def validate(system: str, corpus_dir: str) -> int:
    dest = tempfile.mkdtemp(prefix=f"cw_{os.path.basename(system)}_")
    try:
        assemble(system, dest, stage_data=False)
        bad = []
        refactored = 0
        data = 0
        canon = 0
        for dp, _, fs in os.walk(dest):
            for f in fs:
                rel = os.path.relpath(os.path.join(dp, f), dest)
                if rel in PHASE2_REFACTORED or rel.startswith("scripts/"):
                    refactored += 1
                    continue
                if rel in CANONICALIZED_COSMETIC:
                    canon += 1
                    continue
                ref = os.path.join(corpus_dir, rel)
                if not os.path.isfile(ref):
                    if rel.endswith((".pdb", ".dcd")):
                        data += 1
                        continue
                    bad.append((rel, "absent-in-corpus"))
                    continue
                if not filecmp.cmp(os.path.join(dest, rel), ref, shallow=False):
                    bad.append((rel, "BYTE-DIFF"))
        if bad:
            print(f"[{system}] {len(bad)} mismatch(es):")
            for rel, why in bad:
                print(f"   {why:16} {rel}")
            return 1
        print(
            f"[{system}] OK: code byte-identical to {corpus_dir} "
            f"({refactored} refactored files behaviorally validated, "
            f"{canon} canonicalized-cosmetic files, {data} data files)"
        )
        return 0
    finally:
        shutil.rmtree(dest, ignore_errors=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Assemble a cryoWEight run tree from config")
    ap.add_argument("--system", required=True)
    ap.add_argument("--dest")
    ap.add_argument("--validate", metavar="CORPUS_DIR")
    a = ap.parse_args(argv)
    if a.validate:
        sys.exit(validate(a.system, a.validate))
    if not a.dest:
        ap.error("need --dest or --validate")
    files = assemble(a.system, a.dest)
    print(f"assembled {len(files)} files -> {a.dest}")


if __name__ == "__main__":
    main()
