"""Create a new cryoWEight system configuration (synthetic XML or experimental CryoJAX JSON)."""

from __future__ import annotations

import argparse
import copy
import os

from . import configio
from .assemble import RESOURCES_ROOT, get_repo_root

BASE_FOR = {"explicit": "chignolin", "implicit": "ntl9"}
FF_DEFAULT = {
    "explicit": ("amber14-all.xml", "amber14/tip3p.xml"),
    "implicit": ("amber14-all.xml", "implicit/obc2.xml"),
}


def load_base(name):
    """Load the base XML template for an explicit or implicit solvent system."""
    for path in (
        os.path.join(get_repo_root(), "examples", name, "config.xml"),
        os.path.join(RESOURCES_ROOT, "base_configs", f"{name}.xml"),
    ):
        if os.path.isfile(path):
            return configio.read_xml(path)
    raise SystemExit(
        f"Base config template {name!r} not found in examples/ or packaged resources. "
        "Set CRYOWEIGHT_ROOT to the cryoWEight checkout directory."
    )


def _set(d, key, val):
    if val is not None:
        d[key] = val


def scaffold_experimental(a) -> dict:
    """Build an experimental single-particle CryoJAX config.json dictionary."""
    ff_main = a.ff_main or "amber14-all.xml"
    ff_solvent = a.ff_solvent or (
        "amber14/tip3p.xml" if a.solvent == "explicit" else "implicit/gbn2.xml"
    )
    dt_ps = 0.002
    tau_ps = float(a.tau_ps or 100.0)
    seg_steps = int(round(tau_ps / dt_ps))
    cfg = {
        "project": a.name,
        "likelihood": "experimental_cryoem",
        "inputs": {
            "open_pdb": a.input_pdb,
            "closed_pdb_eval_only": a.reference_pdb or "",
            "half1_star": a.half1_star or "data/particles_half1.star",
            "half1_project_dir": a.half1_project_dir or "data/particles_half1/",
            "half2_star": a.half2_star or "",
            "half2_project_dir": a.half2_project_dir or "",
            "focus_mask": a.focus_mask or "",
        },
        "cv": {
            "family": a.cv,
            "alignment_selection": a.alignment_selection or "name CA",
        },
        "md": {
            "solvent_model": a.solvent,
            "forcefield": [ff_main, ff_solvent],
            "nonbonded_cutoff_nm": 1.6 if a.solvent == "implicit" else 1.0,
            "temperature_K": 300.0,
            "friction_per_ps": 1.0,
            "timestep_ps": dt_ps,
            "init_md_steps": 500000,
            "init_md_report_interval": 500,
            "seg_steps": seg_steps,
            "seg_dcd_interval": max(1, seg_steps // 2),
            "seg_log_interval": max(1, seg_steps // 5),
        },
        "cryojax": {
            "band": list(a.band) if a.band else [27.0, 10.0],
            "likelihood_dof": a.likelihood_dof or "auto",
            "atom_selection": "not element H",
            "data_sign": a.data_sign or "dark-on-light",
            "marginalize_c2": bool(a.marginalize_c2),
            "loads_envelope": False,
            "b_factors": True,
            "atomic_b_factor": 0.0,
            "centers_structures": False,
            "n_images_in_parallel": 500,
            "score_block_size": 25,
        },
        "reweight": {
            "cluster_bin_width_x": 0.5,
            "cluster_bin_width_y": 0.5,
            "em_iterations": 5000,
            "retain_prev_bstates": True,
            "asymmetric_bstate_filter": True,
            "asymmetric_filter_sigma": 1.0,
            "bstate_mass_cutoff": 0.999,
            "bstate_min_count": 8,
            "bstate_max_count": 1000,
            "bstate_minimize_max_iterations": 100,
            "bstate_md_steps": 100,
            "sigma_sign": a.sigma_sign or "-",
            "sigma_strategy": "permissive",
            "mab_x_bounds": [a.cv_range[0], a.cv_range[1]] if a.cv_range else [30.5, 59.5],
            "mab_y_bounds": [a.cv_range[2], a.cv_range[3]] if a.cv_range else [25.5, 64.5],
        },
        "we": {
            "max_total_iterations": int(a.n_iterations or 30),
            "bin_target_counts": 4,
            "segs_per_state": 2,
            "mab_nbins": [6, 6],
        },
    }
    if a.cryojax_python:
        cfg["runtime"] = {"cryojax_python": a.cryojax_python}
    return cfg


def scaffold(a) -> dict:
    """Build a synthetic XML or experimental CryoJAX JSON configuration dictionary."""
    likelihood = getattr(a, "likelihood", "cryoem")
    if likelihood in ("experimental_cryoem", "real_cryoem", "cryojax"):
        return scaffold_experimental(a)

    cfg = copy.deepcopy(load_base(BASE_FOR[a.solvent]))
    rc, sc = cfg["reweight_config"], cfg["seg_config"]
    default_main, default_solvent = FF_DEFAULT[a.solvent]
    ff_main = a.ff_main or default_main
    ff_solvent = a.ff_solvent or default_solvent

    rc["likelihood"] = likelihood
    for blk in (rc, sc):
        blk["solvent_model"] = a.solvent
        blk["ff_main"], blk["ff_solvent"] = ff_main, ff_solvent
        blk["cv_family"] = a.cv
        _set(blk, "cv_atom_selection", a.cv_atom_selection)

    rc["cv_cfg"] = (
        {"cv_family": "adk_angles", "resid_groups": a.resid_groups}
        if a.cv == "adk_angles"
        else {"cv_family": a.cv, "cv_atom_selection": a.cv_atom_selection}
    )
    if a.cv == "adk_angles":
        rc["resid_groups"] = sc["resid_groups"] = a.resid_groups

    ref = os.path.basename(a.reference_pdb)
    we_top = os.path.basename(a.topology_we)
    for blk in (rc, sc):
        blk["cv_reference_pdb"] = ref
    rc["input_pdb"] = os.path.basename(a.input_pdb)
    rc["topology_we"] = cfg["topology_explicit"] = we_top
    if a.topology_stripped:
        stripped = os.path.basename(a.topology_stripped)
        rc["topology_file"] = rc["topology_analysis"] = cfg["topology_stripped"] = stripped
    for stem in ("out_dcd", "out_log", "out_pdb", "out_state", "init_md_dcd"):
        ext = rc[stem].rsplit(".", 1)[-1]
        rc[stem] = f"{a.name}.{ext}"

    if a.cv_range:
        xmin, xmax, ymin, ymax = a.cv_range
        rc.update(
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax,
            x_range=[xmin, xmax],
            y_range=[ymin, ymax],
            bin_x_min=xmin,
            bin_x_max=xmax,
            bin_y_min=ymin,
            bin_y_max=ymax,
        )
        cfg["base_boundary_0"] = str([round(xmin + i * (xmax - xmin) / 11, 4) for i in range(12)])
        cfg["base_boundary_1"] = str([round(ymin + i * (ymax - ymin) / 11, 4) for i in range(12)])
        cfg["mab_at"] = str([round((xmin + xmax) / 2, 2), round((ymin + ymax) / 2, 2)])

    _set(rc, "n_pixel", a.n_pixel)
    _set(rc, "pixel_size", a.pixel_size)
    _set(rc, "snr", a.snr)
    _set(rc, "sigma", a.sigma)

    if a.n_iterations is not None:
        rc["n_iterations"] = cfg["n_iterations"] = a.n_iterations
    if a.tau_ps is not None:
        cfg["resampling_time_ps"] = a.tau_ps
        n_steps = int(round(a.tau_ps / float(sc["timestep_ps"])))
        sc["n_steps_per_segment"] = n_steps
        if int(sc.get("dcd_report_interval", n_steps)) > n_steps:
            sc["dcd_report_interval"] = max(1, n_steps // 2)

    cfg["ssh_host"] = a.ssh_host if a.ssh_host is not None else cfg.get("ssh_host", "")
    return cfg


def validate_inputs(a):
    errs = []
    is_exp = getattr(a, "likelihood", "cryoem") in ("experimental_cryoem", "real_cryoem", "cryojax")
    req_files = [a.input_pdb] if is_exp else [a.input_pdb, a.topology_we, a.reference_pdb]
    for f in req_files:
        if not f or not os.path.isfile(f):
            errs.append(f"input file not found: {f}")
    if a.cv == "adk_angles" and not a.resid_groups:
        errs.append("cv adk_angles requires --resid-groups")
    if (
        not is_exp
        and a.cv == "rmsd_rg"
        and a.reference_pdb
        and a.topology_we
        and os.path.isfile(a.reference_pdb)
        and os.path.isfile(a.topology_we)
    ):
        try:
            import mdtraj

            r = mdtraj.load(a.reference_pdb)
            t = mdtraj.load(a.topology_we)
            rs = [(at.name, at.residue.name) for at in r.topology.atoms if at.name == "CA"]
            ts = [(at.name, at.residue.name) for at in t.topology.atoms if at.name == "CA"]
            if rs and ts and rs != ts:
                errs.append(
                    "reference and topology CA atoms differ in ordering or identity; "
                    "mdtraj.rmsd would be invalid"
                )
        except Exception as e:
            print(f"[warn] could not check reference/topology atom order: {e}")
    if errs:
        raise SystemExit("Input validation failed:\n  - " + "\n  - ".join(errs))


def build_parser():
    p = argparse.ArgumentParser(description="Create a new cryoWEight system configuration")
    p.add_argument("--name", required=True, help="System identifier")
    p.add_argument(
        "--dest",
        default=".",
        help="Output directory for the generated configuration file (default current directory)",
    )
    p.add_argument(
        "--likelihood",
        default="cryoem",
        choices=["cryoem", "synthetic_cryoem", "cv", "experimental_cryoem"],
        help="Likelihood backend for ensemble reweighting",
    )
    p.add_argument("--input-pdb", required=True, help="Starting structure PDB")
    p.add_argument("--topology-we", default=None, help="Full topology PDB for WE propagation")
    p.add_argument("--reference-pdb", default=None, help="Reference structure PDB for CV or evaluation")
    p.add_argument("--topology-stripped", help="Solute-only topology PDB for analysis")
    p.add_argument("--solvent", choices=["explicit", "implicit"], required=True, help="Solvent model")
    p.add_argument(
        "--cv",
        choices=["rmsd_rg", "adk_angles", "dimer_domain_twist", "hsp90_clamp_twist"],
        default="rmsd_rg",
        help="Collective variable family",
    )
    p.add_argument("--cv-atom-selection", default="name CA", help="MDTraj atom selection for CV")
    p.add_argument(
        "--resid-groups",
        type=lambda s: dict(kv.split("=") for kv in s.split(",")) if s else None,
        help="adk_angles residue ranges as key=range pairs",
    )
    p.add_argument("--cv-range", nargs=4, type=float, metavar=("XMIN", "XMAX", "YMIN", "YMAX"), help="CV axis bounds")
    p.add_argument("--n-pixel", type=int, help="Synthetic cryo-EM image width in pixels")
    p.add_argument("--pixel-size", type=float, help="Synthetic cryo-EM pixel size in Angstrom")
    p.add_argument("--snr", type=float, help="Synthetic cryo-EM signal-to-noise ratio")
    p.add_argument("--sigma", type=float, help="Gaussian likelihood width")
    p.add_argument("--n-iterations", type=int, help="WESTPA iterations per reweighting round")
    p.add_argument("--tau-ps", type=float, help="WESTPA segment duration in picoseconds")
    p.add_argument("--ff-main", help="Primary OpenMM forcefield XML")
    p.add_argument("--ff-solvent", help="Solvent OpenMM forcefield XML")
    p.add_argument("--ssh-host", help="SSH host for remote SLURM submission")
    p.add_argument("--sigma-sign", choices=["+", "-"], help="Direction along CV0 for MAB anchor")
    p.add_argument("--half1-star", help="RELION STAR file for half1 CryoJAX particles")
    p.add_argument("--half1-project-dir", help="Particle stack directory for half1")
    p.add_argument("--half2-star", help="RELION STAR file for withheld half2 particles")
    p.add_argument("--half2-project-dir", help="Particle stack directory for half2")
    p.add_argument("--focus-mask", help="Optional 3D focus mask MRC file")
    p.add_argument("--alignment-selection", help="Atom selection for CTD rigid alignment")
    p.add_argument("--band", nargs=2, type=float, metavar=("LOW_A", "HIGH_A"), help="Fourier bandpass in Angstrom")
    p.add_argument("--likelihood-dof", help="Effective degrees of freedom or auto")
    p.add_argument("--data-sign", choices=["dark-on-light", "light-on-dark"], help="Experimental image contrast sign")
    p.add_argument("--marginalize-c2", action="store_true", help="Marginalize C2 dimer rotation in CryoJAX")
    p.add_argument("--cryojax-python", help="Path to Python binary in the CryoJAX environment")
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    validate_inputs(a)
    cfg = scaffold(a)
    is_exp = a.likelihood in ("experimental_cryoem", "real_cryoem", "cryojax")
    ext = "json" if is_exp else "xml"
    os.makedirs(a.dest, exist_ok=True)
    out = os.path.join(a.dest, f"{a.name}.{ext}")
    configio.write_config(out, cfg)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
