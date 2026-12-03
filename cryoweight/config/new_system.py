"""Scaffold a new cryoWEight system config (synthetic XML or experimental CryoJAX JSON)."""

from __future__ import annotations

import argparse
import copy
import os

from . import configio
from .assemble import REPO_ROOT

BASE_FOR = {"explicit": "chignolin", "implicit": "ntl9"}
FF_DEFAULT = {
    "explicit": ("amber14-all.xml", "amber14/tip3p.xml"),
    "implicit": ("amber14-all.xml", "implicit/obc2.xml"),
}


def load_base(name):
    return configio.read_xml(os.path.join(REPO_ROOT, "systems", f"{name}.xml"))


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
        "runtime": {
            "cryojax_python": a.cryojax_python or "",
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
    return cfg


def scaffold(a) -> dict:
    if getattr(a, "likelihood", "cryoem") in ("experimental_cryoem", "real_cryoem", "cryojax"):
        return scaffold_experimental(a)

    cfg = copy.deepcopy(load_base(BASE_FOR[a.solvent]))
    rc, sc = cfg["reweight_config"], cfg["seg_config"]
    ff_main, ff_solvent = (a.ff_main, a.ff_solvent)
    if ff_main is None:
        ff_main, ff_solvent = FF_DEFAULT[a.solvent]

    for blk in (rc, sc):
        blk["solvent_model"] = a.solvent
        blk["ff_main"], blk["ff_solvent"] = ff_main, ff_solvent

    for blk in (rc, sc):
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
        rc["topology_file"] = rc["topology_analysis"] = cfg["topology_stripped"] = os.path.basename(
            a.topology_stripped
        )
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
        sc["n_steps_per_segment"] = int(round(a.tau_ps / float(sc["timestep_ps"])))

    cfg["ssh_host"] = a.ssh_host or cfg.get("ssh_host", "rusty")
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
                    "reference and topology CA atoms differ in ordering/identity; "
                    "mdtraj.rmsd would be invalid"
                )
        except Exception as e:
            print(f"[warn] could not check reference/topology atom order: {e}")
    if errs:
        raise SystemExit("Input validation failed:\n  - " + "\n  - ".join(errs))


def build_parser():
    p = argparse.ArgumentParser(description="Scaffold a new cryoWEight system from inputs")
    p.add_argument("--name", required=True)
    p.add_argument("--likelihood", default="cryoem", choices=["cryoem", "synthetic_cryoem", "cv", "experimental_cryoem"])
    p.add_argument("--input-pdb", required=True)
    p.add_argument("--topology-we", default=None)
    p.add_argument("--reference-pdb", default=None)
    p.add_argument("--topology-stripped")
    p.add_argument("--solvent", choices=["explicit", "implicit"], required=True)
    p.add_argument(
        "--cv",
        choices=["rmsd_rg", "adk_angles", "dimer_domain_twist", "hsp90_clamp_twist"],
        default="rmsd_rg",
    )
    p.add_argument("--cv-atom-selection", default="name CA")
    p.add_argument(
        "--resid-groups",
        type=lambda s: dict(kv.split("=") for kv in s.split(",")) if s else None,
        help="adk_angles only: nmp=35 to 55,core_nmp=...,core_lid=...,lid=...,core_lid_angle=...",
    )
    p.add_argument("--cv-range", nargs=4, type=float, metavar=("XMIN", "XMAX", "YMIN", "YMAX"))
    p.add_argument("--n-pixel", type=int)
    p.add_argument("--pixel-size", type=float)
    p.add_argument("--snr", type=float)
    p.add_argument("--sigma", type=float)
    p.add_argument("--n-iterations", type=int)
    p.add_argument("--tau-ps", type=float)
    p.add_argument("--ff-main")
    p.add_argument("--ff-solvent")
    p.add_argument("--ssh-host")
    p.add_argument("--sigma-sign", choices=["+", "-"])
    p.add_argument("--half1-star")
    p.add_argument("--half1-project-dir")
    p.add_argument("--half2-star")
    p.add_argument("--half2-project-dir")
    p.add_argument("--focus-mask")
    p.add_argument("--alignment-selection")
    p.add_argument("--band", nargs=2, type=float, metavar=("LOW_A", "HIGH_A"))
    p.add_argument("--likelihood-dof")
    p.add_argument("--data-sign", choices=["dark-on-light", "light-on-dark"])
    p.add_argument("--marginalize-c2", action="store_true")
    p.add_argument("--cryojax-python")
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    validate_inputs(a)
    cfg = scaffold(a)
    is_exp = a.likelihood in ("experimental_cryoem", "real_cryoem", "cryojax")
    ext = "json" if is_exp else "xml"
    out = os.path.join(REPO_ROOT, "systems", f"{a.name}.{ext}")
    configio.write_config(out, cfg)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
