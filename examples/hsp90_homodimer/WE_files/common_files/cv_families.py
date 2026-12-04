"""Collective variable families selected by cfg["cv_family"].

Built-in families
- rmsd_rg: CA RMSD to reference and radius of gyration in Angstrom
- adk_angles: NMP and LID opening angles in degrees
- dimer_domain_twist (alias hsp90_clamp_twist): NTD centroid separation (Angstrom)
  and interprotomer NTD-MD-MD-NTD twist dihedral angle (degrees)
- custom: "module.path:function" returning an (n_frames, 2) array
"""

import importlib
import numpy as np
import mdtraj


def _select(reference, cfg):
    return reference.topology.select(cfg.get("cv_atom_selection", "name CA"))


def rmsd_rg_traj(traj, reference, cfg):
    """CA RMSD to the reference and radius of gyration in Angstrom, one row per frame."""
    atom_indices = _select(reference, cfg)
    rmsd = np.asarray(mdtraj.rmsd(traj, reference, atom_indices=atom_indices)) * 10
    rg = np.asarray(mdtraj.compute_rg(traj.atom_slice(atom_indices))) * 10
    return np.column_stack((rmsd, rg))


def rmsd_rg(parent, seg, reference, cfg):
    """Collective variables for one segment over the parent frame then segment frames."""
    # Computed separately and stacked because mdtraj refuses to join trajectories when
    # one carries a unitcell and the other does not (implicit solvent restart states).
    return np.vstack((rmsd_rg_traj(parent, reference, cfg), rmsd_rg_traj(seg, reference, cfg)))


def _calculate_angles(traj, indices1, indices2, indices3):
    """Angle in degrees at the second centroid, one value per frame."""
    center1 = traj.xyz[:, indices1, :].mean(axis=1)
    center2 = traj.xyz[:, indices2, :].mean(axis=1)
    center3 = traj.xyz[:, indices3, :].mean(axis=1)
    vec1 = center1 - center2
    vec2 = center3 - center2
    dot_product = np.sum(vec1 * vec2, axis=1)
    norm1 = np.linalg.norm(vec1, axis=1)
    norm2 = np.linalg.norm(vec2, axis=1)
    cos_angle = np.clip(dot_product / (norm1 * norm2), -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))


def adk_angles_traj(traj, reference, cfg):
    """NMP and LID opening angles in degrees, one row per frame."""
    g = cfg["resid_groups"]
    sel = lambda spec: reference.topology.select(f"name CA and resid {spec}")
    nmp_ca = sel(g["nmp"])
    core_nmp_ca = sel(g["core_nmp"])
    core_lid_ca = sel(g["core_lid"])
    lid_ca = sel(g["lid"])
    core_lid_angle_ca = sel(g["core_lid_angle"])
    theta_nmp = _calculate_angles(traj, core_lid_ca, core_nmp_ca, nmp_ca)
    theta_lid = _calculate_angles(traj, core_lid_angle_ca, core_lid_ca, lid_ca)
    return np.column_stack((theta_nmp, theta_lid))


def adk_angles(parent, seg, reference, cfg):
    """Domain angles for one segment over the parent frame then segment frames."""
    return np.vstack(
        (adk_angles_traj(parent, reference, cfg), adk_angles_traj(seg, reference, cfg))
    )


def _dimer_domain_cfg(cfg):
    if not cfg:
        return {}
    if isinstance(cfg.get("cv"), dict):
        return cfg["cv"]
    return cfg


def _domain_indices(top, ntd=(15, 225), mid=(283, 617), ctd=(618, 698)):
    ntd_a = top.select(f"chainid 0 and name CA and resSeq {ntd[0]} to {ntd[1]}")
    ntd_b = top.select(f"chainid 1 and name CA and resSeq {ntd[0]} to {ntd[1]}")
    mid_a = top.select(f"chainid 0 and name CA and resSeq {mid[0]} to {mid[1]}")
    mid_b = top.select(f"chainid 1 and name CA and resSeq {mid[0]} to {mid[1]}")
    ctd_a = top.select(f"chainid 0 and name CA and resSeq {ctd[0]} to {ctd[1]}")
    ctd_b = top.select(f"chainid 1 and name CA and resSeq {ctd[0]} to {ctd[1]}")
    for name, idx in (
        ("ntd_a", ntd_a),
        ("ntd_b", ntd_b),
        ("mid_a", mid_a),
        ("mid_b", mid_b),
        ("ctd_a", ctd_a),
        ("ctd_b", ctd_b),
    ):
        if len(idx) == 0:
            raise ValueError(f"Empty atom selection for {name}")
    return ntd_a, ntd_b, mid_a, mid_b, ctd_a, ctd_b


def dimer_domain_twist_traj(traj, reference, cfg=None):
    """Symmetry-invariant homodimer NTD centroid separation (Angstrom) and twist angle (deg)."""
    cv_cfg = _dimer_domain_cfg(cfg)
    ntd = (int(cv_cfg.get("ntd_res_min", 15)), int(cv_cfg.get("ntd_res_max", 225)))
    mid = (int(cv_cfg.get("md_res_min", 283)), int(cv_cfg.get("md_res_max", 617)))
    ctd = (int(cv_cfg.get("ctd_res_min", 618)), int(cv_cfg.get("ctd_res_max", 698)))
    ntd_a_i, ntd_b_i, mid_a_i, mid_b_i, _, _ = _domain_indices(traj.topology, ntd, mid, ctd)

    ntd_a = traj.xyz[:, ntd_a_i, :].mean(axis=1) * 10.0
    ntd_b = traj.xyz[:, ntd_b_i, :].mean(axis=1) * 10.0
    mid_a = traj.xyz[:, mid_a_i, :].mean(axis=1) * 10.0
    mid_b = traj.xyz[:, mid_b_i, :].mean(axis=1) * 10.0

    d_ntd = np.linalg.norm(ntd_a - ntd_b, axis=-1)

    b0 = -(mid_a - ntd_a)
    b1 = mid_b - mid_a
    b2 = ntd_b - mid_b
    b1_norm = b1 / np.linalg.norm(b1, axis=-1, keepdims=True)
    v = b0 - np.sum(b0 * b1_norm, axis=-1, keepdims=True) * b1_norm
    w = b2 - np.sum(b2 * b1_norm, axis=-1, keepdims=True) * b1_norm
    phi_twist = np.degrees(
        np.arctan2(np.sum(np.cross(b1_norm, v) * w, axis=-1), np.sum(v * w, axis=-1))
    )
    return np.column_stack((d_ntd, phi_twist)).astype(np.float64)


def dimer_domain_twist(parent, seg, reference, cfg=None):
    """Homodimer separation and twist for one segment over parent then segment frames."""
    return np.vstack(
        (
            dimer_domain_twist_traj(parent, reference, cfg),
            dimer_domain_twist_traj(seg, reference, cfg),
        )
    )


def compute_ctd_aligned_rmsd(traj, ref, alignment_selection="name CA and resSeq 618 to 698"):
    """Full CA RMSD in Angstrom after superposing on the C-terminal alignment domain."""
    ca = traj.topology.select("name CA")
    ctd = traj.topology.select(alignment_selection)
    aligned = mdtraj.Trajectory(traj.xyz.copy(), traj.topology)
    aligned.superpose(ref, frame=0, atom_indices=ctd)
    diff = aligned.xyz[:, ca, :] - ref.xyz[0, ca, :]
    return np.sqrt(np.mean(np.sum(diff**2, axis=-1), axis=-1)) * 10.0


def compute_max_domain_bend(traj, ref, cv_cfg=None):
    """Maximum per-domain internal CA RMSD in Angstrom relative to ref."""
    cv_cfg = _dimer_domain_cfg(cv_cfg)
    ntd = (int(cv_cfg.get("ntd_res_min", 15)), int(cv_cfg.get("ntd_res_max", 225)))
    mid = (int(cv_cfg.get("md_res_min", 283)), int(cv_cfg.get("md_res_max", 617)))
    ctd = (int(cv_cfg.get("ctd_res_min", 618)), int(cv_cfg.get("ctd_res_max", 698)))
    groups = _domain_indices(traj.topology, ntd, mid, ctd)
    bends = [mdtraj.rmsd(traj, ref, frame=0, atom_indices=idx) * 10.0 for idx in groups]
    return np.max(np.stack(bends, axis=1), axis=1)


TRAJ_FAMILIES = {
    "rmsd_rg": rmsd_rg_traj,
    "adk_angles": adk_angles_traj,
    "dimer_domain_twist": dimer_domain_twist_traj,
    "hsp90_clamp_twist": dimer_domain_twist_traj,
}

FAMILIES = {
    "rmsd_rg": rmsd_rg,
    "adk_angles": adk_angles,
    "dimer_domain_twist": dimer_domain_twist,
    "hsp90_clamp_twist": dimer_domain_twist,
}


def _resolve_custom_cv(spec):
    mod_name, func_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    return getattr(mod, func_name)


def cv_of(traj, reference, cfg):
    """Collective variables of every frame as an array of shape (n_frames, 2)."""
    fam = cfg.get("cv_family") or cfg.get("family") or (cfg.get("cv") or {}).get("family")
    if isinstance(fam, str) and ":" in fam:
        return np.asarray(_resolve_custom_cv(fam)(traj, reference, cfg), dtype=np.float64)
    if fam not in TRAJ_FAMILIES:
        raise ValueError(f"unknown cv_family {fam!r} (expected {list(TRAJ_FAMILIES)})")
    return TRAJ_FAMILIES[fam](traj, reference, cfg)


def compute(parent, seg, reference, cfg):
    """Collective variables for one segment, called by the cv.py staged into each run directory."""
    fam = cfg.get("cv_family") or cfg.get("family") or (cfg.get("cv") or {}).get("family")
    if isinstance(fam, str) and ":" in fam:
        fn = _resolve_custom_cv(fam)
        return np.vstack(
            (
                np.asarray(fn(parent, reference, cfg), dtype=np.float64),
                np.asarray(fn(seg, reference, cfg), dtype=np.float64),
            )
        )
    if fam not in FAMILIES:
        raise ValueError(f"unknown cv_family {fam!r} (expected {list(FAMILIES)})")
    return FAMILIES[fam](parent, seg, reference, cfg)
