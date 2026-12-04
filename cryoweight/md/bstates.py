"""Single-context OpenMM basis state preparation for WESTPA."""

import shutil
from pathlib import Path

import mdtraj as md
import numpy as np
from openmm import LocalEnergyMinimizer, XmlSerializer
from openmm.app import PDBFile
from openmm.unit import kelvin, kilojoule_per_mole, nanometer

from ..cv import families as cv_families
from .build_system import build_forcefield, build_system, open_simulation


def build_bstates_single_context(
    traj,
    chosen_indices,
    chosen_weights,
    topology_pdb,
    bstates_dir,
    cfg,
    reference_pdb=None,
):
    """Minimize and equilibrate selected frames in one OpenMM context for WESTPA basis states."""
    bstates_dir = Path(bstates_dir)
    if bstates_dir.exists():
        shutil.rmtree(bstates_dir)
    bstates_dir.mkdir(parents=True, exist_ok=True)

    md_cfg = cfg.get("md", cfg)
    rw_cfg = cfg.get("reweight", cfg)
    cv_cfg = cfg.get("cv", cfg)

    pdb = PDBFile(str(topology_pdb))
    sys_cfg = dict(md_cfg)
    if "solvent_model" not in sys_cfg:
        sys_cfg["solvent_model"] = cfg.get("solvent_model", "implicit")
    if "precision" not in sys_cfg:
        sys_cfg["precision"] = "mixed"
    ff = build_forcefield(sys_cfg)
    system = build_system(ff, pdb.topology, sys_cfg)
    sim = open_simulation(
        pdb.topology, system, sys_cfg, default_integrator="LangevinMiddleIntegrator"
    )

    min_iters = int(rw_cfg.get("bstate_minimize_max_iterations", 100))
    md_steps = int(rw_cfg.get("bstate_md_steps", 100))
    temp_k = float(md_cfg.get("temperature_K", md_cfg.get("T", 300.0))) * kelvin
    tol = float(rw_cfg.get("minimize_tolerance_kj_nm", 10.0)) * kilojoule_per_mole / nanometer
    ref_traj = md.load(str(reference_pdb or topology_pdb))
    width = max(4, len(str(max(0, len(chosen_indices) - 1))))

    pcoords = []
    bstate_lines = []
    for new_id, (cluster_idx, weight) in enumerate(zip(chosen_indices, chosen_weights)):
        tag = f"{new_id:0{width}d}"
        sub = bstates_dir / tag
        sub.mkdir(parents=True, exist_ok=True)
        sim.context.setPositions(traj.openmm_positions(int(cluster_idx)))
        if traj.unitcell_vectors is not None:
            vecs = traj.unitcell_vectors[int(cluster_idx)]
            sim.context.setPeriodicBoxVectors(vecs[0], vecs[1], vecs[2])
        LocalEnergyMinimizer.minimize(sim.context, tolerance=tol, maxIterations=min_iters)
        sim.context.setVelocitiesToTemperature(temp_k, 1000 + new_id)
        if md_steps > 0:
            sim.step(md_steps)
        sim.context.setStepCount(0)
        sim.context.setTime(0.0)
        state = sim.context.getState(getPositions=True, getVelocities=True, getParameters=True)
        (sub / "bstate.xml").write_text(XmlSerializer.serialize(state))

        xyz_nm = state.getPositions(asNumpy=True).value_in_unit(nanometer)
        frame_traj = md.Trajectory(np.asarray(xyz_nm, dtype=np.float32)[None, :, :], traj.topology)
        cv_val = np.asarray(cv_families.cv_of(frame_traj, ref_traj, cv_cfg), dtype=np.float64)[0]
        pcoords.append(cv_val)
        np.savetxt(sub / "pcoord.init", cv_val[None, :], fmt="%.6f")
        bstate_lines.append(f"{tag} {float(weight):.16e} {tag}\n")

    pcoords_arr = np.asarray(pcoords, dtype=np.float64)
    np.savetxt(bstates_dir / "pcoord.init", pcoords_arr, fmt="%.6f")
    (bstates_dir / "bstates.txt").write_text("".join(bstate_lines))
    return pcoords_arr
