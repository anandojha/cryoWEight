"""Seeding MD that generates the initial trajectory from config.xml, config.json, or reweight_config.json."""

import json
import os
from pathlib import Path
import sys

from openmm import LocalEnergyMinimizer
from openmm.app import DCDReporter, Modeller, PDBFile, StateDataReporter
from openmm.unit import kilojoule_per_mole, nanometer

import build_system


def _load_cfg():
    for rel in ("../config.xml", "../config.json", "reweight_config.json", "../scripts/reweight_config.json"):
        if os.path.isfile(rel):
            if rel.endswith(".xml"):
                from cryoweight.config import configio

                return configio.read_xml(rel)["reweight_config"], None
            with open(rel, encoding="utf-8") as fh:
                data = json.load(fh)
            if "cryojax" in data or data.get("likelihood") in ("experimental_cryoem", "real_cryoem", "cryojax"):
                return None, (data, Path(rel).resolve().parent)
            return data, None
    raise FileNotFoundError("Expected ../config.xml, ../config.json, or reweight_config.json")


CFG, EXP_BUNDLE = _load_cfg()

if EXP_BUNDLE is not None:
    from cryoweight.md.init_md import run_init_md

    exp_cfg, exp_root = EXP_BUNDLE
    raw_open = Path(exp_cfg["inputs"]["open_pdb"])
    open_pdb = raw_open if raw_open.is_absolute() else (exp_root / raw_open).resolve()
    run_init_md(exp_cfg, Path.cwd(), input_pdb=open_pdb, seed=1)
    sys.exit(0)

pdb = PDBFile(CFG["input_pdb"])
forcefield = build_system.build_forcefield(CFG)
explicit = CFG["solvent_model"] == "explicit"
if explicit:
    modeller = Modeller(pdb.topology, pdb.positions)
    modeller.addSolvent(
        forcefield,
        model=CFG["water_model"],
        padding=float(CFG["solvent_padding_nm"]) * nanometer,
        neutralize=CFG["neutralize"],
    )
    topology = modeller.topology
    positions = modeller.positions
else:
    topology = pdb.topology
    positions = pdb.positions

system = build_system.build_system(forcefield, topology, CFG)
simulation = build_system.open_simulation(
    topology, system, CFG, default_integrator="LangevinIntegrator"
)
simulation.context.setPositions(positions)

LocalEnergyMinimizer.minimize(
    simulation.context,
    tolerance=CFG.get("minimize_tolerance_kj_nm", 10.0) * kilojoule_per_mole / nanometer,
    maxIterations=CFG.get("minimize_max_iterations", 10000),
)
minimized_positions = simulation.context.getState(getPositions=True).getPositions()
if explicit:
    box_vectors = system.getDefaultPeriodicBoxVectors()
    plain_box_vectors = [[float(v.x), float(v.y), float(v.z)] for v in box_vectors]
    topology.setPeriodicBoxVectors(plain_box_vectors)

with open(CFG["out_pdb"], "w", encoding="utf-8") as output:
    PDBFile.writeFile(topology, minimized_positions, output)

simulation.context.setPositions(minimized_positions)
simulation.reporters.append(
    StateDataReporter(
        CFG["out_log"],
        CFG["log_report_interval"],
        step=True,
        potentialEnergy=True,
        kineticEnergy=True,
        temperature=True,
        speed=True,
    )
)
simulation.reporters.append(DCDReporter(CFG["out_dcd"], CFG["dcd_report_interval"]))
simulation.step(CFG["n_steps"])
simulation.saveState(CFG["out_state"])
