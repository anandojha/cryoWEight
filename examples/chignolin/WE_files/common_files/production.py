"""WESTPA per-segment MD propagator reading seg_config.json."""

import json
import os
from pathlib import Path

from openmm.app import DCDReporter, PDBFile, StateDataReporter

from build_system import load_or_build_system, open_simulation

with open("seg_config.json") as fh:
    cfg = json.load(fh)

pdb = PDBFile(cfg["input_pdb"])
sys_xml = Path(os.environ.get("WEST_SIM_ROOT", ".")) / "common_files" / "system.xml"
system = load_or_build_system(pdb.topology, cfg, system_xml_path=sys_xml)
simulation = open_simulation(
    pdb.topology, system, cfg, default_integrator="LangevinIntegrator", seed=RAND
)

simulation.context.setPositions(pdb.positions)
simulation.loadState(cfg["restart_state"])
simulation.reporters.append(
    StateDataReporter(
        cfg["out_log"],
        cfg["log_report_interval"],
        step=True,
        potentialEnergy=True,
        kineticEnergy=True,
        temperature=True,
        speed=True,
    )
)
simulation.reporters.append(DCDReporter(cfg["out_dcd"], cfg["dcd_report_interval"]))
simulation.step(cfg["n_steps_per_segment"])
simulation.saveState(cfg["out_state"])
