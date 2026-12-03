"""WESTPA per-segment MD propagator reading seg_config.json."""

import json
import os
from pathlib import Path

from openmm import LangevinIntegrator, LangevinMiddleIntegrator, Platform
from openmm.app import DCDReporter, PDBFile, Simulation, StateDataReporter
from openmm.unit import kelvin, picoseconds

from build_system import load_or_build_system

cfg = json.load(open("seg_config.json"))
pdb = PDBFile(cfg["input_pdb"])

sys_xml = Path(os.environ.get("WEST_SIM_ROOT", ".")) / "common_files" / "system.xml"
system = load_or_build_system(pdb.topology, cfg, system_xml_path=sys_xml)


def _make_integrator():
    temp = float(cfg["temperature_K"]) * kelvin
    fric = float(cfg["friction_per_ps"]) / picoseconds
    dt = float(cfg["timestep_ps"]) * picoseconds
    kind = str(cfg.get("integrator", "LangevinIntegrator"))
    integ = (
        LangevinMiddleIntegrator(temp, fric, dt)
        if kind == "LangevinMiddleIntegrator"
        else LangevinIntegrator(temp, fric, dt)
    )
    integ.setRandomNumberSeed(RAND)
    return integ


integrator = _make_integrator()
try:
    platform = Platform.getPlatformByName(cfg.get("platform", "CUDA"))
except Exception:
    platform = Platform.getPlatformByName("CPU")

precision = cfg.get("precision")
props = {"Precision": str(precision)} if platform.getName() == "CUDA" and precision else {}
try:
    simulation = (
        Simulation(pdb.topology, system, integrator, platform, props)
        if props
        else Simulation(pdb.topology, system, integrator, platform)
    )
except Exception:
    simulation = Simulation(pdb.topology, system, _make_integrator(), Platform.getPlatformByName("CPU"))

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
