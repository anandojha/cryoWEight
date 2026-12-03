"""Seeding MD trajectory generation for implicit and explicit solvent systems."""

import json
import time
from pathlib import Path

from openmm import (
    LangevinIntegrator,
    LangevinMiddleIntegrator,
    LocalEnergyMinimizer,
    Platform,
    XmlSerializer,
)
from openmm.app import DCDReporter, Modeller, PDBFile, Simulation, StateDataReporter
from openmm.unit import kelvin, kilojoule_per_mole, nanometer, picoseconds

from .build_system import build_forcefield, build_system


def run_init_md(cfg, outdir, input_pdb=None, seed=1):
    """Run energy minimization and unbiased seeding MD, writing trajectory and summary JSON."""
    t0 = time.perf_counter()
    outdir = Path(outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    md_cfg = cfg.get("md", cfg)
    pdb_path = Path(input_pdb or md_cfg.get("input_pdb") or cfg["inputs"]["open_pdb"])
    pdb = PDBFile(str(pdb_path))

    sys_cfg = dict(md_cfg)
    if "solvent_model" not in sys_cfg:
        sys_cfg["solvent_model"] = cfg.get("solvent_model", "implicit")
    ff = build_forcefield(sys_cfg)
    explicit = sys_cfg["solvent_model"] == "explicit"

    if explicit:
        modeller = Modeller(pdb.topology, pdb.positions)
        modeller.addSolvent(
            ff,
            model=sys_cfg.get("water_model", "tip3p"),
            padding=float(sys_cfg.get("solvent_padding_nm", 1.2)) * nanometer,
            neutralize=bool(sys_cfg.get("neutralize", False)),
        )
        topology = modeller.topology
        positions = modeller.positions
    else:
        topology = pdb.topology
        positions = pdb.positions

    system = build_system(ff, topology, sys_cfg)
    temp = float(md_cfg.get("temperature_K", 300.0)) * kelvin
    fric = float(md_cfg.get("friction_per_ps", 1.0)) / picoseconds
    dt = float(md_cfg.get("timestep_ps", 0.002)) * picoseconds
    kind = str(md_cfg.get("integrator", "LangevinMiddleIntegrator"))
    integrator = (
        LangevinIntegrator(temp, fric, dt)
        if kind == "LangevinIntegrator"
        else LangevinMiddleIntegrator(temp, fric, dt)
    )
    integrator.setRandomNumberSeed(int(seed))

    plat_name = str(md_cfg.get("platform", "CUDA"))
    precision = md_cfg.get("precision", "mixed")
    try:
        platform = Platform.getPlatformByName(plat_name)
    except Exception:
        platform = Platform.getPlatformByName("CPU")
    props = {"Precision": str(precision)} if platform.getName() == "CUDA" and precision else {}
    try:
        sim = (
            Simulation(topology, system, integrator, platform, props)
            if props
            else Simulation(topology, system, integrator, platform)
        )
    except Exception:
        integrator = (
            LangevinIntegrator(temp, fric, dt)
            if kind == "LangevinIntegrator"
            else LangevinMiddleIntegrator(temp, fric, dt)
        )
        integrator.setRandomNumberSeed(int(seed))
        sim = Simulation(topology, system, integrator, Platform.getPlatformByName("CPU"))

    sim.context.setPositions(positions)
    tol = float(md_cfg.get("minimize_tolerance_kj_nm", 10.0)) * kilojoule_per_mole / nanometer
    LocalEnergyMinimizer.minimize(
        sim.context,
        tolerance=tol,
        maxIterations=int(md_cfg.get("minimize_max_iterations", 10000)),
    )
    min_pos = sim.context.getState(getPositions=True).getPositions()
    if explicit:
        box_vectors = system.getDefaultPeriodicBoxVectors()
        topology.setPeriodicBoxVectors(
            [[float(v.x), float(v.y), float(v.z)] for v in box_vectors]
        )

    stem = str(cfg.get("project", "init"))
    out_pdb = outdir / str(md_cfg.get("out_pdb", f"{stem}_minimized.pdb"))
    out_dcd = outdir / str(md_cfg.get("out_dcd", md_cfg.get("init_md_dcd", f"{stem}.dcd")))
    out_log = outdir / str(md_cfg.get("out_log", f"{stem}.log"))
    out_xml = outdir / str(md_cfg.get("out_state", f"{stem}.xml"))

    with open(out_pdb, "w") as fh:
        PDBFile.writeFile(topology, min_pos, fh)

    sim.context.setPositions(min_pos)
    sim.context.setVelocitiesToTemperature(temp, int(seed))

    n_steps = int(md_cfg.get("init_md_steps", md_cfg.get("n_steps", 500000)))
    dcd_int = int(md_cfg.get("init_md_report_interval", md_cfg.get("dcd_report_interval", 500)))
    log_int = int(md_cfg.get("log_report_interval", dcd_int))

    sim.reporters.append(DCDReporter(str(out_dcd), dcd_int))
    sim.reporters.append(
        StateDataReporter(
            str(out_log),
            log_int,
            step=True,
            potentialEnergy=True,
            kineticEnergy=True,
            temperature=True,
            speed=True,
        )
    )
    sim.step(n_steps)
    state = sim.context.getState(getPositions=True, getVelocities=True, getParameters=True)
    out_xml.write_text(XmlSerializer.serialize(state))

    elapsed = time.perf_counter() - t0
    sim_us = n_steps * float(md_cfg.get("timestep_ps", 0.002)) * 1e-6
    meta = {
        "steps": n_steps,
        "sim_time_us": sim_us,
        "wall_seconds": elapsed,
        "us_per_day": sim_us / max(elapsed / 86400.0, 1e-12),
        "out_dcd": str(out_dcd),
        "out_pdb": str(out_pdb),
    }
    (outdir / "init_md_summary.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta
