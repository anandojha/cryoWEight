"""OpenMM ForceField, System, Integrator, and Simulation builders."""

from pathlib import Path

from openmm import LangevinIntegrator, LangevinMiddleIntegrator, Platform, XmlSerializer
from openmm.app import CutoffNonPeriodic, ForceField, HBonds, PME, Simulation
from openmm.unit import kelvin, nanometer, picoseconds

_CONSTRAINTS = {"HBonds": HBonds, None: None, "None": None}


def build_forcefield(cfg):
    """Create an OpenMM ForceField from a forcefield list or ff_main and ff_solvent keys."""
    if "forcefield" in cfg and isinstance(cfg["forcefield"], (list, tuple)):
        return ForceField(*cfg["forcefield"])
    return ForceField(cfg["ff_main"], cfg["ff_solvent"])


def build_system(forcefield, topology, cfg):
    """Build an OpenMM System in the solvent model named in cfg."""
    cutoff = float(cfg["nonbonded_cutoff_nm"]) * nanometer
    constraints = _CONSTRAINTS[cfg.get("constraints", "HBonds")]
    model = cfg.get("solvent_model", "implicit")
    if model == "explicit":
        return forcefield.createSystem(
            topology,
            nonbondedMethod=PME,
            nonbondedCutoff=cutoff,
            constraints=constraints,
        )
    if model == "implicit":
        return forcefield.createSystem(
            topology,
            nonbondedMethod=CutoffNonPeriodic,
            constraints=constraints,
            nonbondedCutoff=cutoff,
            soluteDielectric=float(cfg.get("solute_dielectric", 1.0)),
            solventDielectric=float(cfg.get("solvent_dielectric", 78.5)),
        )
    raise ValueError(f"unknown solvent_model {model!r} (expected explicit|implicit)")


def load_or_build_system(topology, cfg, system_xml_path=None):
    """Deserialize a cached system.xml when present, otherwise build from ForceField."""
    if system_xml_path is not None:
        xml_path = Path(system_xml_path)
        if xml_path.is_file():
            return XmlSerializer.deserialize(xml_path.read_text())
    forcefield = build_forcefield(cfg)
    return build_system(forcefield, topology, cfg)


def make_integrator(cfg, default_kind="LangevinIntegrator", seed=None):
    """Construct a LangevinIntegrator or LangevinMiddleIntegrator from cfg."""
    temp = float(cfg.get("temperature_K", cfg.get("T", 300.0))) * kelvin
    fric = (
        float(cfg.get("friction_per_ps", cfg.get("integrator_friction_per_ps", 1.0))) / picoseconds
    )
    dt = float(cfg.get("timestep_ps", 0.002)) * picoseconds
    kind = str(cfg.get("integrator", default_kind))
    integ = (
        LangevinMiddleIntegrator(temp, fric, dt)
        if kind == "LangevinMiddleIntegrator"
        else LangevinIntegrator(temp, fric, dt)
    )
    if seed is not None:
        integ.setRandomNumberSeed(int(seed))
    return integ


def open_simulation(topology, system, cfg, default_integrator="LangevinIntegrator", seed=None):
    """Create an OpenMM Simulation on the requested platform with clean CPU fallback."""
    plat_name = str(cfg.get("platform", "CUDA"))
    precision = cfg.get("precision")
    integrator = make_integrator(cfg, default_kind=default_integrator, seed=seed)
    try:
        platform = Platform.getPlatformByName(plat_name)
    except Exception:
        platform = Platform.getPlatformByName("CPU")
    props = {"Precision": str(precision)} if platform.getName() == "CUDA" and precision else {}
    try:
        return (
            Simulation(topology, system, integrator, platform, props)
            if props
            else Simulation(topology, system, integrator, platform)
        )
    except Exception:
        fallback = make_integrator(cfg, default_kind=default_integrator, seed=seed)
        return Simulation(topology, system, fallback, Platform.getPlatformByName("CPU"))
