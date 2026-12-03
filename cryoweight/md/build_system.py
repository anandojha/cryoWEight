"""Build an OpenMM System for explicit PME or implicit GB solvent."""

from pathlib import Path
from openmm import XmlSerializer
from openmm.app import ForceField, PME, CutoffNonPeriodic, HBonds
from openmm.unit import nanometer

_CONSTRAINTS = {"HBonds": HBonds, None: None, "None": None}


def build_forcefield(cfg):
    """Create an OpenMM ForceField from forcefield list or ff_main/ff_solvent keys."""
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
