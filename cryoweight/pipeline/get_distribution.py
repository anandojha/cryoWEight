"""Select target frames for synthetic image generation and resample by Boltzmann weight."""

import json

import mdtraj as md
import numpy as np
from scipy.ndimage import gaussian_filter

from ..cv import families as cv_families

CFG = {}


def load_config(path="reweight_config.json"):
    """Read the per-run configuration into the module global read by pipeline stages."""
    global CFG
    with open(path, encoding="utf-8") as handle:
        CFG = json.load(handle)
    return CFG


def _boltzmann_resample(
    sel_traj,
    x_sel,
    y_sel,
    out_boltz_dcd,
    kB,
    T,
    N_draw,
    nbins,
    sigma,
    x_range,
    y_range,
    hist_eps,
):
    """Smooth a 2D free energy estimate on selected frames and draw N_draw frames."""
    beta = 1.0 / (kB * T)
    H, x_edges, y_edges = np.histogram2d(
        x_sel, y_sel, bins=nbins, range=[x_range, y_range], density=True
    )
    F = -kB * T * np.log(H + hist_eps)
    F -= F.min()
    F_smooth = gaussian_filter(F, sigma=sigma)
    ix = np.clip(np.digitize(x_sel, x_edges) - 1, 0, nbins[0] - 1)
    iy = np.clip(np.digitize(y_sel, y_edges) - 1, 0, nbins[1] - 1)
    w = np.exp(-beta * F_smooth[ix, iy])
    w_sum = w.sum()
    if not np.isfinite(w_sum) or w_sum <= 0:
        print("[WARN] Invalid weights; skipping Boltzmann resample.")
        return
    w /= w_sum

    actual_n = min(int(N_draw), sel_traj.n_frames)
    if actual_n < int(N_draw):
        print(
            f"[WARNING] Requested {N_draw} frames, found {sel_traj.n_frames}; drawing {actual_n}."
        )
    if actual_n > 0 and out_boltz_dcd:
        chosen = np.random.choice(sel_traj.n_frames, size=actual_n, replace=False, p=w)
        sel_traj.slice(chosen).save_dcd(out_boltz_dcd)
        print(f"Saved {actual_n} Boltzmann-sampled frames to '{out_boltz_dcd}'")
    else:
        print("[INFO] No Boltzmann sample written (n_draw=0 or no output path).")


def select_distribution(
    traj_file,
    topology_file,
    out_sel_dcd,
    out_boltz_dcd,
    kB,
    T,
    N_draw,
    nbins,
    sigma,
    x_range,
    y_range,
    hist_eps,
    select_mode,
    cv_cfg,
    x_lower=None,
    x_upper=None,
    x_thresh=None,
    y_lower=None,
    y_upper=None,
):
    """Select frames by select_mode with the CV from cv_families, then draw N_draw by Boltzmann weight."""
    traj = md.load(traj_file, top=topology_file)
    reference = md.load(topology_file)
    if cv_cfg.get("cv_family") == "rmsd_rg":
        traj.superpose(reference)
        ca_idx = traj.topology.select(cv_cfg.get("cv_atom_selection", "name CA"))
        if ca_idx.size == 0:
            raise ValueError("No CA atoms found in topology.")

    cv = cv_families.cv_of(traj, reference, cv_cfg)
    x = cv[:, 0]
    y = cv[:, 1]

    if select_mode == "angle_window":
        mask = (x >= x_lower) & (x <= x_upper) & (y >= y_lower) & (y <= y_upper)
        tag = f"θNMP in [{x_lower}°, {x_upper}°] and θLID in [{y_lower}°, {y_upper}°]"
    elif select_mode == "thresh":
        mask = x >= x_thresh
        tag = f"RMSD >= {x_thresh} Å"
    elif select_mode == "window":
        if x_lower is None and x_upper is None:
            raise ValueError("mode='window' requires x_lower and/or x_upper")
        mask = np.ones_like(x, dtype=bool)
        if x_lower is not None:
            mask &= x >= x_lower
        if x_upper is not None:
            mask &= x <= x_upper
        tag = f"[window] RMSD in [{'-inf' if x_lower is None else x_lower}, {'+inf' if x_upper is None else x_upper}] Å"
    elif select_mode == "ge":
        if x_thresh is None:
            raise ValueError("mode='ge' requires x_thresh")
        mask = x >= x_thresh
        tag = f"[ge] RMSD >= {x_thresh} Å"
    elif select_mode == "le":
        if x_thresh is None:
            raise ValueError("mode='le' requires x_thresh")
        mask = x <= x_thresh
        tag = f"[le] RMSD <= {x_thresh} Å"
    else:
        raise ValueError("select_mode must be 'angle_window', 'thresh', 'window', 'ge', or 'le'")

    if not np.any(mask):
        print(f"[WARN] No frames match selection {tag}; nothing written.")
        return

    sel_traj = traj[mask]
    if out_sel_dcd:
        sel_traj.save_dcd(out_sel_dcd)
        print(f"Saved {sel_traj.n_frames} frames ({tag}) to '{out_sel_dcd}'")

    _boltzmann_resample(
        sel_traj,
        x[mask],
        y[mask],
        out_boltz_dcd,
        kB=kB,
        T=T,
        N_draw=N_draw,
        nbins=nbins,
        sigma=sigma,
        x_range=x_range,
        y_range=y_range,
        hist_eps=hist_eps,
    )


def main():
    """Run target distribution selection in the current directory."""
    select_distribution(
        traj_file=CFG["traj_file"],
        topology_file=CFG["topology_file"],
        out_sel_dcd=CFG["out_sel_dcd"],
        out_boltz_dcd=CFG["out_boltz_dcd"],
        kB=CFG["kB"],
        T=CFG["T"],
        N_draw=CFG["N_draw"],
        nbins=tuple(CFG["nbins"]),
        sigma=tuple(CFG.get("fes_sigma", (3, 1))),
        x_range=tuple(CFG["x_range"]),
        y_range=tuple(CFG["y_range"]),
        hist_eps=CFG["hist_eps"],
        select_mode=CFG["select_mode"],
        cv_cfg=CFG["cv_cfg"],
        x_lower=CFG.get("x_lower"),
        x_upper=CFG.get("x_upper"),
        x_thresh=CFG.get("x_thresh"),
        y_lower=CFG.get("y_lower"),
        y_upper=CFG.get("y_upper"),
    )


if __name__ == "__main__":
    load_config()
    main()
