"""Unified likelihood dispatcher for synthetic cryo-EM, experimental cryo-EM, and CV targets.

Families selected by cfg["likelihood"]
- cryoem / synthetic_cryoem: squared L2 distance between synthetic particles and projections
- experimental_cryoem / real_cryoem / cryojax: marginalized CryoJAX log likelihood on RELION stacks
- cv: squared Euclidean distance in collective variable space to a target distribution

log_likelihood_of(ctx) is the unified interface returning (log_lik_mat, meta) with shape
(n_images, n_structures) in float64. distance_of(ctx) stays intact for synthetic and cv callers.
"""

import os

import mdtraj as md
import numpy as np

from ..cv import families as cv_families
from .experimental_cryoem import score_trajectory


def _plot_image_grid(images, path):
    """Grid of the first sixteen particles on a shared percentile intensity scale."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vmin, vmax = np.percentile(images, [1, 99])
    fig = plt.figure(figsize=(8, 8), dpi=500)
    for i in range(min(16, images.shape[0])):
        ax = fig.add_subplot(4, 4, i + 1)
        ax.imshow(images[i], cmap="gray", vmin=vmin, vmax=vmax)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=500, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)


def cryoem(ctx):
    """Squared image distance from each structure to each synthetic cryo-EM particle."""
    from .cryoER_core import (
        align_traj,
        approx_lmbd,
        calc_image_struc_distance,
        make_synthetic_images,
    )

    cfg, out = ctx["cfg"], ctx["output_directory"]
    rot_mats_image, ctfs, images = make_synthetic_images(
        top_image=ctx["reference_top"],
        traj_image=ctx["reference_traj"],
        outdir=out,
        n_pixel=cfg["n_pixel"],
        pixel_size=cfg["pixel_size"],
        sigma=cfg["sigma"],
        snr=cfg["snr"],
        n_image_per_struc=cfg["n_image_per_struc"],
        add_ctf=cfg["add_ctf"],
        defocus_min=cfg["defocus_min"],
        defocus_max=cfg["defocus_max"],
        device=ctx["device"],
        batch_size=cfg["batch_size"],
    )
    _plot_image_grid(images, os.path.join(out, "imgs_grid.png"))
    rot_mats_align = align_traj(
        top_image=ctx["reference_top"],
        traj_image=ctx["reference_traj"],
        top_struc=ctx["simulation_top"],
        traj_struc=ctx["simulation_traj"],
        outdir=os.path.join(out, ""),
        device=ctx["device"],
    )
    print("Shape of the rotation matrix: ", rot_mats_align.shape)
    scale = approx_lmbd(
        top_struc=ctx["simulation_top"],
        traj_struc=ctx["simulation_traj"],
        n_pixel=cfg["n_pixel"],
        pixel_size=cfg["pixel_size"],
        sigma=cfg["sigma"],
        signal_to_noise_ratio=cfg["snr"],
        add_ctf=cfg.get("add_ctf", True),
        defocus_min=cfg["defocus_min"],
        defocus_max=cfg["defocus_max"],
        n_image_per_struc=cfg.get("n_image_per_struc", 1),
        n_batch=cfg.get("n_batch", 10),
        device=ctx["device"],
    )
    print("Approximated lambda at SNR %.1e: %.3e" % (cfg["snr"], scale))
    calc_image_struc_distance(
        images=images,
        ctfs=ctfs,
        rot_mats_image=rot_mats_image,
        top_struc=ctx["simulation_top"],
        traj_struc=ctx["simulation_traj"],
        rotmat_struc_imgstruc="%s/rot_mats_struc_image.npy" % out,
        outdir=out,
        n_pixel=cfg["n_pixel"],
        pixel_size=cfg["pixel_size"],
        sigma=cfg["sigma"],
        snr=cfg["snr"],
        add_ctf=cfg.get("add_ctf", True),
        defocus_min=cfg["defocus_min"],
        defocus_max=cfg["defocus_max"],
        batch_size=cfg["batch_size"],
    )
    diff = np.load(
        out
        + "/diff_npix%d_ps%.2f_s%.1f_snr%.1E.npy"
        % (cfg["n_pixel"], cfg["pixel_size"], cfg["sigma"], cfg["snr"])
    )
    return diff, float(scale)


def squared_distance(a, b):
    """Squared Euclidean distance from every row of a to every row of b."""
    return ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=-1)


def _cv_target(ctx, struc_ref):
    """CV of the target basin taken from the converged trajectory by an RMSD window."""
    cfg = ctx["cfg"]
    target_dcd = os.path.join(ctx["data_dir"], cfg.get("traj_file", "image.dcd"))
    lo = float(cfg.get("cv_target_rmsd_lo", 4.0))
    hi = float(cfg.get("cv_target_rmsd_hi", 6.0))
    if os.path.exists(target_dcd):
        target_traj = md.load(target_dcd, top=ctx["reference_top"])
        pool = np.asarray(cv_families.cv_of(target_traj, struc_ref, cfg), dtype=float)
        sel = (pool[:, 0] >= lo) & (pool[:, 0] <= hi)
        if np.any(sel):
            print(
                f"Target: {int(sel.sum())} frames of {os.path.basename(target_dcd)} "
                f"with CA-RMSD in [{lo}, {hi}] A"
            )
            return pool[sel]
    target_traj = md.load(ctx["reference_traj"], top=ctx["reference_top"])
    print("Target: falling back to the selection in reference.dcd")
    return np.asarray(cv_families.cv_of(target_traj, struc_ref, cfg), dtype=float)


def cv(ctx):
    """Squared collective variable distance from each structure to each target frame."""
    cfg = ctx["cfg"]
    scale = float(cfg.get("cv_sigma", 0.6))
    struc_ref = md.load(ctx["simulation_top"])
    struc_traj = md.load(ctx["simulation_traj"], top=ctx["simulation_top"])
    cv_struct = np.asarray(cv_families.cv_of(struc_traj, struc_ref, cfg), dtype=float)
    cv_target = _cv_target(ctx, struc_ref)
    print(f"CV of structures shape: {cv_struct.shape}; CV of target shape: {cv_target.shape}")
    print(f"CV space bandwidth sigma_cv = {scale:.3f} A")
    return squared_distance(cv_struct, cv_target), scale


def experimental_cryoem(ctx):
    """Marginalized CryoJAX log-likelihood matrix (n_images, n_structures) on RELION particles."""
    cfg = ctx["cfg"]
    out = ctx["output_directory"]
    half = ctx.get("half", "half1")
    root = ctx.get("root") or ctx.get("data_dir") or "."
    out_npy = os.path.join(out, f"log_lik_{half}.npy")
    meta_json = os.path.join(out, f"score_meta_{half}.json")
    return score_trajectory(
        cfg=cfg,
        root=root,
        dcd=ctx["simulation_traj"],
        half=half,
        out_npy=out_npy,
        meta_json=meta_json,
        scorer_fn=ctx.get("scorer_fn"),
    )


FAMILIES = {
    "cryoem": cryoem,
    "synthetic_cryoem": cryoem,
    "cv": cv,
    "experimental_cryoem": experimental_cryoem,
    "real_cryoem": experimental_cryoem,
    "cryojax": experimental_cryoem,
}
EXPERIMENTAL_FAMILIES = {"experimental_cryoem", "real_cryoem", "cryojax"}
LABELS = {
    "cryoem": ("Image index", "L2 distance"),
    "synthetic_cryoem": ("Image index", "L2 distance"),
    "cv": ("Target index", "CV squared distance"),
    "experimental_cryoem": ("Particle index", "Marginalized log likelihood"),
    "real_cryoem": ("Particle index", "Marginalized log likelihood"),
    "cryojax": ("Particle index", "Marginalized log likelihood"),
}


def is_experimental(cfg):
    """True when cfg selects the experimental CryoJAX single-particle likelihood."""
    fam = str(cfg.get("likelihood", "cryoem")).strip().lower()
    return fam in EXPERIMENTAL_FAMILIES or "cryojax" in cfg


def distance_of(ctx):
    """Squared distance matrix and noise scale for distance-based likelihood families."""
    fam = ctx["cfg"].get("likelihood", "cryoem")
    if fam not in FAMILIES or fam in EXPERIMENTAL_FAMILIES:
        expected = [k for k in FAMILIES if k not in EXPERIMENTAL_FAMILIES]
        raise ValueError(f"unknown distance likelihood {fam!r} (expected {expected})")
    return FAMILIES[fam](ctx)


def log_likelihood_of(ctx):
    """Unified log-likelihood matrix of shape (n_images, n_structures) and metadata dict."""
    cfg = ctx["cfg"]
    fam = str(cfg.get("likelihood", "cryoem")).strip().lower()
    if fam in EXPERIMENTAL_FAMILIES:
        return experimental_cryoem(ctx)
    if fam in FAMILIES:
        diff, scale = FAMILIES[fam](ctx)
        # diff has shape (n_structures, n_images); transpose to (n_images, n_structures)
        ll = (-np.asarray(diff, dtype=np.float64) / (2.0 * float(scale) ** 2)).T
        return ll, {"family": fam, "scale": float(scale)}
    expected = list(FAMILIES) + sorted(EXPERIMENTAL_FAMILIES)
    raise ValueError(f"unknown likelihood {fam!r} (expected {expected})")


def labels_of(cfg):
    """Observation and distance axis labels for cfg["likelihood"]."""
    return LABELS[cfg.get("likelihood", "cryoem")]
