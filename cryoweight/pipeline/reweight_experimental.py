"""Experimental CryoJAX ensemble reweighting round matching the Hsp90 protocol."""

from collections import defaultdict
import json
from pathlib import Path
import pickle
import time

import mdtraj as md
import numpy as np

from ..config.configio import resolve_path
from ..cv import families as cv_families
from ..likelihood.em import run_em_weights
from ..likelihood.experimental_cryoem import score_trajectory
from ..md.bstates import build_bstates_single_context
from ..we.anchor import compute_em_mab_anchor, write_em_bottleneck_file
from ..we.sample_bstates import select_active_bstates


def cluster_on_2d_grid(cv, dx, dy, seed=0):
    """Select one random representative frame per occupied (dx, dy) CV grid cell."""
    rng = np.random.default_rng(seed)
    ix = np.floor(cv[:, 0] / float(dx)).astype(int)
    iy = np.floor(cv[:, 1] / float(dy)).astype(int)

    cells = defaultdict(list)
    for frame_idx, (bx, by) in enumerate(zip(ix, iy)):
        cells[(int(bx), int(by))].append(int(frame_idx))

    rep_indices = []
    details = []
    for key in sorted(cells.keys()):
        members = cells[key]
        rep = int(rng.choice(members))
        rep_indices.append(rep)
        details.append({"bin": key, "rep": rep, "members": members, "count": len(members)})
    return rep_indices, details


def run_experimental_reweight_round(
    cfg,
    root,
    source_dcd,
    outdir,
    prev_reweight_dir=None,
    max_frames=None,
    seed=0,
    scorer_fn=None,
    sigma_strategy=None,
):
    """Run one experimental CryoJAX reweighting round, EM weight solve, anchor update, and basis-state build."""
    t0 = time.perf_counter()
    root = Path(root).resolve()
    outdir = Path(outdir).resolve()
    data_out = outdir / "output"
    bstates_dir = outdir / "bstates"
    data_out.mkdir(parents=True, exist_ok=True)

    inp = cfg["inputs"]
    rw = cfg["reweight"]
    cv_cfg = cfg["cv"]

    open_pdb = resolve_path(root, inp["open_pdb"])
    t_open = md.load(open_pdb)

    traj = md.load(str(source_dcd), top=open_pdb)
    if max_frames is not None and traj.n_frames > int(max_frames):
        stride = max(1, traj.n_frames // int(max_frames))
        traj = traj[::stride][: int(max_frames)]

    n_retained = 0
    if prev_reweight_dir and rw.get("retain_prev_bstates", True):
        prev_dcd = Path(prev_reweight_dir).resolve() / "output" / "active_bstates.dcd"
        if prev_dcd.is_file():
            prev_traj = md.load(str(prev_dcd), top=open_pdb)
            n_retained = int(prev_traj.n_frames)
            traj = md.join([prev_traj, traj])

    cv_all = cv_families.cv_of(traj, t_open, cv_cfg)
    dx = float(rw.get("cluster_bin_width_x", rw.get("cluster_bin_width_d_ntd", 0.5)))
    dy = float(rw.get("cluster_bin_width_y", rw.get("cluster_bin_width_twist", 0.5)))
    rep_indices, details = cluster_on_2d_grid(cv_all, dx=dx, dy=dy, seed=seed)
    sel_traj = traj.slice(rep_indices)
    sel_cv = cv_all[rep_indices]
    sel_dcd = data_out / "selected_frames.dcd"
    sel_traj.save_dcd(str(sel_dcd))
    np.save(data_out / "selected_cv.npy", sel_cv)
    np.save(data_out / "all_cv.npy", cv_all)
    with open(data_out / "merged_details.pkl", "wb") as fh:
        pickle.dump(details, fh)

    ll_npy = data_out / "log_lik_half1.npy"
    score_meta_json = data_out / "score_meta_half1.json"
    ll_mat, _ = score_trajectory(
        cfg=cfg,
        root=root,
        dcd=sel_dcd,
        half="half1",
        out_npy=ll_npy,
        meta_json=score_meta_json,
        scorer_fn=scorer_fn,
    )

    weights, em_info = run_em_weights(
        ll_mat,
        max_iterations=int(rw.get("em_iterations", 5000)),
        fw_tol=float(rw.get("fw_tol", 1e-4)),
    )
    np.savetxt(data_out / "rescaled_weights.txt", weights, fmt="%.16e")
    np.save(data_out / "rescaled_weights.npy", weights)

    with open(data_out / "mergd_bins_wght_rescld.txt", "w", encoding="utf-8") as fh:
        for entry, w_val in zip(details, weights):
            n_mem = max(1, len(entry["members"]))
            plain = {
                "Bin": (int(entry["bin"][0]), int(entry["bin"][1])),
                "Indices": [int(i) for i in entry["members"]],
                "Weights": [float(w_val) / n_mem] * n_mem,
            }
            fh.write(f"{plain}\n")

    x_bounds = rw.get("mab_x_bounds", rw.get("mab_d_bounds"))
    y_bounds = rw.get("mab_y_bounds", rw.get("mab_twist_bounds"))
    strategy = str(sigma_strategy or rw.get("sigma_strategy", "permissive"))
    anchor = compute_em_mab_anchor(
        sel_cv,
        weights,
        sigma_sign=str(rw.get("sigma_sign", "-")),
        sigma_strategy=strategy,
        x_bounds=tuple(x_bounds) if x_bounds is not None else None,
        y_bounds=tuple(y_bounds) if y_bounds is not None else None,
    )
    write_em_bottleneck_file(anchor, data_out / "bottleneck_coordinates.txt")

    chosen, chosen_w, filter_info = select_active_bstates(
        sel_cv,
        weights,
        mass_cutoff=float(rw.get("bstate_mass_cutoff", 0.999)),
        min_count=int(rw.get("bstate_min_count", 8)),
        max_count=int(rw.get("bstate_max_count", 1000)),
        asymmetric_filter=bool(rw.get("asymmetric_bstate_filter", True)),
        sigma_sign=str(rw.get("sigma_sign", "-")),
        filter_sigma=float(rw.get("asymmetric_filter_sigma", 1.0)),
    )
    sel_traj.slice(chosen).save_dcd(str(data_out / "active_bstates.dcd"))

    t_b0 = time.perf_counter()
    bstate_pcoords = build_bstates_single_context(
        sel_traj,
        chosen,
        chosen_w,
        open_pdb,
        bstates_dir,
        cfg,
        reference_pdb=open_pdb,
    )
    t_b1 = time.perf_counter()
    bstate_cv_drift = np.abs(bstate_pcoords - sel_cv[chosen])

    summary = {
        "source_dcd": str(Path(source_dcd).resolve()),
        "n_retained_parents": n_retained,
        "n_input_frames": int(traj.n_frames),
        "n_clusters": int(sel_traj.n_frames),
        "input_cv0_range": [float(cv_all[:, 0].min()), float(cv_all[:, 0].max())],
        "input_cv1_range": [float(cv_all[:, 1].min()), float(cv_all[:, 1].max())],
        "em": em_info,
        "anchor": anchor,
        "bstate_filter": filter_info,
        "n_bstates": int(len(chosen)),
        "bstate_captured_mass": float(weights[chosen].sum()),
        "bstate_cv0_range": [float(bstate_pcoords[:, 0].min()), float(bstate_pcoords[:, 0].max())],
        "bstate_cv1_range": [float(bstate_pcoords[:, 1].min()), float(bstate_pcoords[:, 1].max())],
        "bstate_max_cv_drift": [
            float(bstate_cv_drift[:, 0].max()),
            float(bstate_cv_drift[:, 1].max()),
        ],
        "bstate_build_seconds": float(t_b1 - t_b0),
        "total_round_reweight_seconds": float(time.perf_counter() - t0),
    }
    (data_out / "round_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
