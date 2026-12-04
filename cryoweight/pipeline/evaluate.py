"""Evaluate a completed experimental cryoWEight round on structural metrics and withheld half2."""

import argparse
import json
from pathlib import Path

import mdtraj as md
import numpy as np
from scipy.special import logsumexp

from ..config.configio import resolve_path
from ..cv import families as cv_families
from ..likelihood.experimental_cryoem import score_trajectory


def evaluate_round(cfg, root, reweight_dir, score_half2=False, scorer_fn=None):
    """Compute ESS, weighted CV and RMSD summaries, and optional withheld half2 log likelihood."""
    root = Path(root).resolve()
    rw_dir = Path(reweight_dir).resolve()
    out_dir = rw_dir / "output"

    inp = cfg.get("inputs", cfg)
    cv_cfg = cfg.get("cv", cfg)
    open_pdb = resolve_path(root, inp["open_pdb"])
    t_open = md.load(open_pdb)

    sel_dcd = out_dir / "selected_frames.dcd"
    traj = md.load(str(sel_dcd), top=open_pdb)
    w_npy = out_dir / "rescaled_weights.npy"
    w = np.load(w_npy) if w_npy.is_file() else np.loadtxt(out_dir / "rescaled_weights.txt")
    w = np.asarray(w, dtype=np.float64)
    w = w / w.sum()

    cv = cv_families.cv_of(traj, t_open, cv_cfg)
    top_idx = int(np.argmax(w))

    result = {
        "reweight_dir": str(rw_dir),
        "n_clusters": int(traj.n_frames),
        "ess": float(1.0 / np.sum(w**2)),
        "cv0_weighted_mean": float(np.sum(w * cv[:, 0])),
        "cv0_min": float(cv[:, 0].min()),
        "cv1_weighted_mean": float(np.sum(w * cv[:, 1])),
        "cv1_min": float(cv[:, 1].min()),
        "top_weight_value": float(w[top_idx]),
    }

    closed_raw = inp.get("closed_pdb_eval_only")
    if closed_raw:
        closed_pdb = resolve_path(root, closed_raw)
        if Path(closed_pdb).is_file():
            t_closed = md.load(closed_pdb)
            align_sel = cv_cfg.get("alignment_selection", "name CA")
            rmsd_cl = cv_families.compute_ctd_aligned_rmsd(traj, t_closed, align_sel)
            result["rmsd_closed_weighted_mean"] = float(np.sum(w * rmsd_cl))
            result["rmsd_closed_min"] = float(rmsd_cl.min())
            result["rmsd_closed_top_weight"] = float(rmsd_cl[top_idx])

    fam = str(cv_cfg.get("family") or cv_cfg.get("cv_family") or "")
    if fam in ("dimer_domain_twist", "hsp90_clamp_twist"):
        dom_bend = cv_families.compute_max_domain_bend(traj, t_open, cv_cfg)
        result["domain_bend_weighted_mean"] = float(np.sum(w * dom_bend))
        result["domain_bend_max"] = float(dom_bend.max())

    if score_half2:
        ll2_npy = out_dir / "log_lik_half2.npy"
        if ll2_npy.is_file():
            ll2 = np.load(ll2_npy)
        else:
            ll2, _ = score_trajectory(
                cfg=cfg,
                root=root,
                dcd=sel_dcd,
                half="half2",
                out_npy=ll2_npy,
                meta_json=out_dir / "score_meta_half2.json",
                scorer_fn=scorer_fn,
            )
        ens_ll2 = logsumexp(ll2 + np.log(np.maximum(w, 1e-300))[None, :], axis=1)
        result["half2_marginal_ll_mean"] = float(ens_ll2.mean())

        cache_path = root / "eval_cache" / "ll_open_half2.npy"
        legacy_path = root / "phase0_check" / "ll_open_half2.npy"
        if cache_path.is_file():
            ll2_open = np.load(cache_path)[:, 0]
        elif legacy_path.is_file():
            ll2_open = np.load(legacy_path)[:, 0]
        else:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            ll2_open_mat, _ = score_trajectory(
                cfg=cfg,
                root=root,
                pdbs=[open_pdb],
                half="half2",
                out_npy=cache_path,
                skip_align=True,
                scorer_fn=scorer_fn,
            )
            ll2_open = ll2_open_mat[:, 0]
        result["half2_prefer_over_open_fraction"] = float(np.mean(ens_ll2 > ll2_open))
        result["half2_gain_over_open_nats"] = float(np.mean(ens_ll2 - ll2_open))

    (out_dir / "eval_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate a completed cryoWEight reweight round")
    parser.add_argument("--config", required=True, help="Path to system config.json")
    parser.add_argument("--reweight-dir", required=True, help="Completed reweight_runN directory")
    parser.add_argument(
        "--score-half2",
        action="store_true",
        help="Score selected structures against withheld half2 particles",
    )
    args = parser.parse_args(argv)

    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text())
    result = evaluate_round(
        cfg=cfg,
        root=cfg_path.parent,
        reweight_dir=args.reweight_dir,
        score_half2=args.score_half2,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
