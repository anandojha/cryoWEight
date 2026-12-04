"""Merge WESTPA segment trajectories in all-frames (synthetic) or last-frame (west.h5) mode."""

import argparse
import json
import os
import shutil
import tarfile
import tempfile
from pathlib import Path

import h5py
import mdtraj as md
import numpy as np
from tqdm import tqdm

from ..cv import families as cv_families
from .sample_bstates import asymmetric_band_mask

CFG = {}


def load_config(path="reweight_config.json"):
    """Read the per-run configuration into the module global."""
    global CFG
    with open(path, encoding="utf-8") as handle:
        CFG = json.load(handle)
    return CFG


def _safe_extractall(tar, path):
    """Extract regular files and directories safely inside path, skipping symlinks."""
    base = os.path.abspath(path)
    safe_members = []
    for member in tar.getmembers():
        if member.issym() or member.islnk():
            continue
        target = os.path.abspath(os.path.join(base, member.name))
        if target != base and not target.startswith(base + os.sep):
            raise ValueError(f"Unsafe tar member path: {member.name!r}")
        safe_members.append(member)
    tar.extractall(path=base, members=safe_members)


def extract_iteration(iter_num, traj_dir):
    itr_str = f"{iter_num:06d}"
    tar_path = os.path.join(traj_dir, f"{itr_str}.tar")
    if os.path.isfile(tar_path):
        with tarfile.open(tar_path, "r") as tar:
            _safe_extractall(tar, traj_dir)
        base = os.path.join(traj_dir, itr_str)
        if os.path.isdir(base):
            return base, True
        nested = os.path.join(traj_dir, itr_str, "traj_segs", itr_str)
        if os.path.isdir(nested):
            return nested, True
        nested2 = os.path.join(traj_dir, "traj_segs", itr_str)
        if os.path.isdir(nested2):
            return nested2, True
        raise FileNotFoundError(f"After extracting {tar_path}, no valid iteration folder found.")
    folder = os.path.join(traj_dir, itr_str)
    if os.path.isdir(folder):
        return folder, False
    raise FileNotFoundError(f"Missing iteration data: {tar_path} or {folder}")


def load_iteration_trajs(iter_folder, topology):
    seg_root = (
        os.path.join(iter_folder, "traj_segs")
        if os.path.isdir(os.path.join(iter_folder, "traj_segs"))
        else iter_folder
    )
    seg_dirs = sorted(d for d in os.listdir(seg_root) if os.path.isdir(os.path.join(seg_root, d)))
    trajs = []
    for seg in seg_dirs:
        seg_dcd = os.path.join(seg_root, seg, "seg.dcd")
        if os.path.isfile(seg_dcd):
            trajs.append(md.load(seg_dcd, top=topology))
    return trajs


def merge_westpa_last_frames(run_dir, top_pdb, seg_duration_us):
    """Merge the final frame of every completed WESTPA segment with west.h5 weights and pcoords."""
    run_dir = Path(run_dir).resolve()
    west_h5 = run_dir / "west.h5"
    if not west_h5.exists():
        raise FileNotFoundError(f"Missing {west_h5}")

    traj_root = run_dir / "traj_segs"
    frames = []
    weights = []
    pcoords = []
    iter_ids = []
    total_segments = 0

    with h5py.File(west_h5, "r") as h5:
        n_completed = int(h5.attrs["west_current_iteration"]) - 1
        iters = sorted(
            int(k.split("_")[1])
            for k in h5["iterations"].keys()
            if k.startswith("iter_") and 1 <= int(k.split("_")[1]) <= n_completed
        )
        with tempfile.TemporaryDirectory(prefix="cw_merge_") as tmp:
            for it in iters:
                grp = h5[f"iterations/iter_{it:08d}"]
                seg_index = grp["seg_index"][:]
                pcoord_arr = grp["pcoord"][:, -1, :]
                n_segs = len(seg_index)
                total_segments += n_segs

                iter_dir = traj_root / f"{it:06d}"
                iter_tar = traj_root / f"{it:06d}.tar"
                if iter_dir.is_dir():
                    for sid in range(n_segs):
                        dcd = iter_dir / f"{sid:06d}" / "seg.dcd"
                        if dcd.exists():
                            frames.append(md.load(str(dcd), top=str(top_pdb))[-1])
                            weights.append(float(seg_index["weight"][sid]))
                            pcoords.append(np.asarray(pcoord_arr[sid], dtype=np.float64))
                            iter_ids.append(it)
                elif iter_tar.is_file():
                    with tarfile.open(iter_tar, "r") as tf:
                        members = {m.name: m for m in tf.getmembers() if m.name.endswith("seg.dcd")}
                        for sid in range(n_segs):
                            suffix = f"{it:06d}/{sid:06d}/seg.dcd"
                            hit = next((m for k, m in members.items() if k.endswith(suffix)), None)
                            if hit is None:
                                continue
                            tmp_dcd = Path(tmp) / f"i{it}_s{sid}.dcd"
                            tmp_dcd.write_bytes(tf.extractfile(hit).read())
                            frames.append(md.load(str(tmp_dcd), top=str(top_pdb))[-1])
                            tmp_dcd.unlink()
                            weights.append(float(seg_index["weight"][sid]))
                            pcoords.append(np.asarray(pcoord_arr[sid], dtype=np.float64))
                            iter_ids.append(it)

    if not frames:
        raise RuntimeError(f"No segment DCD frames found under {traj_root}")

    merged = md.join(frames)
    out_dir = run_dir / "merged_WE"
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_dcd(str(out_dir / "traj_all.dcd"))
    np.save(out_dir / "we_weights.npy", np.asarray(weights, dtype=np.float64))
    np.save(out_dir / "pcoords.npy", np.asarray(pcoords, dtype=np.float64))
    np.save(out_dir / "iter_ids.npy", np.asarray(iter_ids, dtype=np.int32))

    summary = {
        "run_dir": str(run_dir),
        "n_we_iterations": len(iters),
        "total_segments": int(total_segments),
        "merged_frames": int(merged.n_frames),
        "sim_time_us": float(total_segments * seg_duration_us),
    }
    (out_dir / "merge_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    default_topology = os.path.join("common_files", CFG.get("cv_reference_pdb", "bstate.pdb"))
    default_end_iter = int(CFG["n_iterations"])
    parser = argparse.ArgumentParser(description="Merge WESTPA segment trajectories.")
    parser.add_argument("--traj_dir", default="traj_segs", help="Segment trajectory directory")
    parser.add_argument("--topology", default=default_topology, help="Reference topology PDB")
    parser.add_argument("--start_iter", type=int, default=1, help="First iteration index")
    parser.add_argument("--end_iter", type=int, default=default_end_iter, help="Last iteration index")
    parser.add_argument("--output", default="traj", help="Output trajectory prefix")
    parser.add_argument("--output_dir", default="merged_WE", help="Output directory")
    parser.add_argument(
        "--std_mult",
        "--std_left",
        "--std_right",
        dest="std_mult",
        type=float,
        default=1.0,
        help="Standard deviation multiplier retained opposite the steering direction",
    )
    args = parser.parse_args()

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    topo = md.load(args.topology)
    all_iters = []
    total_segs = 0
    n_iters = args.end_iter - args.start_iter + 1
    for idx, i in enumerate(tqdm(range(args.start_iter, args.end_iter + 1), desc="Iterations"), 1):
        folder, extracted = extract_iteration(i, args.traj_dir)
        trajs = load_iteration_trajs(folder, topo)
        seg_count = len(trajs)
        total_segs += seg_count
        print(
            f"Iteration {i}: loaded {seg_count} segment trajectories."
            f" Cumulative segments: {total_segs}."
            f" ({idx}/{n_iters} = {idx/n_iters*100:.1f}% complete)"
        )
        if extracted:
            top_dir = os.path.join(args.traj_dir, f"{i:06d}")
            if os.path.isdir(top_dir):
                shutil.rmtree(top_dir)
            elif os.path.isdir(folder):
                shutil.rmtree(folder)
            segs_dir = os.path.join(args.traj_dir, "traj_segs")
            if os.path.isdir(segs_dir):
                shutil.rmtree(segs_dir)
        all_iters.extend(trajs)
    if not all_iters:
        raise RuntimeError("No segment trajectories found across iterations.")

    print(f"\nMerging {len(all_iters)} segment trajectories into one trajectory.")
    combined = md.join(all_iters)
    print(f"Merged trajectory contains {combined.n_frames} frames.")
    out_prefix = os.path.splitext(args.output)[0]
    all_path = os.path.join(output_dir, f"{out_prefix}_all.dcd")
    combined.save_dcd(all_path)
    print(f"Saved full trajectory to {all_path}")

    cv = cv_families.cv_of(combined, topo, CFG)
    final_mask, mu, sigma = asymmetric_band_mask(
        cv[:, 0],
        sigma_sign=CFG.get("sigma_sign", "+"),
        n_sigma=args.std_mult,
        band_side=CFG.get("band_side"),
    )
    print(f"CV mean (mu) = {mu:.4f}, std (sigma) = {sigma:.4f}")
    filtered = combined[final_mask]
    print(f"Filtered trajectory contains {filtered.n_frames} frames")
    out_name = os.path.join(output_dir, f"{out_prefix}.dcd")
    filtered.save_dcd(out_name)
    print(f"Saved filtered DCD to {out_name}")


if __name__ == "__main__":
    load_config()
    main()
