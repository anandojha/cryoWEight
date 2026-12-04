"""Filter and renumber WESTPA basis states by an asymmetric progress coordinate band."""

import argparse
import json
import os
import shutil

import numpy as np

CFG = {}


def load_config(path="reweight_config.json"):
    """Read the per-run configuration into the module global."""
    global CFG
    with open(path, encoding="utf-8") as handle:
        CFG = json.load(handle)
    return CFG


def asymmetric_band_mask(coord, sigma_sign="+", n_sigma=1.0, band_side=None):
    """Boolean mask retaining the full tail on the steering side plus n_sigma on the opposite side."""
    arr = np.asarray(coord, dtype=np.float64)
    mu = float(np.mean(arr))
    sigma = float(np.std(arr))
    side = band_side or ("right" if sigma_sign == "+" else "left")
    if side == "right":
        mask = ((arr <= mu) & (arr >= mu - float(n_sigma) * sigma)) | (arr > mu)
    else:
        mask = (arr < mu) | ((arr >= mu) & (arr <= mu + float(n_sigma) * sigma))
    return mask, mu, sigma


def select_active_bstates(
    cv,
    weights,
    mass_cutoff=0.999,
    min_count=8,
    max_count=1000,
    asymmetric_filter=True,
    sigma_sign="-",
    filter_sigma=1.0,
):
    """Filter clusters by asymmetric collective variable band and cumulative reweighting mass."""
    d = np.asarray(cv[:, 0], dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    mu = float(np.mean(d))
    sigma = float(np.std(d))
    if asymmetric_filter and len(d) > int(min_count):
        if sigma_sign == "-":
            cutoff = mu + float(filter_sigma) * sigma
            mask = d <= cutoff
        else:
            cutoff = mu - float(filter_sigma) * sigma
            mask = d >= cutoff
        eligible = np.where(mask)[0]
        if len(eligible) < int(min_count):
            eligible = np.arange(len(d))
    else:
        cutoff = float("nan")
        eligible = np.arange(len(d))

    elig_w = w[eligible]
    elig_sum = float(elig_w.sum())
    if elig_sum > 0.0:
        elig_norm = elig_w / elig_sum
    else:
        elig_norm = np.full(len(eligible), 1.0 / len(eligible), dtype=np.float64)

    sub_order = np.argsort(elig_norm)[::-1]
    cum = np.cumsum(elig_norm[sub_order])
    n_mass = int(np.searchsorted(cum, mass_cutoff) + 1)
    n_keep = max(int(min_count), min(int(max_count), n_mass, len(eligible)))
    chosen = eligible[sub_order[:n_keep]]
    chosen_w = np.maximum(w[chosen], 1e-12)
    chosen_w = chosen_w / chosen_w.sum()
    filter_info = {
        "asymmetric_filter_enabled": bool(asymmetric_filter),
        "sigma_sign": str(sigma_sign),
        "cluster_cv0_mean": mu,
        "cluster_cv0_std": sigma,
        "filter_cv0_cutoff": float(cutoff),
        "n_before_filter": int(len(d)),
        "n_after_filter": int(len(eligible)),
        "filtered_out_em_mass": float(1.0 - elig_sum),
    }
    return chosen, chosen_w, filter_info


def restore_from_backup_if_exists(target_dir):
    backup_dir = f"{target_dir}_all"
    if os.path.isdir(target_dir) and os.path.isdir(backup_dir):
        print(f"Found both {target_dir} and {backup_dir}. Restoring backup.")
        shutil.rmtree(target_dir)
        shutil.copytree(backup_dir, target_dir)
    elif os.path.isdir(target_dir) and not os.path.isdir(backup_dir):
        print(f"Backing up {target_dir} to {backup_dir}")
        shutil.copytree(target_dir, backup_dir)
    elif not os.path.isdir(target_dir) and os.path.isdir(backup_dir):
        print(f"Restoring {target_dir} from {backup_dir}")
        shutil.copytree(backup_dir, target_dir)
    else:
        raise FileNotFoundError(f"Neither {target_dir} nor {backup_dir} found.")


def filter_and_rename_bstates(target_dir):
    pcoord_path = os.path.join(target_dir, "pcoord.init")
    pcoord = np.loadtxt(pcoord_path)
    if pcoord.ndim == 1:
        pcoord = pcoord[None, :]
    cv0 = pcoord[:, 0]
    sign = CFG.get("sigma_sign", "+")
    final_mask, mu, sigma = asymmetric_band_mask(
        cv0, sigma_sign=sign, n_sigma=1.0, band_side=CFG.get("band_side")
    )
    print(f"CV0 mean = {mu:.4f}, std = {sigma:.4f}")
    filtered_indices = np.where(final_mask)[0]
    print(f"Retained {len(filtered_indices)} of {len(cv0)} frames")
    pcoord_filtered = pcoord[filtered_indices]
    with open(os.path.join(target_dir, "bstates.txt")) as f:
        bstates = f.readlines()

    folder_list = sorted(f for f in os.listdir(target_dir) if f.isdigit())
    folder_width = len(folder_list[0]) if folder_list else 4
    for folder in folder_list:
        src = os.path.join(target_dir, folder)
        dst = os.path.join(target_dir, f"{folder}_")
        if not os.path.exists(dst):
            shutil.move(src, dst)

    existing = {
        f[:-1] for f in os.listdir(target_dir) if f.endswith("_") and f[:-1].isdigit()
    }
    filtered_with_folders = [
        (i, idx) for i, idx in enumerate(filtered_indices) if f"{idx:0{folder_width}d}" in existing
    ]
    if not filtered_with_folders:
        raise RuntimeError(f"No basis state folders matched filtered indices in {target_dir}")

    rows = [bstates[idx].strip().split() for _, idx in filtered_with_folders]
    probs = np.array([float(row[1]) for row in rows], dtype=np.float64)
    norm_probs = probs / np.sum(probs)
    width = max(4, len(str(len(filtered_with_folders) - 1)))

    new_pcoord = []
    updated_lines = []
    for new_idx, ((row_num, old_idx), prob) in enumerate(zip(filtered_with_folders, norm_probs)):
        old_folder = os.path.join(target_dir, f"{old_idx:0{folder_width}d}_")
        new_id = f"{new_idx:0{width}d}"
        shutil.move(old_folder, os.path.join(target_dir, new_id))
        new_pcoord.append(pcoord_filtered[row_num])
        updated_lines.append(f"{new_id} {prob:.32e} {new_id}\n")

    for leftover in os.listdir(target_dir):
        if leftover.endswith("_") and leftover[:-1].isdigit():
            shutil.rmtree(os.path.join(target_dir, leftover))

    np.savetxt(os.path.join(target_dir, "pcoord.init"), np.array(new_pcoord))
    with open(os.path.join(target_dir, "bstates.txt"), "w") as f:
        f.writelines(updated_lines)
    print("Finished filtering and renaming basis states.")


def main():
    parser = argparse.ArgumentParser(description="Filter and rename WESTPA basis states.")
    parser.add_argument("target_dir", nargs="?", default="bstates", help="Basis states directory")
    args = parser.parse_args()
    restore_from_backup_if_exists(args.target_dir)
    filter_and_rename_bstates(args.target_dir)


if __name__ == "__main__":
    load_config()
    main()
