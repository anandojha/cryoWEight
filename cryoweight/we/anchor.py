"""MAB anchor selection from prior histograms or EM posterior weights, and west.cfg patching."""

import re
from pathlib import Path
import numpy as np


def _sigma_levels(sigma_strategy):
    levels = {
        "permissive": [3, 2, 1],
        "moderate": [2, 1],
        "strict": [1],
    }
    if sigma_strategy not in levels:
        raise ValueError(f"Invalid SIGMA_STRATEGY: {sigma_strategy}")
    return levels[sigma_strategy]


def sigma_priority(sigma_strategy, sigma_sign):
    """Ordered sigma-level tags for the configured direction (+ or -)."""
    return [f"{sigma_sign}{n}σ" for n in _sigma_levels(sigma_strategy)]


def select_bottleneck_coords(bottleneck_file, sigma_strategy, sigma_sign):
    """Coordinates of the highest-priority available sigma level in bottleneck_coordinates.txt."""
    with open(bottleneck_file, encoding="utf-8") as handle:
        lines = handle.readlines()
    for sigma in sigma_priority(sigma_strategy, sigma_sign):
        for line in lines:
            parts = line.split("\t")
            label = parts[1].strip() if len(parts) >= 2 else line
            if label == sigma or label.startswith(f"{sigma} ") or (len(parts) < 2 and sigma in line):
                x, y = line.split()[-2:]
                x, y = f"{float(x):.2f}", f"{float(y):.2f}"
                print(f"Selected {sigma} coordinates [{x}, {y}]")
                return x, y
    have = [line.split("\t")[1] for line in lines if "\t" in line]
    raise RuntimeError(
        f"No {', '.join(sigma_priority(sigma_strategy, sigma_sign))} line in {bottleneck_file} "
        f"for strategy '{sigma_strategy}'. "
        f"Available rows: {have}. No bottleneck exists on the {sigma_sign} side."
    )


def patch_west_cfg_anchor(cfg_path, x, y):
    """Replace the MAB 'at: [...]' line of a west.cfg while preserving indentation."""
    path = Path(cfg_path)
    lines = path.read_text(encoding="utf-8").splitlines()
    x_str = x if isinstance(x, str) else f"{float(x):.2f}"
    y_str = y if isinstance(y, str) else f"{float(y):.2f}"
    for i, line in enumerate(lines):
        match = re.match(r"^(\s*)at:\s*\[", line)
        if match:
            lines[i] = f"{match.group(1)}at: [{x_str}, {y_str}]"
            break
    else:
        raise RuntimeError(f"no 'at: [...]' line to patch in {cfg_path}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def compute_em_mab_anchor(
    cv,
    weights,
    sigma_sign="-",
    sigma_strategy="permissive",
    x_bounds=None,
    y_bounds=None,
):
    """Select the posterior-weighted tail anchor along CV column 0, clamped to optional bounds."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    d = np.asarray(cv[:, 0], dtype=np.float64)
    phi = np.asarray(cv[:, 1], dtype=np.float64)
    mu_d = float(np.sum(w * d))
    mu_phi = float(np.sum(w * phi))
    sig_d = float(np.sqrt(max(1e-12, np.sum(w * (d - mu_d) ** 2))))
    sig_phi = float(np.sqrt(max(1e-12, np.sum(w * (phi - mu_phi) ** 2))))

    candidates = []
    for level in _sigma_levels(sigma_strategy):
        if sigma_sign == "-":
            tau = mu_d - float(level) * sig_d
            mask = d <= tau
            label = f"-{int(level)}σ"
        else:
            tau = mu_d + float(level) * sig_d
            mask = d >= tau
            label = f"+{int(level)}σ"
        if np.any(mask):
            idx = int(np.where(mask)[0][np.argmax(w[mask])])
            candidates.append(
                {
                    "label": label,
                    "sigma_level": float(level),
                    "tau_x": float(tau),
                    "cluster_idx": idx,
                    "raw_anchor": [float(d[idx]), float(phi[idx])],
                    "weight": float(w[idx]),
                }
            )

    if candidates:
        picked = candidates[0]
        idx = picked["cluster_idx"]
        tau = picked["tau_x"]
        selected_label = picked["label"]
    else:
        idx = int(np.argmin(d)) if sigma_sign == "-" else int(np.argmax(d))
        tau = mu_d - sig_d if sigma_sign == "-" else mu_d + sig_d
        selected_label = f"{sigma_sign}1σ_fallback"

    raw_x, raw_y = float(d[idx]), float(phi[idx])
    x_clamped = float(np.clip(raw_x, x_bounds[0], x_bounds[1])) if x_bounds is not None else raw_x
    y_clamped = float(np.clip(raw_y, y_bounds[0], y_bounds[1])) if y_bounds is not None else raw_y
    return {
        "sigma_strategy": str(sigma_strategy),
        "selected_label": selected_label,
        "weighted_mean_x": mu_d,
        "weighted_std_x": sig_d,
        "weighted_mean_y": mu_phi,
        "weighted_std_y": sig_phi,
        "tau_x": float(tau),
        "raw_anchor": [raw_x, raw_y],
        "clamped_anchor": [x_clamped, y_clamped],
        "anchor_cluster_idx": idx,
        "anchor_cluster_weight": float(w[idx]),
        "all_sigma_candidates": candidates,
    }


def write_em_bottleneck_file(anchor, path):
    """Write bottleneck_coordinates.txt in the tab-separated format read by the driver."""
    ax, ay = anchor["clamped_anchor"]
    lines = [
        f"1\tEM-Mean\t{anchor['weighted_mean_x']:.4f}\t{anchor['weighted_mean_y']:.4f}\n"
    ]
    row_i = 2
    for cand in anchor["all_sigma_candidates"]:
        cx, cy = cand["raw_anchor"]
        lines.append(f"{row_i}\t{cand['label']} (τ={cand['tau_x']:.2f})\t{cx:.4f}\t{cy:.4f}\n")
        row_i += 1
    lines.append(f"{row_i}\tSelected ({anchor['selected_label']})\t{ax:.4f}\t{ay:.4f}\n")
    Path(path).write_text("".join(lines), encoding="utf-8")
