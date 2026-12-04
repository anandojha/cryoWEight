"""Experimental single particle cryo-EM likelihood via CryoJAX and RELION star files.

Pure-NumPy alignment, Fourier bandpass, and marginalized Gaussian loss helpers can be
imported without JAX. CryoJAX, JAX, Equinox, and CryoSPAX are imported lazily inside the
image likelihood path or invoked in an isolated Python environment via cfg["runtime"]["cryojax_python"].
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mdtraj as md
import numpy as np

DATA_SIGNS = ("light-on-dark", "dark-on-light")
_STACKS = {}
_STACKS_LOCK = threading.Lock()
_CRYOJAX_RUNTIME = None
_CRYOJAX_LOCK = threading.Lock()


def optimal_scale_and_offset_numpy(computed, observed):
    """Analytic non-negative scale and additive background offset minimizing L2 residual."""
    c_arr = np.asarray(computed, dtype=np.float64)
    o_arr = np.asarray(observed, dtype=np.float64)
    cc = float(np.mean(c_arr**2))
    co = float(np.mean(o_arr * c_arr))
    c = float(np.mean(c_arr))
    o = float(np.mean(o_arr))
    denom = max(cc - c**2, 1e-12)
    scale = max((co - c * o) / denom, 0.0)
    offset = o - scale * c
    return scale, offset


def bandpass_mask_numpy(shape, pixel_size, low_in_angstroms, high_in_angstroms):
    """Smooth Fourier-space tanh bandpass filter between coarse and fine resolution limits."""
    if not low_in_angstroms > high_in_angstroms > 0:
        raise ValueError(
            f"Expected coarse > fine > 0, got ({low_in_angstroms}, {high_in_angstroms})"
        )
    ny, nx = shape
    fy = np.fft.fftfreq(ny, d=pixel_size)[:, None]
    fx = np.fft.fftfreq(nx, d=pixel_size)[None, :]
    freq = np.sqrt(fy**2 + fx**2)
    f_lo = 1.0 / low_in_angstroms
    f_hi = 1.0 / high_in_angstroms
    rise = 0.5 * (1.0 + np.tanh((freq - f_lo) / (0.5 * f_lo + 1e-12)))
    fall = 0.5 * (1.0 - np.tanh((freq - f_hi) / (0.25 * f_hi + 1e-12)))
    return rise * fall


def mask_degrees_of_freedom(mask):
    """Effective degrees of freedom N_eff = (sum m^2)^2 / sum m^4 of a Fourier filter."""
    m2 = np.asarray(mask, dtype=np.float64) ** 2
    return float(m2.sum() ** 2 / (m2**2).sum())


def marginalized_gaussian_loss_numpy(computed, observed, dof=None):
    """Noise-variance-marginalized Gaussian log likelihood -N_eff * log ||s c - o + b||."""
    scale, offset = optimal_scale_and_offset_numpy(computed, observed)
    c_arr = np.asarray(computed, dtype=np.float64)
    o_arr = np.asarray(observed, dtype=np.float64)
    n = float(c_arr.size if dof is None else dof)
    resid_norm = max(float(np.linalg.norm(scale * c_arr - o_arr + offset)), 1e-12)
    return -n * float(np.log(resid_norm))


def kabsch_align(xyz, mobile_idx, target_xyz):
    """Rigid-body Kabsch superposition of xyz[:, mobile_idx] onto target_xyz (nm -> RMSD A)."""
    xyz = np.asarray(xyz, dtype=np.float64)
    target_xyz = np.asarray(target_xyz, dtype=np.float64)
    out = np.empty_like(xyz)
    t_center = target_xyz.mean(axis=0)
    q = target_xyz - t_center
    rmsds = np.empty(xyz.shape[0], dtype=np.float64)
    for i in range(xyz.shape[0]):
        p_all = xyz[i]
        p_sub = p_all[mobile_idx]
        p_center = p_sub.mean(axis=0)
        p = p_sub - p_center
        u, _, vt = np.linalg.svd(p.T @ q)
        d = np.linalg.det(vt.T @ u.T)
        rot = vt.T @ np.diag([1.0, 1.0, 1.0 if d >= 0.0 else -1.0]) @ u.T
        aligned_i = (p_all - p_center) @ rot.T + t_center
        out[i] = aligned_i
        diff = aligned_i[mobile_idx] - target_xyz
        rmsds[i] = np.sqrt(np.mean(np.sum(diff * diff, axis=-1))) * 10.0
    return out, rmsds


def export_aligned_pdbs(
    traj, ref_pdb, alignment_selection, tmpdir, c2_swap=False, max_align_rmsd_A=5.0
):
    """Align trajectory onto consensus reference frame and export unswapped (and C2 swapped) PDBs."""
    ref = md.load(str(ref_pdb))
    ctd_a = ref.topology.select(f"chainid 0 and ({alignment_selection})")
    ctd_b = ref.topology.select(f"chainid 1 and ({alignment_selection})")
    if len(ctd_a) == 0 or len(ctd_a) != len(ctd_b):
        align_idx = ref.topology.select(alignment_selection)
        if len(align_idx) == 0:
            raise ValueError(f"Empty alignment selection {alignment_selection!r}")
        if c2_swap:
            raise ValueError(
                f"C2 swap requires symmetric chain selections, got {len(ctd_a)} vs {len(ctd_b)}"
            )
        swap_ref_idx = None
    else:
        align_idx = np.concatenate([ctd_a, ctd_b])
        swap_ref_idx = np.concatenate([ctd_b, ctd_a])

    def _align_and_save(prefix, ref_atom_indices):
        target_xyz = ref.xyz[0, ref_atom_indices, :].astype(np.float64)
        aligned_xyz, rmsd = kabsch_align(traj.xyz.astype(np.float64), align_idx, target_xyz)
        if not np.isfinite(rmsd).all() or float(rmsd.max()) > float(max_align_rmsd_A):
            raise RuntimeError(
                f"Alignment RMSD check failed ({prefix}): max={float(rmsd.max()):.2f} A"
            )
        aligned = md.Trajectory(aligned_xyz.astype(np.float32), traj.topology)
        paths = []
        for i in range(aligned.n_frames):
            p = os.path.join(tmpdir, f"{prefix}_{i:05d}.pdb")
            aligned[i].save_pdb(p)
            paths.append(p)
        return paths, float(rmsd.max())

    paths_orig, max_rmsd = _align_and_save("orig", align_idx)
    if not c2_swap:
        return paths_orig, None, max_rmsd

    paths_swap, max_rmsd_swap = _align_and_save("swap", swap_ref_idx)
    return paths_orig, paths_swap, max(max_rmsd, max_rmsd_swap)


def _resolve_path(root, raw):
    p = Path(raw)
    return str(p if p.is_absolute() else (Path(root) / p).resolve())


def build_cryojax_spec(cfg, root, half="half1"):
    """Build the CryoJAX forward-model specification dictionary from unified config."""
    inp = cfg.get("inputs", cfg)
    cj = cfg.get("cryojax", cfg)
    if half == "half1":
        raw_star = str(inp.get("half1_star", "")).strip()
        raw_proj = str(inp.get("half1_project_dir", "")).strip()
    elif half == "half2":
        raw_star = str(inp.get("half2_star", "")).strip()
        raw_proj = str(inp.get("half2_project_dir", "")).strip()
    else:
        raise ValueError(f"Unsupported half {half!r}")
    if not raw_star or not raw_proj:
        raise ValueError(f"Missing star file or project directory for {half!r}")
    star = _resolve_path(root, raw_star)
    proj = _resolve_path(root, raw_proj)

    data = {
        "path_to_relion_project": proj.rstrip("/") + "/",
        "path_to_starfile": star,
        "loads_envelope": bool(cj.get("loads_envelope", False)),
        "data_sign": str(cj.get("data_sign", "dark-on-light")),
    }
    if inp.get("focus_mask"):
        data["path_to_volumetric_mask"] = _resolve_path(root, inp["focus_mask"])
    return {
        "data_params": data,
        "band": tuple(cj["band"]) if cj.get("band") else None,
        "likelihood_dof": str(cj.get("likelihood_dof", "auto")),
        "n_images_in_parallel": int(cj.get("n_images_in_parallel", 500)),
        "b_factors": bool(cj.get("b_factors", True)),
        "atomic_b_factor": float(cj.get("atomic_b_factor", 0.0)),
        "centers_structures": bool(cj.get("centers_structures", False)),
        "atom_selection": str(cj.get("atom_selection", "not element H")),
    }


def _stamp(path):
    try:
        st = os.stat(path)
    except (OSError, TypeError):
        return None
    return [st.st_size, st.st_mtime_ns]


def _get_cryojax_runtime():
    """Import CryoJAX lazily once and cache the JIT-compiled batch log-likelihood kernel."""
    global _CRYOJAX_RUNTIME
    if _CRYOJAX_RUNTIME is not None:
        return _CRYOJAX_RUNTIME
    with _CRYOJAX_LOCK:
        if _CRYOJAX_RUNTIME is not None:
            return _CRYOJAX_RUNTIME
        import cryojax.simulator as cxs
        import equinox as eqx
        import jax
        import jax.numpy as jnp
        import mrcfile
        from cryospax import RelionParticleDataset, RelionParticleParameterFile

        def _optimal_scale_and_offset(computed, observed):
            cc = jnp.mean(computed**2)
            co = jnp.mean(observed * computed)
            c = jnp.mean(computed)
            o = jnp.mean(observed)
            denom = jnp.maximum(cc - c**2, 1e-12)
            scale = jnp.maximum((co - c * o) / denom, 0.0)
            offset = o - scale * c
            return scale, offset

        def _apply_highpass(image, mask):
            return jnp.real(jnp.fft.ifft2(jnp.fft.fft2(image) * mask))

        def _marginalized_gaussian_loss(computed, observed, dof=None):
            scale, offset = _optimal_scale_and_offset(computed, observed)
            n = computed.size if dof is None else dof
            resid_norm = jnp.maximum(jnp.linalg.norm(scale * computed - observed + offset), 1e-12)
            return -n * jnp.log(resid_norm)

        @eqx.filter_jit
        @eqx.filter_vmap(in_axes=(None, None, 0, 0, 0, None, None, None, None))
        def _batch_loglikelihood(
            voxel_volume,
            image_config,
            pose,
            transfer_theory,
            image,
            image_sign,
            mask_volume=None,
            highpass=None,
            dof=None,
        ):
            model = cxs.make_image_model(
                voxel_volume, image_config, pose, transfer_theory, normalizes_signal=True
            )
            computed = model.simulate()
            observed = image_sign * jnp.asarray(image)
            if mask_volume is not None:
                mask2d = cxs.make_image_model(mask_volume, image_config, pose).simulate()
                mask2d = mask2d / jnp.maximum(jnp.max(mask2d), 1e-12)
                computed = computed * mask2d
                observed = observed * mask2d
            if highpass is not None:
                computed = _apply_highpass(computed, highpass)
                observed = _apply_highpass(observed, highpass)
            return _marginalized_gaussian_loss(computed, observed, dof)

        _CRYOJAX_RUNTIME = (
            cxs,
            jax,
            jnp,
            mrcfile,
            RelionParticleDataset,
            RelionParticleParameterFile,
            _batch_loglikelihood,
        )
        return _CRYOJAX_RUNTIME


def image_loglikelihood_matrix(pdbs, spec):
    """Evaluate CryoJAX marginalized log-likelihood matrix of shape (n_images, len(pdbs))."""
    (
        cxs,
        jax,
        jnp,
        mrcfile,
        RelionParticleDataset,
        RelionParticleParameterFile,
        _batch_loglikelihood,
    ) = _get_cryojax_runtime()

    def _structure_to_volume(
        pdb_path, selection, image_config, include_b_factors=True, atomic_b_factor=0.0, center=False
    ):
        add = float(atomic_b_factor)
        if add > 0.0:
            reads_file = bool(include_b_factors)
            volume = cxs.load_tabulated_volume(
                pdb_path,
                output_type=cxs.GaussianMixtureVolume,
                tabulation="peng",
                include_b_factors=True,
                b_factor_fn=(
                    (lambda b, z: b + add)
                    if reads_file
                    else (lambda b, z: np.full(np.shape(b), add))
                ),
                selection_string=selection,
                pdb_options=dict(center=bool(center)),
            )
        else:
            volume = cxs.load_tabulated_volume(
                pdb_path,
                output_type=cxs.GaussianMixtureVolume,
                tabulation="peng",
                include_b_factors=bool(include_b_factors),
                selection_string=selection,
                pdb_options=dict(center=bool(center)),
            )
        render = cxs.GaussianMixtureRenderFn(
            (image_config.shape[0], image_config.shape[0], image_config.shape[0]),
            image_config.pixel_size,
        )
        return cxs.FourierVoxelGridVolume.from_real_voxel_grid(render(volume))

    def _host(tree):
        return jax.tree_util.tree_map(
            lambda x: np.asarray(x) if isinstance(x, jax.Array) else x, tree
        )

    def _rows(tree, start, stop, n):
        return jax.tree_util.tree_map(
            lambda x: (
                x[start:stop]
                if isinstance(x, np.ndarray) and x.ndim > 0 and x.shape[0] == n
                else x
            ),
            tree,
        )

    def _load_particle_stack(data):
        key = json.dumps(
            [
                data.get("path_to_starfile"),
                data.get("path_to_relion_project"),
                bool(data.get("loads_envelope")),
                data.get("path_to_volumetric_mask"),
                _stamp(data.get("path_to_starfile")),
            ],
            default=str,
        )
        with _STACKS_LOCK:
            if key not in _STACKS:
                dataset = RelionParticleDataset(
                    RelionParticleParameterFile(
                        path_to_starfile=data["path_to_starfile"],
                        options=dict(loads_envelope=data["loads_envelope"]),
                    ),
                    path_to_relion_project=data["path_to_relion_project"],
                )
                n = len(dataset)
                whole = dataset[0:n]
                mask = None
                if data.get("path_to_volumetric_mask"):
                    with mrcfile.open(data["path_to_volumetric_mask"], permissive=True) as mrc:
                        mask = np.asarray(mrc.data, dtype=np.float32)
                _STACKS.clear()
                _STACKS[key] = {
                    "n": n,
                    "image_config": dataset.parameter_file[0]["image_config"],
                    "images": np.asarray(whole["images"]),
                    "pose": _host(whole["parameters"]["pose"]),
                    "transfer_theory": _host(whole["parameters"]["transfer_theory"]),
                    "mask": mask,
                }
            return _STACKS[key]

    data = spec["data_params"]
    sign_name = str(data.get("data_sign", "")).strip()
    if sign_name not in DATA_SIGNS:
        raise ValueError(f"Unsupported data_sign {sign_name!r}")
    image_sign = -1.0 if sign_name == "dark-on-light" else 1.0

    stack = _load_particle_stack(data)
    n_images, image_config = stack["n"], stack["image_config"]
    batch = int(spec.get("n_images_in_parallel", 500))

    mask_volume = None
    if stack["mask"] is not None:
        mask_volume = cxs.FourierVoxelGridVolume.from_real_voxel_grid(jnp.asarray(stack["mask"]))

    band = spec.get("band")
    hp = None
    dof = None
    if band:
        hp = jnp.asarray(
            bandpass_mask_numpy(
                tuple(image_config.shape), float(image_config.pixel_size), band[0], band[1]
            )
        )
        setting = str(spec.get("likelihood_dof", "auto")).strip().lower()
        if setting == "auto":
            dof = mask_degrees_of_freedom(hp)
        elif setting != "full":
            dof = float(setting)

    log_like = np.zeros((n_images, len(pdbs)), dtype=np.float64)
    for j, pdb in enumerate(pdbs):
        volume = _structure_to_volume(
            pdb,
            spec["atom_selection"],
            image_config,
            include_b_factors=bool(spec.get("b_factors", True)),
            atomic_b_factor=float(spec.get("atomic_b_factor", 0.0)),
            center=bool(spec.get("centers_structures", False)),
        )
        for start in range(0, n_images, batch):
            stop = min(start + batch, n_images)
            values = _batch_loglikelihood(
                volume,
                image_config,
                _rows(stack["pose"], start, stop, n_images),
                _rows(stack["transfer_theory"], start, stop, n_images),
                stack["images"][start:stop],
                image_sign,
                mask_volume,
                hp,
                dof,
            )
            log_like[start : start + len(values), j] = np.asarray(values)
    return log_like


def score_multi_gpu(pdbs, spec, block_size=25, scorer_fn=None):
    """Distribute CryoJAX structure scoring across all visible JAX GPU devices."""
    fn = scorer_fn or image_loglikelihood_matrix
    if scorer_fn is not None:
        return np.asarray(fn(pdbs, spec), dtype=np.float64)

    import jax

    try:
        devices = list(jax.devices("gpu"))
    except Exception:
        devices = []
    if not devices:
        devices = [jax.devices()[0]]

    spans = [(a, min(len(pdbs), a + block_size)) for a in range(0, len(pdbs), block_size)]
    blocks = [None] * len(spans)

    if len(devices) == 1 or len(spans) == 1:
        with jax.default_device(devices[0]):
            for idx, (a, b) in enumerate(spans):
                blocks[idx] = np.asarray(fn(pdbs[a:b], spec), dtype=np.float64)
    else:
        queue = list(range(len(spans)))
        lock = threading.Lock()

        def worker(dev):
            with jax.default_device(dev):
                while True:
                    with lock:
                        if not queue:
                            return
                        idx = queue.pop(0)
                    a, b = spans[idx]
                    blocks[idx] = np.asarray(fn(pdbs[a:b], spec), dtype=np.float64)

        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            for fut in [pool.submit(worker, d) for d in devices]:
                fut.result()

    return np.concatenate(blocks, axis=1)


def score_in_process(
    cfg,
    root,
    dcd=None,
    pdbs=None,
    half="half1",
    out_npy=None,
    meta_json=None,
    skip_align=False,
    scorer_fn=None,
):
    """Align structures, evaluate CryoJAX log-likelihoods (with optional C2 averaging), save."""
    t0 = time.perf_counter()
    spec = build_cryojax_spec(cfg, root, half=half)
    inp = cfg.get("inputs", cfg)
    cj = cfg.get("cryojax", cfg)
    cv = cfg.get("cv", cfg)

    ref_pdb = _resolve_path(root, inp.get("open_pdb") or inp.get("topology_analysis"))
    align_sel = str(cv.get("alignment_selection", "name CA"))
    block_size = int(cj.get("score_block_size", 25))
    marginalize_c2 = bool(cj.get("marginalize_c2", False))
    max_align_rmsd = float(cj.get("max_align_rmsd_A", 5.0))

    tmpdir = tempfile.mkdtemp(prefix="cryoweight_cj_align_")
    max_align = 0.0
    paths_swap = None
    try:
        if dcd is not None:
            traj = md.load(str(dcd), top=ref_pdb)
            pdb_paths, paths_swap, max_align = export_aligned_pdbs(
                traj,
                ref_pdb,
                align_sel,
                tmpdir,
                c2_swap=marginalize_c2,
                max_align_rmsd_A=max_align_rmsd,
            )
        elif pdbs is not None:
            if skip_align and not marginalize_c2:
                pdb_paths = [str(p) for p in pdbs]
            else:
                traj = md.load([str(p) for p in pdbs])
                pdb_paths, paths_swap, max_align = export_aligned_pdbs(
                    traj,
                    ref_pdb,
                    align_sel,
                    tmpdir,
                    c2_swap=marginalize_c2,
                    max_align_rmsd_A=max_align_rmsd,
                )
        else:
            raise ValueError("Supply dcd or pdbs")

        t_align = time.perf_counter()
        if paths_swap is not None:
            n_struct = len(pdb_paths)
            ll_both = score_multi_gpu(
                pdb_paths + paths_swap, spec, block_size=block_size, scorer_fn=scorer_fn
            )
            ll = np.logaddexp(ll_both[:, :n_struct], ll_both[:, n_struct:]) - np.log(2.0)
        else:
            ll = score_multi_gpu(
                pdb_paths, spec, block_size=block_size, scorer_fn=scorer_fn
            )
        t_score = time.perf_counter()
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    if not np.isfinite(ll).all():
        raise RuntimeError("Non-finite values in CryoJAX log-likelihood matrix")

    if out_npy is not None:
        out_path = Path(out_npy)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_path, ll)

    meta = {
        "half": half,
        "marginalize_c2": bool(paths_swap is not None),
        "n_images": int(ll.shape[0]),
        "n_structures": int(ll.shape[1]),
        "max_align_rmsd_A": max_align,
        "align_seconds": float(t_align - t0),
        "score_seconds": float(t_score - t_align),
        "total_seconds": float(t_score - t0),
        "seconds_per_structure": float((t_score - t_align) / max(1, ll.shape[1])),
        "mean_ll_min": float(ll.mean(axis=0).min()),
        "mean_ll_max": float(ll.mean(axis=0).max()),
    }
    if meta_json is not None:
        Path(meta_json).write_text(json.dumps(meta, indent=2) + "\n")
    return ll, meta


def _same_interpreter(py_path):
    if not py_path:
        return True
    try:
        return Path(py_path).resolve() == Path(sys.executable).resolve()
    except OSError:
        return str(py_path) == sys.executable


def score_trajectory(
    cfg,
    root,
    dcd=None,
    pdbs=None,
    half="half1",
    out_npy=None,
    meta_json=None,
    skip_align=False,
    scorer_fn=None,
):
    """Run CryoJAX scoring in-process or in an isolated cryojax_python interpreter."""
    runtime = cfg.get("runtime") or {}
    cj_py = runtime.get("cryojax_python") or runtime.get("cryobias_python") or cfg.get("cryojax_python")
    if scorer_fn is not None or _same_interpreter(cj_py):
        return score_in_process(
            cfg,
            root,
            dcd=dcd,
            pdbs=pdbs,
            half=half,
            out_npy=out_npy,
            meta_json=meta_json,
            skip_align=skip_align,
            scorer_fn=scorer_fn,
        )

    with tempfile.TemporaryDirectory(prefix="cw_cj_sub_") as td:
        tmp_cfg = os.path.join(td, "config.json")
        with open(tmp_cfg, "w") as fh:
            json.dump(cfg, fh, indent=2)

        npy_target = str(out_npy) if out_npy is not None else os.path.join(td, "loglik.npy")
        meta_target = str(meta_json) if meta_json is not None else os.path.join(td, "meta.json")

        pkg_root = str(Path(__file__).resolve().parents[2])
        env = dict(os.environ)
        env.pop("LD_LIBRARY_PATH", None)
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{pkg_root}{os.pathsep}{existing_pp}" if existing_pp else pkg_root

        cmd = [
            str(cj_py),
            "-m",
            "cryoweight.likelihood.experimental_cryoem",
            "--config",
            tmp_cfg,
            "--root",
            str(Path(root).resolve()),
            "--half",
            half,
            "--out-npy",
            npy_target,
            "--meta-json",
            meta_target,
        ]
        if dcd is not None:
            cmd.extend(["--dcd", str(Path(dcd).resolve())])
        if pdbs is not None:
            cmd.append("--pdbs")
            cmd.extend(str(Path(p).resolve()) for p in pdbs)
        if skip_align:
            cmd.append("--skip-align")

        subprocess.run(cmd, env=env, check=True)
        ll = np.load(npy_target)
        meta = json.loads(Path(meta_target).read_text()) if Path(meta_target).is_file() else {}
        return ll, meta


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate experimental cryo-EM image log likelihoods with CryoJAX"
    )
    parser.add_argument("--config", required=True, help="Path to experimental config.json")
    parser.add_argument("--root", default=None, help="Base directory for relative input paths")
    parser.add_argument("--dcd", default=None, help="DCD trajectory to evaluate")
    parser.add_argument("--pdbs", nargs="*", default=None, help="PDB structure paths to evaluate")
    parser.add_argument(
        "--half",
        default="half1",
        choices=["half1", "half2"],
        help="Particle half set (half1 for guidance, half2 for withheld evaluation)",
    )
    parser.add_argument("--out-npy", required=True, help="Output .npy path for log likelihood matrix")
    parser.add_argument("--meta-json", default=None, help="Optional JSON path for timing metadata")
    parser.add_argument(
        "--skip-align",
        action="store_true",
        help="Skip Kabsch alignment when PDB inputs are pre-aligned",
    )
    args = parser.parse_args(argv)

    cfg_path = Path(args.config).resolve()
    root = Path(args.root).resolve() if args.root else cfg_path.parent
    cfg = json.loads(cfg_path.read_text())
    _, meta = score_in_process(
        cfg,
        root,
        dcd=args.dcd,
        pdbs=args.pdbs,
        half=args.half,
        out_npy=args.out_npy,
        meta_json=args.meta_json,
        skip_align=args.skip_align,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
