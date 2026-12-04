"""Expectation maximization solver on the probability simplex in float64."""

import numpy as np


def weighted_ess(weights):
    """Kish effective sample size 1 / sum(w_i^2) for a normalized weight vector."""
    w = np.asarray(weights, dtype=np.float64)
    total = float(w.sum())
    if total <= 0.0 or not np.isfinite(total):
        raise ValueError("weights must have a finite positive sum")
    w = w / total
    return float(1.0 / np.sum(w**2))


def run_em_weights(log_lik_mat, init_weights=None, max_iterations=5000, fw_tol=1e-4):
    """Maximize average marginal log likelihood over the simplex by expectation maximization.

    Parameters
    ----------
    log_lik_mat : array_like, shape (n_images, n_structures)
        Per-image log likelihood for each conformational structure.
    init_weights : array_like, optional, shape (n_structures,)
        Initial positive simplex weights (defaults to uniform 1 / n_structures).
    max_iterations : int
        Maximum expectation maximization updates.
    fw_tol : float
        Frank-Wolfe optimality gap stopping tolerance (set <= 0 to run all iterations).

    Returns
    -------
    weights : np.ndarray, shape (n_structures,)
    info : dict
        Diagnostics including iterations run, Frank-Wolfe gap, marginal log likelihood, and ESS.
    """
    ll = np.asarray(log_lik_mat, dtype=np.float64)
    if ll.ndim != 2 or not np.isfinite(ll).all():
        raise ValueError(f"Invalid log-likelihood matrix shape={ll.shape}")
    n_images, n_structs = ll.shape
    if n_images == 0 or n_structs == 0:
        raise ValueError(f"Empty log-likelihood matrix shape={ll.shape}")

    row_shift = ll.max(axis=1, keepdims=True)
    ll_shifted = ll - row_shift
    mean_shift = float(row_shift.mean())
    like = np.exp(ll_shifted)

    if init_weights is None:
        w = np.full(n_structs, 1.0 / n_structs, dtype=np.float64)
    else:
        w = np.asarray(init_weights, dtype=np.float64).copy()
        if w.shape != (n_structs,) or np.any(w < 0.0) or float(w.sum()) <= 0.0:
            raise ValueError(f"Invalid init_weights shape={w.shape}")
        w /= w.sum()

    uniform_w = np.full(n_structs, 1.0 / n_structs, dtype=np.float64)
    uniform_ll = float(np.log(np.maximum(like @ uniform_w, 1e-300)).mean() + mean_shift)
    start_ll = float(np.log(np.maximum(like @ w, 1e-300)).mean() + mean_shift)
    fw_gap = float("inf")
    iters_done = 0

    for k in range(1, int(max_iterations) + 1):
        model = np.maximum(like @ w, 1e-300)
        grad = (like.T @ (1.0 / model)) / float(n_images)
        w_new = w * grad
        w_new /= w_new.sum()

        if k == 1 or k % 50 == 0 or k == max_iterations:
            fw_gap = float(grad.max() - 1.0)
            if fw_tol is not None and fw_tol > 0.0 and fw_gap < fw_tol:
                w = w_new
                iters_done = k
                break
        w = w_new
        iters_done = k

    final_ll = float(np.log(np.maximum(like @ w, 1e-300)).mean() + mean_shift)
    if abs(float(w.sum()) - 1.0) > 1e-10 or np.any(w < 0.0):
        raise RuntimeError("EM weight normalization check failed")
    if final_ll < start_ll - 1e-8:
        raise RuntimeError(
            f"EM failed monotonicity: final={final_ll:.6f} < start={start_ll:.6f}"
        )

    ess = float(1.0 / np.sum(w**2))
    info = {
        "em_iterations_run": int(iters_done),
        "frank_wolfe_gap": float(fw_gap),
        "uniform_marginal_ll": uniform_ll,
        "mean_marginal_ll": final_ll,
        "ll_gain_over_uniform": float(final_ll - uniform_ll),
        "ess": ess,
        "ess_fraction": float(ess / n_structs),
        "n_structures": int(n_structs),
        "n_images": int(n_images),
        "n_weights_above_1e-6": int(np.sum(w >= 1e-6)),
    }
    return w, info
