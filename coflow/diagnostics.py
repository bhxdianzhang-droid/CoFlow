from __future__ import annotations

from typing import Any
import numpy as np


def spectral_flow_denoise(
    u_raw: np.ndarray,
    fit_mask: np.ndarray | None = None,
    subspace_dim: int = 32,
    wiener_strength: float = 0.25,
) -> np.ndarray:
    u = np.asarray(u_raw, dtype=np.float64)
    _, r = u.shape
    fit_u = u[fit_mask] if fit_mask is not None and fit_mask.sum() >= 16 else u
    if len(fit_u) > 4096:
        rng = np.random.default_rng(0)
        fit_u = fit_u[rng.choice(len(fit_u), 4096, replace=False)]

    cov = (fit_u.T @ fit_u) / max(1, len(fit_u))
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]

    k = min(subspace_dim, r, len(fit_u))
    top_vals = eigvals[:k]
    noise_floor = float(np.median(eigvals[k:])) if k < r else float(eigvals[-1])
    weights = top_vals / (top_vals + wiener_strength * noise_floor + 1e-12)
    basis = eigvecs[:, :k]

    coeffs = (u @ basis) * weights[None, :]
    reconstructed = coeffs @ basis.T
    norms = np.linalg.norm(reconstructed, axis=1, keepdims=True)
    reconstructed = reconstructed / np.where(norms > 1e-12, norms, 1.0)
    return reconstructed.astype(np.float32)


def _neg_pair_rate(x: np.ndarray, max_exact: int = 2500) -> tuple[float, float]:
    m = len(x)
    if m < 2:
        return 0.0, 1.0
    if m > max_exact:
        rng = np.random.default_rng(0)
        x = x[rng.choice(m, max_exact, replace=False)]
        m = len(x)
    g = x @ x.T
    tri = g[np.triu_indices(m, k=1)]
    return float((tri < 0.0).mean()), float(tri.mean())


def compute_flow_diagnostics(
    u: np.ndarray,
    losses: np.ndarray,
    batches: list[list[int]],
    cone_ids: np.ndarray,
    sem_emb: np.ndarray | None = None,
    segment_starts: list[int] | None = None,
) -> dict[str, Any]:
    selected = np.array([i for b in batches for i in b], dtype=np.int64)
    if len(selected) == 0:
        return {}

    x = u[selected]
    global_conflict, global_mean_cos = _neg_pair_rate(x)
    coherence = float(np.linalg.norm(x.mean(axis=0)))

    within_negs = 0
    within_pairs = 0
    within_cohs = []
    batch_dirs = []
    for b in batches:
        xb = u[b]
        if len(b) >= 2:
            gb = xb @ xb.T
            tri = gb[np.triu_indices(len(b), k=1)]
            within_negs += int((tri < 0.0).sum())
            within_pairs += len(tri)
        within_cohs.append(float(np.linalg.norm(xb.mean(axis=0))))
        v = xb.sum(axis=0)
        vn = float(np.linalg.norm(v))
        batch_dirs.append(v / vn if vn > 1e-12 else np.zeros(u.shape[1]))

    within_conflict = float(within_negs / within_pairs) if within_pairs > 0 else global_conflict
    within_coherence = float(np.mean(within_cohs)) if within_cohs else coherence

    if len(batch_dirs) >= 2:
        d = np.stack(batch_dirs, axis=0)
        rots = np.clip(1.0 - (d[1:] * d[:-1]).sum(axis=1), 0.0, 2.0)
        mean_rot = float(rots.mean())
        rot_curve = [round(float(r), 4) for r in rots]
    else:
        mean_rot = 0.0
        rot_curve = []

    diversity = None
    if sem_emb is not None and len(selected) >= 2:
        e = sem_emb[selected]
        if len(e) > 2000:
            rng = np.random.default_rng(0)
            e = e[rng.choice(len(e), 2000, replace=False)]
        ge = e @ e.T
        tri_e = ge[np.triu_indices(len(e), k=1)]
        diversity = float(np.clip(1.0 - tri_e.mean(), 0.0, 1.0))

    active_cones = int(len(np.unique(cone_ids[selected][cone_ids[selected] >= 0]))) if np.any(cone_ids[selected] >= 0) else 0

    return {
        "n_selected": int(len(selected)),
        "n_batches": len(batches),
        "n_segments": len(segment_starts) if segment_starts else 1,
        "active_cones": active_cones,
        "conflict": round(within_conflict, 4),
        "global_conflict": round(global_conflict, 4),
        "coherence": round(within_coherence, 4),
        "global_coherence": round(coherence, 4),
        "mean_cosine": round(global_mean_cos, 4),
        "rotation": round(mean_rot, 4),
        "diversity": round(diversity, 4) if diversity is not None else None,
        "mean_loss": round(float(losses[selected].mean()), 4),
        "rotation_curve": rot_curve[:64],
    }
