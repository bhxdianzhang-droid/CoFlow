from __future__ import annotations

from typing import Any

import numpy as np

from coflow.diagnostics import compute_flow_diagnostics

BASELINE_METHODS = (
    "full",
    "random",
    "ppl_mid",
    "entropy_min",
    "length_max",
    "ifd",
    "superfiltering",
    "instructdiff",
    "less",
    "grad_influence",
)


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(norms > 1e-12, norms, 1.0)


def select_baseline(
    store: dict[str, np.ndarray],
    method: str,
    budget: int = 1000,
    domain: str = "math",
    seed: int = 13,
    batch_size: int = 16,
) -> dict[str, Any]:
    if method not in BASELINE_METHODS:
        raise ValueError(f"Unknown baseline '{method}'. Choose from {BASELINE_METHODS}")

    rng = np.random.default_rng(seed)
    base_nll = store["base_nll"].astype(np.float64)
    base_ent = store["base_entropy"].astype(np.float64)
    ans_nll = store["answer_only_nll"].astype(np.float64)
    calib_nll = store["calib_nll"].astype(np.float64)
    calib_ent = store["calib_entropy"].astype(np.float64)
    resp_tok = store["response_tokens"].astype(np.float64)
    grad_norm = store["grad_norm"].astype(np.float64)
    u_raw = _l2_normalize(store["u_raw"].astype(np.float64))
    u_den = _l2_normalize(store["u_denoised"].astype(np.float64))
    u_target = _l2_normalize(store["u_target_raw"].astype(np.float64))
    sem_emb = _l2_normalize(store["semantic_emb"].astype(np.float64))
    probed_mask = store["probed_mask"].astype(bool)

    n = len(base_nll)
    k = n if method == "full" else min(budget, n)
    cone_ids = np.full(n, -1, dtype=np.int64)

    if method == "full":
        selected = rng.permutation(n).tolist()
    elif method == "random":
        selected = rng.choice(n, size=k, replace=False).tolist()
    elif method == "ppl_mid":
        med = float(np.median(base_nll))
        ranked = np.argsort(np.abs(base_nll - med), kind="stable")[:k]
        selected = rng.permutation(ranked).tolist()
    elif method == "entropy_min":
        valid = np.flatnonzero(np.isfinite(base_ent) & (base_ent > 1e-4))
        ranked = valid[np.argsort(base_ent[valid], kind="stable")[:k]]
        selected = rng.permutation(ranked).tolist()
    elif method == "length_max":
        ranked = np.argsort(-resp_tok, kind="stable")[:k]
        selected = rng.permutation(ranked).tolist()
    elif method in ("ifd", "superfiltering"):
        ratio = base_nll / np.maximum(ans_nll, 1e-3)
        if method == "superfiltering":
            q_lo, q_hi = np.quantile(base_nll, [0.05, 0.90])
            cand = np.flatnonzero((base_nll >= q_lo) & (base_nll <= q_hi) & (ratio < 1.0))
        else:
            cand = np.flatnonzero(ratio < 1.0)
        if len(cand) < k:
            cand = np.arange(n)
        ranked = cand[np.argsort(-ratio[cand], kind="stable")[:k]]
        selected = rng.permutation(ranked).tolist()
    elif method == "instructdiff":
        diff_nll = base_nll - calib_nll
        diff_ent = base_ent - calib_ent
        q_lo, q_hi = np.quantile(diff_nll, [0.10, 0.90])
        cand = np.flatnonzero((diff_nll >= q_lo) & (diff_nll <= q_hi))
        if len(cand) < k:
            cand = np.arange(n)
        ranked = cand[np.argsort(diff_ent[cand], kind="stable")[:k]]
        selected = rng.permutation(ranked).tolist()
    elif method == "less":
        cand = np.flatnonzero(probed_mask)
        sim_to_target = (u_raw[cand] @ u_target.T).mean(axis=1)
        ranked = cand[np.argsort(-sim_to_target, kind="stable")[:k]]
        selected = rng.permutation(ranked).tolist()
    else:
        cand = np.flatnonzero(probed_mask)
        pool_mean = u_raw[cand].mean(axis=0)
        pool_mean /= max(np.linalg.norm(pool_mean), 1e-12)
        score = grad_norm[cand] * np.maximum(0.0, u_raw[cand] @ pool_mean)
        ranked = cand[np.argsort(-score, kind="stable")[:k]]
        selected = rng.permutation(ranked).tolist()

    batches = [selected[i : i + batch_size] for i in range(0, len(selected), batch_size)]
    diag_den = compute_flow_diagnostics(u_den, base_nll, batches, cone_ids, sem_emb=sem_emb, segment_starts=[])
    diag_raw = compute_flow_diagnostics(u_raw, base_nll, batches, cone_ids, sem_emb=sem_emb, segment_starts=[])

    return {
        "method": method,
        "domain": domain,
        "seed": seed,
        "pool_size": n,
        "budget": len(selected),
        "ratio_pct": round(100.0 * len(selected) / max(1, n), 2),
        "batch_size": batch_size,
        "n_cones": 0,
        "cone_budgets": [],
        "segment_starts": [],
        "order": [int(i) for i in selected],
        "batches": [[int(i) for i in b] for b in batches],
        "diagnostics": diag_den,
        "diagnostics_raw": diag_raw,
    }
