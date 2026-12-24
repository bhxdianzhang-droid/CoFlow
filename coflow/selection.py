from __future__ import annotations

from typing import Any

import numpy as np

from coflow.diagnostics import compute_flow_diagnostics
from coflow.scheduler import schedule_flow

COFLOW_METHODS = (
    "coflow",
    "ablation_no_band",
    "ablation_no_cone",
    "ablation_no_medoid",
    "ablation_no_schedule",
    "ablation_no_spectral",
    "ablation_no_conflict_penalty",
)


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(norms > 1e-12, norms, 1.0)


def _zscore(x: np.ndarray) -> np.ndarray:
    s = float(np.std(x))
    if s < 1e-12:
        return np.zeros_like(x, dtype=np.float64)
    return (x - float(np.mean(x))) / s


def build_cones(
    u: np.ndarray,
    order_indices: np.ndarray,
    tau: float = 0.10,
    refresh_interval: int = 500,
    refine_iters: int = 0,
    min_cone_size: int = 1,
    target_cones: int | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    n = len(u)
    x_valid = u[order_indices]

    used_tau = float(tau)
    if target_cones is not None:
        rng = np.random.default_rng(0)
        sub = x_valid[rng.choice(len(x_valid), min(800, len(x_valid)), replace=False)]
        sim = sub @ sub.T
        tri = sim[np.triu_indices(len(sub), k=1)]
        best_tau = used_tau
        best_gap = 10**9
        for cand in np.unique(np.round(np.quantile(tri, np.linspace(0.65, 0.96, 12)), 3)):
            if cand <= 0.02:
                continue
            lbl_tmp, _, _ = build_cones(
                u,
                order_indices[: min(2500, len(order_indices))],
                tau=float(cand),
                refresh_interval=refresh_interval,
                refine_iters=0,
                min_cone_size=1,
                target_cones=None,
            )
            counts_tmp = np.bincount(lbl_tmp[lbl_tmp >= 0])
            major = int(np.sum(counts_tmp >= max(10, int(0.005 * min(2500, len(order_indices))))))
            gap = abs(major - target_cones)
            if gap < best_gap:
                best_gap = gap
                best_tau = float(cand)
        used_tau = best_tau

    labels = np.full(n, -1, dtype=np.int64)
    sums = np.zeros((len(order_indices), u.shape[1]), dtype=np.float64)
    centers = np.zeros_like(sums)
    m = 0

    for start in range(0, len(order_indices), refresh_interval):
        chunk = order_indices[start : start + refresh_interval]
        xc = u[chunk]
        prev_m = m
        if prev_m > 0:
            past = xc @ centers[:prev_m].T
            best_prev = past.argmax(axis=1)
            best_val = past[np.arange(len(chunk)), best_prev]
        else:
            best_prev = np.full(len(chunk), -1, dtype=np.int64)
            best_val = np.full(len(chunk), -np.inf, dtype=np.float64)
        local_sim = xc @ xc.T
        created: list[int] = []
        for j, idx in enumerate(chunk):
            grp = int(best_prev[j])
            val = float(best_val[j])
            if created:
                c_vals = local_sim[j, created]
                p = int(c_vals.argmax())
                if float(c_vals[p]) > val:
                    grp = prev_m + p
                    val = float(c_vals[p])
            if val < used_tau:
                grp = m
                m += 1
                created.append(j)
            labels[idx] = grp
            sums[grp] += xc[j]
        centers[:m] = _l2_normalize(sums[:m])

    centers = centers[:m].copy()

    if refine_iters > 0 and m > 1:
        counts = np.bincount(labels[order_indices], minlength=m)
        keep_cones = np.flatnonzero(counts >= min_cone_size)
        if len(keep_cones) == 0:
            keep_cones = np.array([int(np.argmax(counts))], dtype=np.int64)
        centers = centers[keep_cones]
        for _ in range(refine_iters):
            sims = x_valid @ centers.T
            best_c = sims.argmax(axis=1)
            best_s = sims[np.arange(len(order_indices)), best_c]
            accept = best_s >= max(0.0, used_tau * 0.5)
            new_labels = np.full(n, -1, dtype=np.int64)
            new_labels[order_indices[accept]] = best_c[accept]
            labels = new_labels
            new_centers = []
            remap = {}
            for c_id in range(len(centers)):
                members = order_indices[labels[order_indices] == c_id]
                if len(members) >= max(1, min_cone_size // 2):
                    remap[c_id] = len(new_centers)
                    c_vec = u[members].sum(axis=0)
                    c_norm = np.linalg.norm(c_vec)
                    if c_norm > 1e-12:
                        new_centers.append(c_vec / c_norm)
            if not new_centers:
                break
            centers = np.stack(new_centers, axis=0)
            remapped = np.full(n, -1, dtype=np.int64)
            for old_c, new_c in remap.items():
                remapped[labels == old_c] = new_c
            labels = remapped

    return labels, centers, used_tau


def allocate_cone_budgets(
    cone_sizes: np.ndarray,
    total_budget: int,
    cone_weights: np.ndarray | None = None,
) -> np.ndarray:
    sizes = np.asarray(cone_sizes, dtype=np.int64)
    if cone_weights is None:
        w = sizes.astype(np.float64)
    else:
        w = np.asarray(cone_weights, dtype=np.float64) * sizes.astype(np.float64)
    if w.sum() <= 0:
        w = sizes.astype(np.float64)
    raw = total_budget * w / w.sum()
    counts = np.minimum(sizes, np.rint(raw).astype(np.int64))
    delta = int(total_budget - counts.sum())
    while delta != 0:
        sign = 1 if delta > 0 else -1
        cands = np.flatnonzero(counts < sizes if sign > 0 else counts > 0)
        if len(cands) == 0:
            break
        residuals = (counts[cands] - raw[cands]) * sign
        ranked = np.argsort(residuals, kind="stable")
        take = min(abs(delta), len(cands))
        counts[cands[ranked[:take]]] += sign
        delta = int(total_budget - counts.sum())
    return counts


def select_medoids_angular(u: np.ndarray, ids: np.ndarray, center: np.ndarray, k: int) -> list[int]:
    if k <= 0 or len(ids) == 0:
        return []
    k = min(k, len(ids))
    x = u[ids]
    first = int(np.argmax(x @ center))
    chosen = [first]
    max_sim = np.full(len(ids), -np.inf, dtype=np.float64)
    for _ in range(1, k):
        np.maximum(max_sim, x @ x[chosen[-1]], out=max_sim)
        max_sim[chosen[-1]] = np.inf
        chosen.append(int(np.argmin(max_sim)))
    return ids[chosen].tolist()


def select_flow_medoids(
    u: np.ndarray,
    ids: np.ndarray,
    center: np.ndarray,
    utility: np.ndarray,
    k: int,
    w_coh: float = 0.55,
    w_div: float = 0.25,
    w_util: float = 0.40,
    w_conflict: float = 0.65,
    sem_emb: np.ndarray | None = None,
    w_sem_div: float = 0.15,
) -> list[int]:
    if k <= 0 or len(ids) == 0:
        return []
    k = min(k, len(ids))
    x = u[ids]
    align = x @ center
    util_local = _zscore(utility[ids])
    util_scaled = 1.0 / (1.0 + np.exp(-np.clip(util_local, -4.0, 4.0)))

    first = int(np.argmax(align + 0.65 * util_scaled))
    chosen = [first]
    chosen_mask = np.zeros(len(ids), dtype=bool)
    chosen_mask[first] = True

    max_grad_sim = x @ x[first]
    running_sum = x[first].copy()

    use_sem = sem_emb is not None and sem_emb.shape[0] == u.shape[0] and w_sem_div > 0
    if use_sem:
        e = sem_emb[ids]
        max_sem_sim = e @ e[first]
    else:
        e = None
        max_sem_sim = None

    for _ in range(1, k):
        mean_dir = running_sum / max(np.linalg.norm(running_sum), 1e-12)
        cos_to_mean = x @ mean_dir
        conflict_pen = np.maximum(0.0, -cos_to_mean)
        grad_div = np.clip(1.0 - max_grad_sim, 0.0, 2.0)

        score = w_coh * align + w_div * grad_div + w_util * util_scaled - w_conflict * conflict_pen
        if use_sem and max_sem_sim is not None:
            score = score + w_sem_div * np.clip(1.0 - max_sem_sim, 0.0, 2.0)
        score[chosen_mask] = -1e9

        nxt = int(np.argmax(score))
        chosen.append(nxt)
        chosen_mask[nxt] = True
        np.maximum(max_grad_sim, x @ x[nxt], out=max_grad_sim)
        running_sum += x[nxt]
        if use_sem and e is not None and max_sem_sim is not None:
            np.maximum(max_sem_sim, e @ e[nxt], out=max_sem_sim)

    return ids[chosen].tolist()


def compute_intrinsic_utility(store: dict[str, np.ndarray]) -> np.ndarray:
    conditional_nll = store["base_nll"].astype(np.float64)
    marginal_nll = store["answer_only_nll"].astype(np.float64)
    base_ent = store["base_entropy"].astype(np.float64)
    calib_ent = store["calib_entropy"].astype(np.float64)

    cond_ratio = conditional_nll / np.maximum(marginal_nll, 1e-3)
    bounded_gain = np.where(cond_ratio < 1.0, cond_ratio, 1.0 - 2.0 * np.minimum(cond_ratio - 1.0, 1.5))
    entropy_shift = base_ent - calib_ent
    return 0.55 * _zscore(bounded_gain) + 0.45 * _zscore(-entropy_shift)


def select_subset(
    store: dict[str, np.ndarray],
    method: str = "coflow",
    budget: int = 410,
    domain: str = "math",
    seed: int = 13,
    rho: float = 0.10,
    tau: float = 0.10,
    lam: float = 0.40,
    batch_size: int = 16,
    target_cones: int = 14,
    answers: list[str] | None = None,
) -> dict[str, Any]:
    if method not in COFLOW_METHODS:
        raise ValueError(f"Unknown CoFlow method '{method}'. Choose from {COFLOW_METHODS}")

    rng = np.random.default_rng(seed)
    base_nll = store["base_nll"].astype(np.float64)
    u_raw = _l2_normalize(store["u_raw"].astype(np.float64))
    u_den = _l2_normalize(store["u_denoised"].astype(np.float64))
    sem_emb = _l2_normalize(store["semantic_emb"].astype(np.float64))
    probed_mask = store["probed_mask"].astype(bool)

    n = len(base_nll)
    k = min(budget, n)
    cone_ids = np.full(n, -1, dtype=np.int64)
    cone_budgets: list[int] = []
    used_tau = tau
    n_cones = 0

    use_band = method != "ablation_no_band"
    use_cones = method != "ablation_no_cone"
    use_medoids = method != "ablation_no_medoid"
    use_schedule = method != "ablation_no_schedule"
    use_spectral = method != "ablation_no_spectral"
    use_conflict_pen = method != "ablation_no_conflict_penalty"

    u_work = u_den if use_spectral else u_raw
    eff_rho = rho if use_band else 0.0
    if eff_rho > 0.0:
        q_lo, q_hi = np.quantile(base_nll, [eff_rho, 1.0 - eff_rho])
        elig = np.flatnonzero(probed_mask & (base_nll >= q_lo) & (base_nll <= q_hi))
    else:
        elig = np.flatnonzero(probed_mask)
    if len(elig) < k:
        elig = np.flatnonzero(probed_mask)
    perm = rng.permutation(elig)
    utility = compute_intrinsic_utility(store)

    if not use_cones:
        center = u_work[perm].mean(axis=0)
        center /= max(np.linalg.norm(center), 1e-12)
        cone_ids[perm] = 0
        n_cones = 1
        cone_budgets = [k]
        if use_medoids:
            groups = [select_medoids_angular(u_work, perm, center, k)]
        else:
            groups = [rng.choice(perm, size=k, replace=False).tolist()]
    else:
        refine_cones = method != "ablation_no_spectral"
        cone_ids, centers, used_tau = build_cones(
            u_work,
            perm,
            tau=tau,
            refresh_interval=500,
            refine_iters=2 if refine_cones else 0,
            min_cone_size=max(12, int(0.005 * len(perm))) if refine_cones else 1,
            target_cones=target_cones if refine_cones else None,
        )
        n_cones = len(centers)
        assigned = perm[cone_ids[perm] >= 0]
        counts = np.bincount(cone_ids[assigned], minlength=n_cones)

        if refine_cones:
            cone_w = np.ones(n_cones, dtype=np.float64)
            for m_id in range(n_cones):
                members = assigned[cone_ids[assigned] == m_id]
                if len(members) > 0:
                    coh_m = float(np.linalg.norm(u_work[members].mean(axis=0)))
                    util_m = float(1.0 / (1.0 + np.exp(-np.clip(utility[members].mean(), -2.0, 2.0))))
                    cone_w[m_id] = (max(coh_m, 0.1) ** 0.75) * (0.6 + 0.8 * util_m)
            cone_budgets = allocate_cone_budgets(counts, k, cone_weights=cone_w).tolist()
        else:
            cone_budgets = allocate_cone_budgets(counts, k).tolist()

        groups = []
        for m_id in range(n_cones):
            km = cone_budgets[m_id]
            if km <= 0:
                continue
            members = assigned[cone_ids[assigned] == m_id]
            if not use_medoids:
                picked = rng.choice(members, size=min(km, len(members)), replace=False).tolist()
            elif method != "ablation_no_spectral":
                picked = select_flow_medoids(
                    u_work,
                    members,
                    centers[m_id],
                    utility,
                    km,
                    w_conflict=0.65 if use_conflict_pen else 0.0,
                    sem_emb=sem_emb,
                )
            else:
                picked = select_medoids_angular(u_work, members, centers[m_id], km)
            groups.append(picked)

    batches, segment_starts = schedule_flow(
        u_work,
        groups,
        cone_ids,
        losses=base_nll,
        batch_size=batch_size,
        lam=lam,
        enable_schedule=use_schedule,
        enable_two_opt=(method == "coflow"),
        enable_curriculum=(method == "coflow"),
        balance_labels=(answers if domain == "medical" and method == "coflow" else None),
        seed=seed,
    )
    selected = [i for b in batches for i in b]

    diag_den = compute_flow_diagnostics(u_den, base_nll, batches, cone_ids, sem_emb=sem_emb, segment_starts=segment_starts)
    diag_raw = compute_flow_diagnostics(u_raw, base_nll, batches, cone_ids, sem_emb=sem_emb, segment_starts=segment_starts)

    return {
        "method": method,
        "domain": domain,
        "seed": seed,
        "pool_size": n,
        "budget": len(selected),
        "ratio_pct": round(100.0 * len(selected) / max(1, n), 2),
        "batch_size": batch_size,
        "rho": rho,
        "tau_used": round(used_tau, 4),
        "lam": lam,
        "n_cones": n_cones,
        "cone_budgets": cone_budgets,
        "segment_starts": segment_starts,
        "order": [int(i) for i in selected],
        "batches": [[int(i) for i in b] for b in batches],
        "diagnostics": diag_den,
        "diagnostics_raw": diag_raw,
    }
