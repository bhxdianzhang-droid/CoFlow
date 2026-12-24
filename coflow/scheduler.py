from __future__ import annotations

from collections import defaultdict
import numpy as np


def _batch_direction(u: np.ndarray, batch: list[int]) -> np.ndarray:
    v = u[batch].sum(axis=0)
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 1e-12 else np.zeros(u.shape[1], dtype=np.float64)


def _pack_groups_into_batches(
    groups: list[list[int]],
    losses: np.ndarray,
    batch_size: int,
    enable_curriculum: bool = True,
    balance_labels: list[str] | None = None,
) -> list[list[int]]:
    ordered_groups: list[list[int]] = []
    for g in groups:
        if not g:
            continue
        if enable_curriculum:
            g_sorted = sorted(g, key=lambda idx: float(losses[idx]))
        else:
            g_sorted = list(g)
        ordered_groups.append(g_sorted)

    if balance_labels is not None:
        all_items = [i for g in ordered_groups for i in g]
        n_batches = max(1, (len(all_items) + batch_size - 1) // batch_size)
        by_label: dict[str, list[int]] = defaultdict(list)
        for idx in all_items:
            lbl = str(balance_labels[idx]).strip().upper()[:1]
            by_label[lbl].append(idx)
        buckets: list[list[int]] = [[] for _ in range(n_batches)]
        cursor = 0
        for lbl in sorted(by_label.keys()):
            for idx in by_label[lbl]:
                buckets[cursor % n_batches].append(idx)
                cursor += 1
        return [b for b in buckets if b]

    full_batches: list[list[int]] = []
    tails: list[list[int]] = []
    for g in sorted(ordered_groups, key=len, reverse=True):
        n_full = (len(g) // batch_size) * batch_size
        for s in range(0, n_full, batch_size):
            full_batches.append(g[s : s + batch_size])
        if n_full < len(g):
            tails.append(g[n_full:])

    if tails:
        cur: list[int] = []
        for t in tails:
            if len(cur) + len(t) <= batch_size:
                cur.extend(t)
            else:
                if cur:
                    full_batches.append(cur)
                cur = list(t)
        if cur:
            full_batches.append(cur)
    return full_batches


def _two_opt_segment(dirs: np.ndarray, seg: list[int]) -> list[int]:
    if len(seg) <= 3:
        return seg
    best = list(seg)
    improved = True
    iters = 0
    while improved and iters < 20:
        improved = False
        iters += 1
        for i in range(1, len(best) - 1):
            for j in range(i + 1, len(best)):
                a, b = best[i - 1], best[i]
                c = best[j]
                old_cost = 1.0 - float(dirs[a] @ dirs[b])
                new_cost = 1.0 - float(dirs[a] @ dirs[c])
                if j + 1 < len(best):
                    d = best[j + 1]
                    old_cost += 1.0 - float(dirs[c] @ dirs[d])
                    new_cost += 1.0 - float(dirs[b] @ dirs[d])
                if new_cost + 1e-9 < old_cost:
                    best[i : j + 1] = reversed(best[i : j + 1])
                    improved = True
    return best


def schedule_flow(
    u: np.ndarray,
    groups: list[list[int]],
    cone_ids: np.ndarray,
    losses: np.ndarray,
    batch_size: int = 16,
    lam: float = 0.40,
    enable_schedule: bool = True,
    enable_two_opt: bool = True,
    enable_curriculum: bool = True,
    balance_labels: list[str] | None = None,
    seed: int = 13,
) -> tuple[list[list[int]], list[int]]:
    batches = _pack_groups_into_batches(
        groups,
        losses=losses,
        batch_size=batch_size,
        enable_curriculum=enable_curriculum,
        balance_labels=balance_labels,
    )
    if len(batches) <= 1:
        return batches, [0] if batches else []

    rng = np.random.default_rng(seed)
    if not enable_schedule:
        perm = rng.permutation(len(batches))
        return [batches[int(i)] for i in perm], [0]

    dirs = np.stack([_batch_direction(u, b) for b in batches], axis=0)
    max_cone = int(max(0, cone_ids.max())) + 1
    cone_budget = np.zeros(max_cone, dtype=np.int64)
    batch_cones: list[tuple[np.ndarray, np.ndarray]] = []
    for b in batches:
        c = cone_ids[b]
        c_valid = c[c >= 0]
        if len(c_valid):
            uniq, cnt = np.unique(c_valid, return_counts=True)
            cone_budget[uniq] += cnt
            batch_cones.append((uniq, cnt))
        else:
            batch_cones.append((np.array([0]), np.array([len(b)])))

    left = np.ones(len(batches), dtype=bool)
    ordered_idx: list[int] = []
    segment_starts: list[int] = []
    segments: list[list[int]] = []

    prev: int | None = None
    while left.any():
        rem = np.flatnonzero(left)
        chosen: int | None = None
        if prev is not None:
            rots = np.clip(1.0 - dirs[rem] @ dirs[prev], 0.0, 2.0)
            ok = np.flatnonzero((rots > 1e-12) & (rots <= lam + 1e-12))
            if len(ok) > 0:
                chosen = int(rem[ok[int(np.argmin(rots[ok]))]])
        if chosen is None:
            segment_starts.append(len(ordered_idx))
            segments.append([])
            if prev is not None:
                rots = np.clip(1.0 - dirs[rem] @ dirs[prev], 0.0, 2.0)
                chosen = int(rem[int(np.argmin(rots))])
            else:
                best_cone = int(np.argmax(cone_budget))
                match = [int(j) for j in rem if best_cone in batch_cones[int(j)][0]]
                chosen = match[0] if match else int(rem[0])
        left[chosen] = False
        ordered_idx.append(chosen)
        segments[-1].append(chosen)
        uniq, cnt = batch_cones[chosen]
        cone_budget[uniq] = np.maximum(0, cone_budget[uniq] - cnt)
        prev = chosen

    if enable_two_opt:
        refined_idx: list[int] = []
        new_starts: list[int] = []
        for seg in segments:
            new_starts.append(len(refined_idx))
            refined_idx.extend(_two_opt_segment(dirs, seg))
        ordered_idx = refined_idx
        segment_starts = new_starts

    return [batches[i] for i in ordered_idx], segment_starts
