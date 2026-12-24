from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def _get_plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 200,
        }
    )
    return plt


def _gaussian_kde_np(vals: np.ndarray, xs: np.ndarray) -> np.ndarray:
    try:
        from scipy.stats import gaussian_kde

        return gaussian_kde(vals)(xs)
    except ImportError:
        n = len(vals)
        std = float(np.std(vals, ddof=1)) if n > 1 else 1e-3
        bw = max(std * (n ** (-0.2)), 1e-3)
        diff = (xs[:, None] - vals[None, :]) / bw
        return np.exp(-0.5 * diff * diff).mean(axis=1) / (bw * np.sqrt(2.0 * np.pi))


def _cosine_tsne_2d(x: np.ndarray, perplexity: float = 30.0, seed: int = 13, n_iter: int = 350) -> np.ndarray:
    try:
        from sklearn.manifold import TSNE

        return TSNE(
            n_components=2,
            metric="cosine",
            perplexity=perplexity,
            init="pca",
            random_state=seed,
            max_iter=1000,
        ).fit_transform(x)
    except ImportError:
        n = len(x)
        x_c = x - x.mean(axis=0, keepdims=True)
        u_svd, s_svd, _ = np.linalg.svd(x_c, full_matrices=False)
        y = u_svd[:, :2] * s_svd[:2]
        y = y / max(float(np.std(y)), 1e-6) * 1e-2

        dist = np.clip(1.0 - (x @ x.T), 0.0, 2.0)
        np.fill_diagonal(dist, 0.0)
        target_h = np.log(perplexity)
        p = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            di = np.delete(dist[i], i)
            lo, hi, beta = 1e-5, 1e4, 1.0
            for _ in range(30):
                w = np.exp(-di * beta)
                sw = max(float(w.sum()), 1e-12)
                h = np.log(sw) + beta * float((di * w).sum()) / sw
                if abs(h - target_h) < 1e-4:
                    break
                if h > target_h:
                    lo = beta
                    beta = beta * 2.0 if hi >= 1e4 else 0.5 * (lo + hi)
                else:
                    hi = beta
                    beta = 0.5 * (lo + hi)
            w = np.exp(-di * beta)
            w /= max(float(w.sum()), 1e-12)
            row = np.insert(w, i, 0.0)
            p[i] = row
        p = np.maximum((p + p.T) / (2.0 * n), 1e-12)

        vel = np.zeros_like(y)
        lr = 150.0
        for it in range(n_iter):
            p_eff = p * (4.0 if it < 80 else 1.0)
            sum_y = (y * y).sum(axis=1)
            sq = np.maximum(sum_y[:, None] + sum_y[None, :] - 2.0 * (y @ y.T), 0.0)
            num = 1.0 / (1.0 + sq)
            np.fill_diagonal(num, 0.0)
            q = np.maximum(num / max(float(num.sum()), 1e-12), 1e-12)
            pq = (p_eff - q) * num
            grad = 4.0 * ((pq.sum(axis=1)[:, None] * y) - (pq @ y))
            mom = 0.5 if it < 120 else 0.8
            vel = mom * vel - lr * grad
            y = y + vel
            y -= y.mean(axis=0, keepdims=True)
        return y


def plot_figure1_gradient_geometry(
    u: np.ndarray,
    losses: np.ndarray,
    valid_mask: np.ndarray,
    out_path: str | Path,
    seed: int = 13,
    n_ref: int = 64,
    group_cap: int = 128,
) -> dict[str, Any]:
    plt = _get_plt()
    rng = np.random.default_rng(seed)
    elig = np.flatnonzero(valid_mask)
    perm = rng.permutation(elig)
    if len(perm) > 1200:
        perm = perm[:1200]

    ref_a_idx = perm[:n_ref]
    ref_b_idx = perm[n_ref : 2 * n_ref]
    cand_idx = perm[2 * n_ref :]

    def _unit_mean(idxs: np.ndarray) -> np.ndarray:
        v = u[idxs].mean(axis=0)
        return v / max(float(np.linalg.norm(v)), 1e-12)

    dir_a = _unit_mean(ref_a_idx)
    dir_b = _unit_mean(ref_b_idx)

    cos_a = u[cand_idx] @ dir_a
    cos_b = u[cand_idx] @ dir_b
    cand_loss = losses[cand_idx]

    hi_local = np.argsort(-cand_loss)[:group_cap]
    hi_mask = np.zeros(len(cand_idx), dtype=bool)
    hi_mask[hi_local] = True

    rem = np.flatnonzero(~hi_mask)
    comp_cands = rem[cos_a[rem] > 0.10]
    comp_local = comp_cands[np.argsort(-cos_a[comp_cands])[:group_cap]]
    conf_cands = rem[cos_a[rem] < 0.0]
    conf_local = conf_cands[np.argsort(cos_a[conf_cands])[:group_cap]]

    coords = _cosine_tsne_2d(
        u[cand_idx],
        perplexity=min(30, max(5, len(cand_idx) // 10)),
        seed=seed,
    )

    def _within_conflict(local_ids: np.ndarray) -> float:
        if len(local_ids) < 2:
            return 0.0
        x = u[cand_idx[local_ids]]
        g = x @ x.T
        tri = g[np.triu_indices(len(x), k=1)]
        return float((tri < 0.0).mean())

    stats = {
        "compatible": {
            "n": int(len(comp_local)),
            "mean_cos_ref_b": round(float(cos_b[comp_local].mean()), 4) if len(comp_local) else 0.0,
            "opposing_ref_b": int((cos_b[comp_local] < 0).sum()),
            "within_conflict": round(_within_conflict(comp_local), 4),
        },
        "high_score": {
            "n": int(len(hi_local)),
            "mean_cos_ref_b": round(float(cos_b[hi_local].mean()), 4) if len(hi_local) else 0.0,
            "opposing_ref_b": int((cos_b[hi_local] < 0).sum()),
            "within_conflict": round(_within_conflict(hi_local), 4),
        },
        "conflicting": {
            "n": int(len(conf_local)),
            "mean_cos_ref_b": round(float(cos_b[conf_local].mean()), 4) if len(conf_local) else 0.0,
            "opposing_ref_b": int((cos_b[conf_local] < 0).sum()),
            "within_conflict": round(_within_conflict(conf_local), 4),
        },
    }

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 8.2))
    ax1.scatter(
        coords[comp_local, 1],
        coords[comp_local, 0],
        c="#2e9e63",
        marker="o",
        s=26,
        alpha=0.82,
        edgecolor="white",
        linewidth=0.3,
        label=f"Compatible ({len(comp_local)})",
    )
    ax1.scatter(
        coords[hi_local, 1],
        coords[hi_local, 0],
        c="#6aa2d4",
        marker="s",
        s=24,
        alpha=0.78,
        edgecolor="white",
        linewidth=0.3,
        label=f"High-Score ({len(hi_local)})",
    )
    ax1.scatter(
        coords[conf_local, 1],
        coords[conf_local, 0],
        c="#f03e5f",
        marker="^",
        s=28,
        alpha=0.82,
        edgecolor="white",
        linewidth=0.3,
        label=f"Conflicting ({len(conf_local)})",
    )
    ax1.set_title("Gradient Flow Clustering (Disjoint Ref-A/B Protocol)", fontweight="bold")
    ax1.set_xlabel("Projected Gradient Dimension 1")
    ax1.set_ylabel("Projected Gradient Dimension 2")
    ax1.legend(frameon=True, fontsize=9)
    ax1.grid(alpha=0.25, linestyle="-")

    xs = np.linspace(-1.0, 1.0, 300)
    bins = np.linspace(-1.0, 1.0, 41)
    for local_ids, color, name in (
        (comp_local, "#2e9e63", f"Compatible ({len(comp_local)})"),
        (hi_local, "#6aa2d4", f"High-Score ({len(hi_local)})"),
        (conf_local, "#f03e5f", f"Conflicting ({len(conf_local)})"),
    ):
        vals = cos_b[local_ids]
        if len(vals) < 3:
            continue
        ax2.hist(vals, bins=bins, density=True, alpha=0.25, color=color, label=name)
        if np.std(vals) > 1e-4:
            ax2.plot(xs, _gaussian_kde_np(vals, xs), color=color, linewidth=2.0)
        ax2.axvline(float(vals.mean()), color=color, linestyle="--", linewidth=1.4)
    ax2.set_xlim(-1.0, 1.0)
    ax2.set_title("Consistency Distribution (Out-of-Sample Ref B)", fontweight="bold")
    ax2.set_xlabel("Gradient Consistency Score")
    ax2.set_ylabel("Density")
    ax2.legend(frameon=True, fontsize=9)
    ax2.grid(alpha=0.25, linestyle="-")

    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return stats


def plot_figure4_sensitivity(sweeps: dict[str, Any], out_path: str | Path) -> None:
    plt = _get_plt()
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 3.6))

    sr = sweeps.get("selection_ratio", [])
    if sr:
        xs = [r["ratio_pct"] for r in sr]
        ax = axes[0]
        ax.plot(xs, [r["coherence"] for r in sr], "o-", color="#2e9e63", lw=2)
        ax.set_xlabel("Selected Data (%)")
        ax.set_ylabel("Coherence", color="#2e9e63")
        ax.set_title("Selection Ratio")
        ax2 = ax.twinx()
        ax2.plot(xs, [r["conflict"] for r in sr], "s--", color="#d95f5f", lw=1.8)
        ax2.set_ylabel("Conflict", color="#d95f5f")
        ax.grid(alpha=0.25, ls="--")

    sd = sweeps.get("sketch_dim", [])
    if sd:
        xs = [r["r"] for r in sd]
        ax = axes[1]
        ax.plot(xs, [r["coherence"] for r in sd], "o-", color="#0072b2", lw=2)
        ax.set_xscale("log", base=2)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(v) for v in xs])
        ax.set_xlabel("Sketch Dimension r")
        ax.set_ylabel("Coherence", color="#0072b2")
        ax.set_title("Sketch Dimension")
        ax2 = ax.twinx()
        ax2.plot(xs, [r["storage_mb"] for r in sd], "^--", color="#e69f00", lw=1.8)
        ax2.set_ylabel("Storage (MB)", color="#e69f00")
        ax.grid(alpha=0.25, ls="--")

    rb = sweeps.get("rho_band", [])
    if rb:
        xs = [str(r["rho"]) for r in rb]
        axes[2].bar(xs, [r["coherence"] for r in rb], color="#2e9e63", alpha=0.85, edgecolor="black", lw=0.6)
        axes[2].set_xlabel("Filter Ratio rho")
        axes[2].set_ylabel("Flow Coherence")
        axes[2].set_title("Learnable-Band Filter")
        axes[2].grid(axis="y", alpha=0.25, ls="--")

    rl = sweeps.get("rotation_lambda", [])
    cc = sweeps.get("cone_count", [])
    if rl and len(rl) >= 4:
        xs = [str(r["lambda"]) for r in rl]
        ax = axes[3]
        ax.plot(range(len(xs)), [r["rotation"] for r in rl], "o-", color="#2e9e63", lw=2)
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels(xs)
        ax.set_xlabel("Rotation Threshold lambda")
        ax.set_ylabel("Mean Rotation", color="#2e9e63")
        ax.set_title("Rotation Threshold")
        ax2 = ax.twinx()
        ax2.plot(range(len(xs)), [r["segments"] for r in rl], "s--", color="#4c78a8", lw=1.8)
        ax2.set_ylabel("Flow Segments", color="#4c78a8")
        ax.grid(alpha=0.25, ls="--")
    elif cc:
        xs = [r["n_cones"] for r in cc]
        ax = axes[3]
        ax.plot(xs, [r["coherence"] for r in cc], "o-", color="#2e9e63", lw=2)
        ax.set_xlabel("Number of Cones M")
        ax.set_ylabel("Coherence", color="#2e9e63")
        ax.set_title("Cone Count")
        ax2 = ax.twinx()
        ax2.plot(xs, [r["diversity"] for r in cc], "s--", color="#4c78a8", lw=1.8)
        ax2.set_ylabel("Semantic Diversity", color="#4c78a8")
        ax.grid(alpha=0.25, ls="--")

    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_figure3_optimization_behavior(
    diagnostics_by_method: dict[str, dict[str, Any]],
    step_logs_by_method: dict[str, list[dict[str, Any]]],
    method_specs: list[tuple[str, str, str]],
    rotation_specs: list[tuple[str, str, str]],
    out_path: str | Path,
) -> None:
    plt = _get_plt()
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 3.8))
    active = [(k, lbl, col) for k, lbl, col in method_specs if k in diagnostics_by_method]

    x = np.arange(len(active))
    w = 0.36
    conflicts = [diagnostics_by_method[k].get("conflict", 0.0) for k, _, _ in active]
    coherences = [diagnostics_by_method[k].get("coherence", 0.0) for k, _, _ in active]
    axes[0].bar(x - w / 2, conflicts, w, color="#d95f5f", label="Conflict (lower)")
    axes[0].bar(x + w / 2, coherences, w, color="#2ca02c", label="Coherence (higher)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl, _ in active], rotation=18)
    axes[0].set_title("Conflict and Coherence")
    axes[0].set_ylabel("Diagnostic Score")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25, linestyle="--")

    for k, lbl, col in active:
        d = diagnostics_by_method[k]
        div = d.get("diversity") or 0.7
        coh = d.get("coherence") or 0.4
        axes[1].scatter([div], [coh], s=95, color=col, edgecolor="black", linewidth=0.7, zorder=4)
        axes[1].annotate(lbl, (div, coh), textcoords="offset points", xytext=(5, 4), fontsize=8.5)
    axes[1].set_title("Coverage Preservation")
    axes[1].set_xlabel("Semantic Diversity")
    axes[1].set_ylabel("Flow Coherence")
    axes[1].grid(alpha=0.25, linestyle="--")

    rot_items = [
        (lbl, float(diagnostics_by_method[k]["rotation"]), col)
        for k, lbl, col in rotation_specs
        if k in diagnostics_by_method and diagnostics_by_method[k].get("rotation") is not None
    ]
    if rot_items:
        rx = np.arange(len(rot_items))
        rbars = axes[2].bar(
            rx,
            [v for _, v, _ in rot_items],
            color=[c for _, _, c in rot_items],
            edgecolor="black",
            lw=0.6,
            width=0.58,
        )
        axes[2].set_xticks(rx)
        axes[2].set_xticklabels([l for l, _, _ in rot_items], fontsize=8.5)
        axes[2].set_ylim(0, max(v for _, v, _ in rot_items) * 1.18)
        for rb, (lbl_m, rv, _) in zip(rbars, rot_items):
            axes[2].text(
                rb.get_x() + rb.get_width() / 2,
                rv + 0.02,
                f"{rv:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold" if "CoFlow" in lbl_m else "normal",
            )
        axes[2].set_title("Minibatch Rotation")
        axes[2].set_ylabel("Mean Rotation (1 - cos)")
        axes[2].grid(axis="y", alpha=0.25, linestyle="--")

    for k, lbl, col in active:
        if k in step_logs_by_method and step_logs_by_method[k]:
            losses = [s["loss"] for s in step_logs_by_method[k]]
            xs = np.linspace(0, 100, len(losses))
            axes[3].plot(xs, losses, label=lbl, color=col, linewidth=1.9, alpha=0.92)
    axes[3].set_title("Optimization Trajectory")
    axes[3].set_xlabel("Training Progress (%)")
    axes[3].set_ylabel("Training Loss")
    axes[3].legend(fontsize=8)
    axes[3].grid(alpha=0.25, linestyle="--")

    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_domain_comparison(
    table_rows: list[dict[str, Any]],
    out_path: str | Path,
    title: str = "CoFlow vs. Instruction Data Selection Baselines (4-Domain Average)",
) -> None:
    plt = _get_plt()
    names = [r["method"] for r in table_rows]
    avgs = [r["avg"] for r in table_rows]
    colors = [
        "#006d5b" if "CoFlow+" in n else ("#009e73" if "CoFlow" in n else "#6baed6")
        for n in names
    ]

    fig, ax = plt.subplots(figsize=(10.8, 4.9))
    y = np.arange(len(names))
    bars = ax.barh(y, avgs, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("Average Downstream Performance (%)")
    ax.set_title(title, fontweight="bold")
    ax.set_xlim(0, max(avgs) + 6.0)
    for bar, val, name in zip(bars, avgs, names):
        ax.text(
            val + 0.35,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}",
            va="center",
            fontsize=9,
            fontweight="bold" if "CoFlow" in name else "normal",
        )
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
