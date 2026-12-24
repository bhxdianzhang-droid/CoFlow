from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from coflow.diagnostics import spectral_flow_denoise
from coflow.selection import build_cones, select_subset
from coflow.utils import read_jsonl, write_json


def run_sensitivity_sweeps(
    probe_path: str | Path,
    data_path: str | Path | None,
    out_path: str | Path,
    domain: str = "math",
    seed: int = 13,
) -> dict[str, Any]:
    store = dict(np.load(probe_path, allow_pickle=False))
    n = len(store["base_nll"])
    u_raw = store["u_raw"].astype(np.float64)
    u_den = store["u_denoised"].astype(np.float64)
    base_nll = store["base_nll"].astype(np.float64)
    valid = store["valid_mask"].astype(bool)

    ratio_rows = []
    for pct in (1.0, 2.0, 4.1, 10.0, 20.0):
        k = max(1, int(round(n * pct / 100.0)))
        pl = select_subset(store, "coflow", budget=k, domain=domain, seed=seed, batch_size=16)
        d = pl["diagnostics"]
        ratio_rows.append(
            {
                "ratio_pct": pct,
                "selected": k,
                "conflict": d["conflict"],
                "coherence": d["coherence"],
                "rotation": d["rotation"],
                "diversity": d["diversity"],
            }
        )

    dim_rows = []
    for r in (128, 256, 512, 1024):
        if r > u_raw.shape[1]:
            continue
        sub_raw = u_raw[:, :r].copy()
        sub_raw /= np.maximum(np.linalg.norm(sub_raw, axis=1, keepdims=True), 1e-12)
        sub_den = spectral_flow_denoise(sub_raw, fit_mask=valid, subspace_dim=min(48, r // 2))
        s_tmp = dict(store)
        s_tmp["u_raw"] = sub_raw.astype(np.float32)
        s_tmp["u_denoised"] = sub_den
        pl = select_subset(s_tmp, "coflow", budget=max(1, int(round(n * 0.041))), domain=domain, seed=seed, batch_size=16)
        d = pl["diagnostics"]
        dim_rows.append(
            {
                "r": r,
                "storage_mb": round(n * r * 4 / 1e6, 1),
                "conflict": d["conflict"],
                "coherence": d["coherence"],
                "rotation": d["rotation"],
                "diversity": d["diversity"],
            }
        )

    rho_rows = []
    for rho in (0.0, 0.05, 0.10, 0.20, 0.30):
        pl = select_subset(store, "coflow", budget=max(1, int(round(n * 0.041))), domain=domain, seed=seed, rho=rho, batch_size=16)
        d = pl["diagnostics"]
        rho_rows.append(
            {
                "rho": rho,
                "retained": int(round(n * (1.0 - 2.0 * rho))),
                "conflict": d["conflict"],
                "coherence": d["coherence"],
                "diversity": d["diversity"],
            }
        )

    cone_rows = []
    for m_target in (6, 10, 14, 20, 28):
        pl = select_subset(
            store, "coflow", budget=max(1, int(round(n * 0.041))), domain=domain, seed=seed, target_cones=m_target, batch_size=16
        )
        d = pl["diagnostics"]
        cone_rows.append(
            {
                "target_cones": m_target,
                "n_cones": pl["n_cones"],
                "tau_used": pl["tau_used"],
                "conflict": d["conflict"],
                "coherence": d["coherence"],
                "diversity": d["diversity"],
            }
        )

    lam_rows = []
    for lam in (0.25, 0.30, 0.40, 0.50, 0.65, 2.0):
        pl = select_subset(store, "coflow", budget=max(1, int(round(n * 0.041))), domain=domain, seed=seed, lam=lam, batch_size=16)
        d = pl["diagnostics"]
        lam_rows.append({"lambda": lam, "rotation": d["rotation"], "segments": d["n_segments"], "conflict": d["conflict"]})

    sample_decisions = []
    if data_path and Path(data_path).is_file():
        cf_pl = select_subset(store, "coflow", budget=max(1, int(round(n * 0.041))), domain=domain, seed=seed, batch_size=16)
        cone_ids, centers, _ = build_cones(
            u_den, np.flatnonzero(valid), tau=0.10, refine_iters=2, min_cone_size=max(12, int(0.005 * valid.sum())), target_cones=14
        )
        raw_rows = read_jsonl(Path(data_path))
        q_lo, q_hi = np.quantile(base_nll, [0.10, 0.90])
        all_align = (u_den @ centers.T).max(axis=1)
        for rank_k, idx in enumerate(cf_pl["order"][:3], 1):
            sample_decisions.append(
                {
                    "tag": f"S{rank_k}",
                    "idx": int(idx),
                    "nll": round(float(base_nll[idx]), 2),
                    "alignment": round(float(all_align[idx]), 2),
                    "decision": f"selected (medoid rank {rank_k})",
                    "snippet": raw_rows[idx]["prompt"][:110].replace("\n", " "),
                }
            )
        hi_rej = np.flatnonzero(base_nll > q_hi)
        if len(hi_rej):
            idx = int(hi_rej[np.argmax(base_nll[hi_rej])])
            sample_decisions.append(
                {
                    "tag": "R1",
                    "idx": idx,
                    "nll": round(float(base_nll[idx]), 2),
                    "alignment": round(float(all_align[idx]), 2),
                    "decision": "removed by learnable band (upper tail)",
                    "snippet": raw_rows[idx]["prompt"][:110].replace("\n", " "),
                }
            )
        lo_rej = np.flatnonzero(base_nll < q_lo)
        if len(lo_rej):
            idx = int(lo_rej[np.argmin(base_nll[lo_rej])])
            sample_decisions.append(
                {
                    "tag": "R2",
                    "idx": idx,
                    "nll": round(float(base_nll[idx]), 2),
                    "alignment": round(float(all_align[idx]), 2),
                    "decision": "removed by learnable band (lower tail)",
                    "snippet": raw_rows[idx]["prompt"][:110].replace("\n", " "),
                }
            )
        cone_rej = np.flatnonzero(valid & (cone_ids < 0))
        if len(cone_rej) >= 2:
            worst = cone_rej[np.argsort(all_align[cone_rej])[:2]]
            for rk, idx in enumerate(worst, 3):
                sample_decisions.append(
                    {
                        "tag": f"R{rk}",
                        "idx": int(idx),
                        "nll": round(float(base_nll[idx]), 2),
                        "alignment": round(float(all_align[idx]), 2),
                        "decision": "removed by cone compatibility threshold",
                        "snippet": raw_rows[int(idx)]["prompt"][:110].replace("\n", " "),
                    }
                )

    out = {
        "domain": domain,
        "pool_size": n,
        "selection_ratio": ratio_rows,
        "sketch_dim": dim_rows,
        "rho_band": rho_rows,
        "cone_count": cone_rows,
        "rotation_lambda": lam_rows,
        "sample_decisions": sample_decisions,
    }
    write_json(Path(out_path), out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--domain", default="math")
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    run_sensitivity_sweeps(a.probe, a.data, a.out, domain=a.domain, seed=a.seed)
