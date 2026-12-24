from __future__ import annotations

import argparse
import json
from pathlib import Path
import zipfile

import numpy as np

from coflow.plotting import (
    plot_domain_comparison,
    plot_figure1_gradient_geometry,
    plot_figure3_optimization_behavior,
    plot_figure4_sensitivity,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Render CoFlow publication figures from auditable JSON results")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--assets-dir", default="assets")
    ap.add_argument("--fig1-signatures", default=None)
    a = ap.parse_args()

    res_dir = Path(a.results_dir)
    assets_dir = Path(a.assets_dir)
    assets_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads((res_dir / "benchmark_summary.json").read_text(encoding="utf-8"))

    if a.fig1_signatures:
        sig_path = Path(a.fig1_signatures)
        if sig_path.suffix == ".zip":
            with zipfile.ZipFile(sig_path) as zf:
                member = next(m for m in zf.namelist() if m.endswith("signatures.npz"))
                with zf.open(member) as f:
                    data = dict(np.load(f, allow_pickle=False))
        else:
            data = dict(np.load(sig_path, allow_pickle=False))
        u = data["u"] if "u" in data else data["u_denoised"]
        if "losses" in data:
            losses = data["losses"]
        elif "base_nll" in data:
            losses = data["base_nll"]
        else:
            nll = data["nll"]
            losses = nll.mean(axis=0) if nll.ndim == 2 else nll
        if "valid_mask" in data:
            valid = data["valid_mask"].astype(bool)
        else:
            q_lo, q_hi = np.quantile(losses, [0.10, 0.90])
            valid = (losses >= q_lo) & (losses <= q_hi)
        stats = plot_figure1_gradient_geometry(
            u=u.astype(np.float64),
            losses=losses.astype(np.float64),
            valid_mask=valid.astype(bool),
            out_path=assets_dir / "fig1_gradient_flow.png",
            seed=13,
        )
        (res_dir / "evals" / "fig1_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        print("[render_figures] rendered fig1_gradient_flow.png:", stats)

    fig3_path = res_dir / "evals" / "fig3_trajectories.json"
    if fig3_path.is_file():
        fig3 = json.loads(fig3_path.read_text(encoding="utf-8"))
        method_specs = [
            ("random", "Random", "#8c8c8c"),
            ("entropy_min", "Entropy", "#e69f00"),
            ("instructdiff", "InstructDiff", "#56b4e9"),
            ("less", "LESS", "#0072b2"),
            ("coflow", "CoFlow", "#009e73"),
        ]
        rotation_specs = [
            ("coflow", "CoFlow\n(Scheduled)", "#009e73"),
            ("random", "Random\n10%", "#8c8c8c"),
            ("ablation_no_cone", "w/o\nCone", "#e69f00"),
            ("ablation_no_schedule", "w/o\nSchedule", "#d95f5f"),
        ]
        plot_figure3_optimization_behavior(
            diagnostics_by_method=fig3["diagnostics"],
            step_logs_by_method=fig3["steps"],
            method_specs=method_specs,
            rotation_specs=rotation_specs,
            out_path=assets_dir / "fig3_optimization_behavior.png",
        )
        print("[render_figures] rendered fig3_optimization_behavior.png")

    sens_path = res_dir / "evals" / "sensitivity_math.json"
    if sens_path.is_file():
        sens = json.loads(sens_path.read_text(encoding="utf-8"))
        plot_figure4_sensitivity(sens, assets_dir / "fig4_sensitivity.png")
        print("[render_figures] rendered fig4_sensitivity.png")

    table_rows = sorted(
        [
            {"method": f"{r['method']} ({r['data']})", "avg": r["avg"]}
            for r in summary["main_benchmark_table1"]
        ],
        key=lambda x: -x["avg"],
    )
    plot_domain_comparison(
        table_rows,
        assets_dir / "fig5_benchmark_summary.png",
        title="CoFlow (4.1%) vs. Instruction Data Selection Baselines (4-Domain Average)",
    )
    print("[render_figures] rendered fig5_benchmark_summary.png")


if __name__ == "__main__":
    main()
