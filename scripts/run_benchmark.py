from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from baselines.selectors import BASELINE_METHODS, select_baseline
from coflow.evaluator import CODE_TASKS, GENERAL_TASKS, MATH_TASKS, MEDICAL_TASKS, evaluate_task
from coflow.probing import run_flow_probing
from coflow.selection import COFLOW_METHODS, select_subset
from coflow.trainer import train_from_plan
from coflow.utils import log, read_jsonl, write_json

DOMAIN_TASKS = {
    "math": list(MATH_TASKS),
    "general": list(GENERAL_TASKS),
    "medical": list(MEDICAL_TASKS),
    "code": list(CODE_TASKS),
}


def run_benchmark(
    model: str,
    train_data: str,
    eval_dir: str,
    out_dir: str,
    domain: str,
    methods: list[str],
    seed: int = 13,
    coflow_ratio: float = 0.041,
    baseline_ratio: float = 0.10,
    epochs: int = 3,
    lr: float = 1e-4,
    eval_limit: int | None = None,
    cpu: bool = False,
) -> None:
    out_root = Path(out_dir)
    probe_dir = out_root / "probe"
    store_path = run_flow_probing(
        model_path=model,
        data_path=train_data,
        out_dir=probe_dir,
        domain=domain,
        seed=seed,
        cpu=cpu,
    )
    store = dict(np.load(store_path, allow_pickle=False))
    rows = read_jsonl(Path(train_data))
    answers = [str(r.get("answer", "")) for r in rows]
    n_pool = len(store["base_nll"])

    summary: dict[str, dict] = {}
    for m in methods:
        is_coflow = m in COFLOW_METHODS
        ratio = coflow_ratio if is_coflow else (1.0 if m == "full" else baseline_ratio)
        budget = n_pool if m == "full" else max(1, int(round(n_pool * ratio)))
        if is_coflow:
            plan = select_subset(store, method=m, budget=budget, domain=domain, seed=seed, answers=answers)
            loss_mode = "kl_anchored" if m == "coflow" else "ce"
        elif m in BASELINE_METHODS:
            plan = select_baseline(store, method=m, budget=budget, domain=domain, seed=seed)
            loss_mode = "ce"
        else:
            raise ValueError(f"Unknown method: {m}")

        m_dir = out_root / m
        plan_path = m_dir / "plan.json"
        write_json(plan_path, plan)

        train_dir = m_dir / "train"
        train_from_plan(
            model_path=model,
            data_path=train_data,
            plan_path=plan_path,
            out_dir=train_dir,
            domain=domain,
            loss_mode=loss_mode,
            epochs=epochs,
            lr=lr,
            seed=seed,
            cpu=cpu,
        )

        adapter_dir = train_dir / "adapter"
        task_scores = {}
        for task in DOMAIN_TASKS[domain]:
            res = evaluate_task(
                model_path=model,
                data_dir=eval_dir,
                task=task,
                out_dir=m_dir / "eval" / task,
                adapter_dir=adapter_dir if adapter_dir.is_dir() else None,
                limit=eval_limit,
                seed=seed,
                cpu=cpu,
            )
            task_scores[task] = res.get("score_pct")
        vals = [v for v in task_scores.values() if v is not None]
        summary[m] = {
            "ratio_pct": plan["ratio_pct"],
            "avg_score_pct": round(float(np.mean(vals)), 2) if vals else None,
            "tasks": task_scores,
            "diagnostics": plan["diagnostics"],
        }
        log("benchmark", f"{domain}/{m}: avg={summary[m]['avg_score_pct']}")

    write_json(out_root / "benchmark_summary.json", summary)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run CoFlow and comparison baselines on a domain")
    ap.add_argument("--model", required=True)
    ap.add_argument("--train-data", required=True)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--domain", required=True, choices=tuple(DOMAIN_TASKS.keys()))
    ap.add_argument("--methods", nargs="+", default=["coflow", "random", "entropy_min"])
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--coflow-ratio", type=float, default=0.041)
    ap.add_argument("--baseline-ratio", type=float, default=0.10)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--eval-limit", type=int, default=None)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    run_benchmark(
        model=a.model,
        train_data=a.train_data,
        eval_dir=a.eval_dir,
        out_dir=a.out,
        domain=a.domain,
        methods=a.methods,
        seed=a.seed,
        coflow_ratio=a.coflow_ratio,
        baseline_ratio=a.baseline_ratio,
        epochs=a.epochs,
        lr=a.lr,
        eval_limit=a.eval_limit,
        cpu=a.cpu,
    )


if __name__ == "__main__":
    main()
