from __future__ import annotations

import argparse

from scripts.run_benchmark import run_benchmark


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 14B scaling evaluation for CoFlow vs baselines")
    ap.add_argument("--model", default="Qwen/Qwen2.5-14B")
    ap.add_argument("--train-data", required=True)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--eval-limit", type=int, default=None)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    run_benchmark(
        model=a.model,
        train_data=a.train_data,
        eval_dir=a.eval_dir,
        out_dir=a.out,
        domain="math",
        methods=["coflow", "instructdiff", "random"],
        seed=a.seed,
        coflow_ratio=0.041,
        baseline_ratio=0.10,
        epochs=a.epochs,
        lr=a.lr,
        eval_limit=a.eval_limit,
        cpu=a.cpu,
    )


if __name__ == "__main__":
    main()
