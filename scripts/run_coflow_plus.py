from __future__ import annotations

import argparse
from pathlib import Path

from coflow.refine import refine_selected_flow
from coflow.trainer import train_from_plan


def main() -> None:
    ap = argparse.ArgumentParser(description="Run CoFlow+ optional selective refinement and fine-tuning")
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--domain", required=True, choices=("math", "general", "medical", "code"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()

    out_dir = Path(a.out)
    refined_data = out_dir / "refined_train.jsonl"
    refined_plan = out_dir / "coflow_plus_plan.json"
    refine_selected_flow(
        data_path=a.data,
        plan_path=a.plan,
        out_data_path=refined_data,
        out_plan_path=refined_plan,
        domain=a.domain,
        workers=a.workers,
    )
    train_from_plan(
        model_path=a.model,
        data_path=refined_data,
        plan_path=refined_plan,
        out_dir=out_dir / "train",
        domain=a.domain,
        loss_mode="kl_anchored",
        epochs=a.epochs,
        lr=a.lr,
        seed=a.seed,
        cpu=a.cpu,
    )


if __name__ == "__main__":
    main()
