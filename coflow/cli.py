from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from coflow.evaluator import CODE_TASKS, GENERAL_TASKS, MATH_TASKS, MEDICAL_TASKS, evaluate_task
from coflow.judge import judge_pairwise
from coflow.refine import refine_selected_flow
from coflow.selection import COFLOW_METHODS, select_subset
from coflow.sweeps import run_sensitivity_sweeps
from coflow.utils import log, read_jsonl, write_json


def _cmd_probe(args: argparse.Namespace) -> None:
    from coflow.probing import run_flow_probing

    run_flow_probing(
        model_path=args.model,
        data_path=args.data,
        out_dir=args.out,
        domain=args.domain,
        target_path=args.target,
        seed=args.seed,
        rho=args.rho,
        sketch_dim=args.sketch_dim,
        probe_layers=args.probe_layers,
        lora_rank=args.lora_rank,
        warmup_ratio=args.warmup_ratio,
        warmup_epochs=args.warmup_epochs,
        warmup_lr=args.warmup_lr,
        max_length=args.max_length,
        score_batch=args.score_batch,
        subspace_dim=args.subspace_dim,
        pool_limit=args.pool_limit,
        probe_all=args.probe_all,
        cpu=args.cpu,
    )


def _cmd_select(args: argparse.Namespace) -> None:
    store = dict(np.load(args.probe, allow_pickle=False))
    answers = None
    if args.data:
        rows = read_jsonl(Path(args.data))
        answers = [str(r.get("answer", "")) for r in rows]
    budget = args.budget if args.budget is not None else max(1, int(round(len(store["base_nll"]) * args.ratio)))
    plan = select_subset(
        store=store,
        method=args.method,
        budget=budget,
        domain=args.domain,
        seed=args.seed,
        rho=args.rho,
        tau=args.tau,
        lam=args.lam,
        batch_size=args.batch_size,
        target_cones=args.target_cones,
        answers=answers,
    )
    write_json(Path(args.out), plan)
    d = plan["diagnostics"]
    log(
        "select",
        f"Saved {args.out} | method={args.method} k={plan['budget']} ({plan['ratio_pct']}%) "
        f"cones={plan['n_cones']} conflict={d.get('conflict')} coh={d.get('coherence')} "
        f"rot={d.get('rotation')} div={d.get('diversity')}",
    )


def _cmd_train(args: argparse.Namespace) -> None:
    from coflow.trainer import train_from_plan

    train_from_plan(
        model_path=args.model,
        data_path=args.data,
        plan_path=args.plan,
        out_dir=args.out,
        domain=args.domain,
        finetune_mode=args.finetune_mode,
        loss_mode=args.loss_mode,
        epochs=args.epochs,
        lr=args.lr,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        max_length=args.max_length,
        micro_tokens=args.micro_tokens,
        kl_weight=args.kl_weight,
        dynamic_gamma=args.dynamic_gamma,
        seed=args.seed,
        cpu=args.cpu,
    )


def _cmd_eval(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from coflow.lora import load_lora
    from coflow.utils import is_local_model, resolve_model_and_tokenizer

    tasks = args.tasks or (
        list(MATH_TASKS)
        if args.domain == "math"
        else (
            list(MEDICAL_TASKS)
            if args.domain == "medical"
            else (list(CODE_TASKS) if args.domain == "code" else list(GENERAL_TASKS))
        )
    )
    all_done = all((Path(args.out) / t / "summary.json").is_file() for t in tasks)
    model_obj = None
    tok_obj = None
    if not all_done:
        device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
        resolved, tok_dir = resolve_model_and_tokenizer(args.model)
        local_only = is_local_model(args.model)
        tok_obj = AutoTokenizer.from_pretrained(tok_dir, local_files_only=local_only, trust_remote_code=True)
        dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
        model_obj = AutoModelForCausalLM.from_pretrained(
            resolved,
            torch_dtype=dtype,
            local_files_only=local_only,
            trust_remote_code=True,
            attn_implementation="sdpa",
        ).to(device)
        if args.adapter is not None and Path(args.adapter).is_dir():
            load_lora(model_obj, Path(args.adapter), merge=True)
        model_obj.eval()

    results = {}
    for t in tasks:
        res = evaluate_task(
            model_path=args.model,
            data_dir=args.data_dir,
            task=t,
            out_dir=Path(args.out) / t,
            adapter_dir=args.adapter,
            demos_path=args.demos,
            limit=args.limit,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            code_samples=args.code_samples,
            seed=args.seed,
            cpu=args.cpu,
            model_obj=model_obj,
            tokenizer_obj=tok_obj,
        )
        results[t] = res
    if model_obj is not None:
        del model_obj
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    scored = [v["score_pct"] for v in results.values() if v.get("score_pct") is not None]
    avg = round(float(np.mean(scored)), 2) if scored else None
    write_json(Path(args.out) / "domain_summary.json", {"domain": args.domain, "avg_score_pct": avg, "tasks": results})
    log("eval", f"Domain={args.domain} avg={avg} -> {Path(args.out) / 'domain_summary.json'}")


def _cmd_judge(args: argparse.Namespace) -> None:
    judge_pairwise(
        candidate_preds_path=args.candidate,
        reference_preds_path=args.reference,
        out_path=args.out,
        max_items=args.max_items,
        workers=args.workers,
        swap_positions=not args.no_swap,
    )


def _cmd_refine(args: argparse.Namespace) -> None:
    refine_selected_flow(
        data_path=args.data,
        plan_path=args.plan,
        out_data_path=args.out_data,
        out_plan_path=args.out_plan,
        domain=args.domain,
        workers=args.workers,
        medical_rationale=not args.no_medical_rationale,
    )


def _cmd_sweeps(args: argparse.Namespace) -> None:
    run_sensitivity_sweeps(
        probe_path=args.probe,
        data_path=args.data,
        out_path=args.out,
        domain=args.domain,
        seed=args.seed,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="coflow", description="CoFlow: Gradient Flow Compatible Data Selection")
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("probe", help="Stage 1: Flow probing and spectral signature extraction")
    pr.add_argument("--model", required=True)
    pr.add_argument("--data", required=True)
    pr.add_argument("--out", required=True)
    pr.add_argument("--domain", default="math", choices=("math", "general", "medical", "code"))
    pr.add_argument("--target", default=None, help="Optional reference JSONL for target-direction alignment")
    pr.add_argument("--seed", type=int, default=13)
    pr.add_argument("--rho", type=float, default=0.10)
    pr.add_argument("--sketch-dim", type=int, default=1024)
    pr.add_argument("--probe-layers", type=int, default=6)
    pr.add_argument("--lora-rank", type=int, default=16)
    pr.add_argument("--warmup-ratio", type=float, default=0.02)
    pr.add_argument("--warmup-epochs", type=int, default=2)
    pr.add_argument("--warmup-lr", type=float, default=2e-4)
    pr.add_argument("--max-length", type=int, default=1536)
    pr.add_argument("--score-batch", type=int, default=8)
    pr.add_argument("--subspace-dim", type=int, default=48)
    pr.add_argument("--pool-limit", type=int, default=None)
    pr.add_argument("--probe-all", action="store_true")
    pr.add_argument("--cpu", action="store_true")
    pr.set_defaults(func=_cmd_probe)

    sl = sub.add_parser("select", help="Stage 2 & 3: Cone-compatible selection and smooth flow scheduling")
    sl.add_argument("--probe", required=True, help="Path to probe_store.npz")
    sl.add_argument("--out", required=True, help="Output plan JSON")
    sl.add_argument("--method", default="coflow", choices=COFLOW_METHODS)
    sl.add_argument("--domain", default="math", choices=("math", "general", "medical", "code"))
    sl.add_argument("--data", default=None, help="Optional source JSONL for label stratification")
    sl.add_argument("--budget", type=int, default=None)
    sl.add_argument("--ratio", type=float, default=0.041)
    sl.add_argument("--seed", type=int, default=13)
    sl.add_argument("--rho", type=float, default=0.10)
    sl.add_argument("--tau", type=float, default=0.10)
    sl.add_argument("--lam", type=float, default=0.40)
    sl.add_argument("--batch-size", type=int, default=16)
    sl.add_argument("--target-cones", type=int, default=14)
    sl.set_defaults(func=_cmd_select)

    tr = sub.add_parser("train", help="Stage 4: Stabilized instruction fine-tuning")
    tr.add_argument("--model", required=True)
    tr.add_argument("--data", required=True)
    tr.add_argument("--plan", required=True)
    tr.add_argument("--out", required=True)
    tr.add_argument("--domain", default="math", choices=("math", "general", "medical", "code"))
    tr.add_argument("--finetune-mode", default="lora", choices=("lora", "full"))
    tr.add_argument("--loss-mode", default="kl_anchored", choices=("ce", "dynamic", "kl_anchored"))
    tr.add_argument("--epochs", type=int, default=3)
    tr.add_argument("--lr", type=float, default=1e-4)
    tr.add_argument("--lora-rank", type=int, default=32)
    tr.add_argument("--lora-alpha", type=float, default=64.0)
    tr.add_argument("--max-length", type=int, default=1536)
    tr.add_argument("--micro-tokens", type=int, default=2048)
    tr.add_argument("--kl-weight", type=float, default=0.05)
    tr.add_argument("--dynamic-gamma", type=float, default=0.30)
    tr.add_argument("--seed", type=int, default=13)
    tr.add_argument("--cpu", action="store_true")
    tr.set_defaults(func=_cmd_train)

    ev = sub.add_parser("eval", help="Stage 5: Multi-domain benchmark evaluation")
    ev.add_argument("--model", required=True)
    ev.add_argument("--data-dir", required=True)
    ev.add_argument("--out", required=True)
    ev.add_argument("--domain", default="math", choices=("math", "general", "medical", "code"))
    ev.add_argument("--adapter", default=None)
    ev.add_argument("--demos", default=None)
    ev.add_argument("--tasks", nargs="*", default=None)
    ev.add_argument("--limit", type=int, default=None)
    ev.add_argument("--batch-size", type=int, default=24)
    ev.add_argument("--max-new-tokens", type=int, default=None)
    ev.add_argument("--code-samples", type=int, default=5)
    ev.add_argument("--seed", type=int, default=13)
    ev.add_argument("--cpu", action="store_true")
    ev.set_defaults(func=_cmd_eval)

    jg = sub.add_parser("judge", help="Position-debiased LLM pairwise judging")
    jg.add_argument("--candidate", required=True)
    jg.add_argument("--reference", required=True)
    jg.add_argument("--out", required=True)
    jg.add_argument("--max-items", type=int, default=120)
    jg.add_argument("--workers", type=int, default=12)
    jg.add_argument("--no-swap", action="store_true")
    jg.set_defaults(func=_cmd_judge)

    rf = sub.add_parser("refine", help="CoFlow+: Optional selective refinement on selected flow medoids")
    rf.add_argument("--data", required=True)
    rf.add_argument("--plan", required=True)
    rf.add_argument("--out-data", required=True)
    rf.add_argument("--out-plan", required=True)
    rf.add_argument("--domain", required=True, choices=("math", "general", "medical", "code"))
    rf.add_argument("--workers", type=int, default=16)
    rf.add_argument("--no-medical-rationale", action="store_true")
    rf.set_defaults(func=_cmd_refine)

    sw = sub.add_parser("sweeps", help="Hyperparameter sensitivity sweeps on probe store")
    sw.add_argument("--probe", required=True)
    sw.add_argument("--data", default=None)
    sw.add_argument("--out", required=True)
    sw.add_argument("--domain", default="math", choices=("math", "general", "medical", "code"))
    sw.add_argument("--seed", type=int, default=13)
    sw.set_defaults(func=_cmd_sweeps)

    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
