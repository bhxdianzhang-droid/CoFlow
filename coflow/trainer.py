from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from coflow.lora import attach_lora, disable_lora, save_lora
from coflow.utils import (
    encode_sft_example,
    is_local_model,
    log,
    read_json,
    read_jsonl,
    resolve_model_and_tokenizer,
    seed_everything,
    write_json,
)


def _micro_batches(
    rows: list[int],
    encoded: list[tuple[list[int], int]],
    max_tokens: int = 2048,
) -> list[list[int]]:
    sorted_rows = sorted(rows, key=lambda idx: len(encoded[idx][0]))
    chunks: list[list[int]] = []
    cur: list[int] = []
    for idx in sorted_rows:
        seq_len = len(encoded[idx][0])
        if cur and (len(cur) + 1) * seq_len > max_tokens:
            chunks.append(cur)
            cur = []
        cur.append(idx)
    if cur:
        chunks.append(cur)
    return chunks


def _compute_microbatch_loss(
    model: torch.nn.Module,
    encoded: list[tuple[list[int], int]],
    rows: list[int],
    pad_id: int,
    device: torch.device,
    loss_mode: str = "ce",
    dynamic_gamma: float = 0.30,
    kl_weight: float = 0.05,
) -> torch.Tensor:
    width = max(len(encoded[i][0]) - 1 for i in rows)
    input_ids = torch.full((len(rows), width), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((len(rows), width), dtype=torch.long, device=device)
    resp_mask = torch.zeros((len(rows), width), dtype=torch.bool, device=device)
    targets: list[torch.Tensor] = []
    inv_lens: list[torch.Tensor] = []

    for j, i in enumerate(rows):
        seq, p_len = encoded[i]
        end = len(seq) - 1
        input_ids[j, :end] = torch.tensor(seq[:-1], dtype=torch.long, device=device)
        attn_mask[j, :end] = 1
        resp_mask[j, p_len - 1 : end] = True
        y = torch.tensor(seq[p_len:], dtype=torch.long, device=device)
        targets.append(y)
        inv_lens.append(torch.full((len(y),), 1.0 / float(max(1, len(y))), device=device, dtype=torch.float32))

    hidden = model.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False, return_dict=True).last_hidden_state
    resp_h = hidden[resp_mask]
    y_all = torch.cat(targets, dim=0)
    w_all = torch.cat(inv_lens, dim=0)

    ref_resp_h = None
    if loss_mode == "kl_anchored" and kl_weight > 0.0:
        with torch.no_grad(), disable_lora(model):
            ref_h = model.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False, return_dict=True).last_hidden_state
            ref_resp_h = ref_h[resp_mask]

    total_loss = torch.zeros((), device=device, dtype=torch.float32)
    chunk_sz = 256
    for start in range(0, y_all.numel(), chunk_sz):
        end = start + chunk_sz
        logits = model.lm_head(resp_h[start:end]).float()
        y_c = y_all[start:end]
        w_c = w_all[start:end]

        log_p = F.log_softmax(logits, dim=-1)
        ce = -log_p.gather(-1, y_c.unsqueeze(-1)).squeeze(-1)

        if loss_mode in ("dynamic", "kl_anchored"):
            p_gold = log_p.detach().gather(-1, y_c.unsqueeze(-1)).squeeze(-1).exp()
            dyn_w = p_gold.clamp(min=0.05, max=1.0).pow(dynamic_gamma)
            dyn_w = dyn_w / dyn_w.mean().clamp_min(1e-4)
            tok_loss = ce * dyn_w
        else:
            tok_loss = ce

        if ref_resp_h is not None:
            with torch.no_grad():
                ref_logits = model.lm_head(ref_resp_h[start:end]).float()
                ref_log_p = F.log_softmax(ref_logits, dim=-1)
                ref_p = ref_log_p.exp()
            kl = (ref_p * (ref_log_p - log_p)).sum(dim=-1).clamp(min=0.0, max=20.0)
            tok_loss = tok_loss + kl_weight * kl

        total_loss = total_loss + (tok_loss * w_c).sum()

    return total_loss


def train_from_plan(
    model_path: str | Path,
    data_path: str | Path,
    plan_path: str | Path,
    out_dir: str | Path,
    domain: str = "math",
    finetune_mode: str = "lora",
    loss_mode: str = "ce",
    epochs: int = 3,
    lr: float = 1e-4,
    lora_rank: int = 32,
    lora_alpha: float = 64.0,
    lora_dropout: float = 0.05,
    max_length: int = 1536,
    micro_tokens: int = 2048,
    kl_weight: float = 0.05,
    dynamic_gamma: float = 0.30,
    seed: int = 13,
    cpu: bool = False,
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done_marker = out_dir / "train_summary.json"
    if done_marker.is_file():
        log("train", f"Skipping already-completed training at {out_dir}")
        return out_dir

    plan = read_json(Path(plan_path))
    batches: list[list[int]] = plan["batches"]
    seed_everything(seed)

    device = torch.device("cpu" if cpu or not torch.cuda.is_available() else "cuda")
    resolved, tok_dir = resolve_model_and_tokenizer(model_path)
    local_only = is_local_model(model_path)

    rows = read_jsonl(Path(data_path))
    tokenizer = AutoTokenizer.from_pretrained(tok_dir, local_files_only=local_only, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    needed = sorted({i for b in batches for i in b})
    encoded_map: dict[int, tuple[list[int], int]] = {
        i: encode_sft_example(tokenizer, domain, rows[i], max_length=max_length) for i in needed
    }
    encoded: list[Any] = [None] * len(rows)
    for i, item in encoded_map.items():
        encoded[i] = item

    dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        resolved,
        torch_dtype=dtype,
        local_files_only=local_only,
        trust_remote_code=True,
        attn_implementation="sdpa",
    ).to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_meta = None
    if finetune_mode == "lora":
        trainable, lora_meta = attach_lora(
            model,
            rank=lora_rank,
            alpha=lora_alpha,
            dropout=lora_dropout,
            init_scale_b=0.0,
            seed=seed,
        )
    else:
        for p in model.parameters():
            p.requires_grad_(True)
        trainable = list(model.parameters())

    model.train()
    optimizer = torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
    total_steps = epochs * len(batches)
    warmup_steps = max(1, int(math.ceil(0.05 * total_steps)))

    log(
        "train",
        f"method={plan['method']} domain={domain} mode={finetune_mode}/{loss_mode} "
        f"k={plan['budget']} batches/ep={len(batches)} steps={total_steps} lr={lr}",
    )

    step_logs: list[dict[str, Any]] = []
    t0 = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for step in range(total_steps):
        batch_rows = batches[step % len(batches)]
        if step < warmup_steps:
            cur_lr = lr * float(step + 1) / float(warmup_steps)
        else:
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * progress))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        loss_val = 0.0
        for micro in _micro_batches(batch_rows, encoded, max_tokens=micro_tokens):
            loss = (
                _compute_microbatch_loss(
                    model,
                    encoded,
                    micro,
                    pad_id=tokenizer.pad_token_id,
                    device=device,
                    loss_mode=loss_mode if finetune_mode == "lora" or loss_mode != "kl_anchored" else "dynamic",
                    dynamic_gamma=dynamic_gamma,
                    kl_weight=kl_weight,
                )
                / float(len(batch_rows))
            )
            loss.backward()
            loss_val += float(loss.detach().item())

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        optimizer.step()

        step_logs.append(
            {
                "step": step + 1,
                "epoch": 1 + step // len(batches),
                "lr": round(cur_lr, 8),
                "loss": round(loss_val, 5),
                "grad_norm": round(grad_norm, 4),
                "batch_size": len(batch_rows),
                "elapsed_s": round(time.monotonic() - t0, 2),
            }
        )
        if (step + 1) % max(1, total_steps // 10) == 0 or step + 1 == total_steps:
            log("train", f"step {step + 1}/{total_steps} loss={loss_val:.4f} norm={grad_norm:.2f}")

    elapsed = time.monotonic() - t0
    peak_mib = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0

    if finetune_mode == "lora" and lora_meta is not None:
        save_lora(model, lora_meta, out_dir / "adapter")
    else:
        (out_dir / "model").mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out_dir / "model", safe_serialization=True)
        tokenizer.save_pretrained(out_dir / "model")

    losses = [s["loss"] for s in step_logs]
    mid = len(losses) // 3
    loss_var_all = float(np.var(losses)) if losses else 0.0
    loss_var_post_warmup = float(np.var(losses[mid:])) if len(losses) > mid else loss_var_all
    step_osc_var = float(np.var(np.diff(losses))) if len(losses) >= 2 else 0.0

    summary = {
        "method": plan["method"],
        "domain": domain,
        "model": str(resolved),
        "finetune_mode": finetune_mode,
        "loss_mode": loss_mode,
        "seed": seed,
        "budget": plan["budget"],
        "ratio_pct": plan["ratio_pct"],
        "epochs": epochs,
        "steps": total_steps,
        "lr": lr,
        "elapsed_sec": round(elapsed, 2),
        "peak_mib": round(peak_mib, 1),
        "initial_loss": round(losses[0], 4) if losses else None,
        "final_loss": round(losses[-1], 4) if losses else None,
        "mean_loss": round(float(np.mean(losses)), 4) if losses else None,
        "loss_variance": round(loss_var_post_warmup, 5),
        "loss_variance_all": round(loss_var_all, 5),
        "step_oscillation_var": round(step_osc_var, 5),
        "diagnostics": plan.get("diagnostics", {}),
    }
    write_json(out_dir / "steps.json", step_logs)
    write_json(done_marker, summary)
    log(
        "train",
        f"Done {plan['method']} in {elapsed:.1f}s | loss {summary['initial_loss']}->{summary['final_loss']} "
        f"var={summary['loss_variance']:.5f} peak={peak_mib:.0f}MiB",
    )
    return out_dir
