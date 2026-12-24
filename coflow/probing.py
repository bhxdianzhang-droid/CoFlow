from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from coflow.diagnostics import spectral_flow_denoise
from coflow.lora import attach_lora, disable_lora
from coflow.utils import (
    encode_sft_example,
    is_local_model,
    log,
    read_jsonl,
    resolve_model_and_tokenizer,
    seed_everything,
    write_json,
)


class BlockSparseSignProjector:

    def __init__(self, params: list[torch.nn.Parameter], sketch_dim: int = 1024, seed: int = 0):
        if sketch_dim <= 0:
            raise ValueError("sketch_dim must be positive")
        self.sketch_dim = sketch_dim
        self.total_dim = sum(p.numel() for p in params)
        self.device = params[0].device

        d1 = int(math.isqrt(sketch_dim))
        while sketch_dim % d1 != 0 and d1 > 1:
            d1 -= 1
        self.d1 = d1
        self.d2 = sketch_dim // d1
        self.num_blocks = math.ceil(self.total_dim / sketch_dim)
        self.work = torch.zeros(self.num_blocks * sketch_dim, device=self.device, dtype=torch.float32)

        gen = torch.Generator(device=self.device).manual_seed(seed)

        def _rand_sign(shape: tuple[int, ...], sparse_half: bool = False) -> torch.Tensor:
            out = torch.empty(shape, device=self.device, dtype=torch.float32)
            for chunk in out.split(4096):
                z = torch.randint(4, chunk.shape, generator=gen, device=self.device, dtype=torch.int8)
                if sparse_half:
                    chunk.copy_((z == 0).float() - (z == 1).float())
                else:
                    chunk.copy_(((z % 2) * 2 - 1).float())
            return out

        self.L = _rand_sign((self.num_blocks, self.d1, self.d1), sparse_half=True)
        self.R = _rand_sign((self.num_blocks, self.d2, self.d2), sparse_half=False)
        self.D1 = _rand_sign((self.num_blocks, self.d1, self.d2), sparse_half=False)
        self.D2 = _rand_sign((self.num_blocks, self.d1, self.d2), sparse_half=False)
        self.scale = math.sqrt(2.0 / float(sketch_dim))

    @torch.no_grad()
    def project(self, grads: list[torch.Tensor]) -> torch.Tensor:
        self.work.zero_()
        offset = 0
        for g in grads:
            flat = g.detach().float().reshape(-1)
            n = flat.numel()
            self.work[offset : offset + n].copy_(flat)
            offset += n
        acc = torch.zeros((self.d1, self.d2), device=self.device, dtype=torch.float32)
        blocks = self.work.view(self.num_blocks, self.d1, self.d2)
        for start in range(0, self.num_blocks, 8192):
            sl = slice(start, start + 8192)
            g_blk = blocks[sl] * self.D1[sl]
            proj = torch.bmm(torch.bmm(self.L[sl], g_blk), self.R[sl])
            acc.add_((proj * self.D2[sl]).sum(dim=0))
        return acc.reshape(-1) * self.scale


@torch.no_grad()
def _score_pool_batched(
    model: torch.nn.Module,
    encoded: list[tuple[list[int], int]],
    pad_id: int,
    device: torch.device,
    batch_size: int = 8,
    collect_emb: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    n = len(encoded)
    nlls = np.zeros(n, dtype=np.float32)
    entropies = np.zeros(n, dtype=np.float32)
    embs = None

    order = sorted(range(n), key=lambda i: len(encoded[i][0]))
    for start in range(0, n, batch_size):
        idxs = order[start : start + batch_size]
        max_len = max(len(encoded[i][0]) for i in idxs)
        input_ids = torch.full((len(idxs), max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(idxs), max_len), dtype=torch.long, device=device)
        for row_j, i in enumerate(idxs):
            seq = encoded[i][0]
            input_ids[row_j, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            attn_mask[row_j, : len(seq)] = 1

        out = model.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False, return_dict=True)
        hidden = out.last_hidden_state

        if collect_emb and embs is None:
            embs = np.zeros((n, hidden.shape[-1]), dtype=np.float32)

        for row_j, i in enumerate(idxs):
            seq, p_len = encoded[i]
            seq_len = len(seq)
            if collect_emb and embs is not None:
                h_seq = hidden[row_j, :seq_len].float().mean(dim=0)
                h_norm = h_seq.norm().clamp_min(1e-12)
                embs[i] = (h_seq / h_norm).cpu().numpy()

            resp_h = hidden[row_j, p_len - 1 : seq_len - 1]
            target = input_ids[row_j, p_len:seq_len]
            if target.numel() == 0:
                nlls[i] = 10.0
                entropies[i] = 10.0
                continue
            loss_sum = 0.0
            ent_sum = 0.0
            for h_c, y_c in zip(resp_h.split(256), target.split(256)):
                logits = model.lm_head(h_c).float()
                log_p = F.log_softmax(logits, dim=-1)
                p = log_p.exp()
                tok_nll = -log_p.gather(-1, y_c.unsqueeze(-1)).squeeze(-1)
                tok_ent = -(p * log_p).sum(dim=-1)
                loss_sum += float(tok_nll.sum().item())
                ent_sum += float(tok_ent.sum().item())
            denom = float(target.numel())
            nlls[i] = loss_sum / denom
            entropies[i] = ent_sum / denom
    return nlls, entropies, embs


@torch.no_grad()
def _score_answer_only_batched(
    model: torch.nn.Module,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    pad_id: int,
    device: torch.device,
    max_length: int = 1024,
    batch_size: int = 16,
) -> np.ndarray:
    n = len(rows)
    bos = tokenizer.bos_token_id
    eos = tokenizer.eos_token_id
    prefix = [bos] if bos is not None else ([eos] if eos is not None else [0])
    encoded: list[tuple[list[int], int]] = []
    for r in rows:
        ans = tokenizer.encode(str(r["answer"]).strip(), add_special_tokens=False)
        if not ans:
            ans = [eos if eos is not None else 0]
        if eos is not None and ans[-1] != eos:
            ans = ans + [eos]
        ans = ans[: max_length - 1]
        encoded.append((prefix + ans, 1))
    nlls, _, _ = _score_pool_batched(model, encoded, pad_id, device, batch_size=batch_size, collect_emb=False)
    return nlls


def _single_example_loss(model: torch.nn.Module, seq: list[int], p_len: int, device: torch.device) -> torch.Tensor:
    tokens = torch.tensor(seq, dtype=torch.long, device=device)
    hidden = model.model(input_ids=tokens[None, :-1], use_cache=False, return_dict=True).last_hidden_state[
        0, p_len - 1 :
    ]
    target = tokens[p_len:]
    total = torch.zeros((), device=device, dtype=torch.float32)
    for h_c, y_c in zip(hidden.split(256), target.split(256)):
        total = total + F.cross_entropy(model.lm_head(h_c).float(), y_c, reduction="sum")
    return total / float(max(1, target.numel()))


def _try_split_prefix_runner(model: torch.nn.Module, split_idx: int):
    import inspect

    inner = getattr(model, "model", None)
    if inner is None or not all(hasattr(inner, a) for a in ("embed_tokens", "layers", "norm")):
        return None
    if split_idx <= 0 or split_idx >= len(inner.layers):
        return None
    sig = inspect.signature(inner.layers[0].forward)
    has_pos_emb = "position_embeddings" in sig.parameters and hasattr(inner, "rotary_emb")

    def _layer_call(layer, h, pos_ids, pos_emb):
        kwargs = {"use_cache": False}
        if has_pos_emb:
            kwargs["position_embeddings"] = pos_emb
        else:
            kwargs["position_ids"] = pos_ids
        out = layer(h, **kwargs)
        return out[0] if isinstance(out, tuple) else out

    @torch.no_grad()
    def run_prefix(seq: list[int], device: torch.device):
        tokens = torch.tensor(seq, dtype=torch.long, device=device)
        inp = tokens[None, :-1]
        pos_ids = torch.arange(inp.shape[1], device=device).unsqueeze(0)
        h = inner.embed_tokens(inp)
        pos_emb = inner.rotary_emb(h, pos_ids) if has_pos_emb else None
        for layer in inner.layers[:split_idx]:
            h = _layer_call(layer, h, pos_ids, pos_emb)
        return h.detach(), pos_ids, pos_emb, tokens

    def run_suffix_loss(h_mid, pos_ids, pos_emb, tokens, p_len: int) -> torch.Tensor:
        h = h_mid
        for layer in inner.layers[split_idx:]:
            h = _layer_call(layer, h, pos_ids, pos_emb)
        h = inner.norm(h)[0, p_len - 1 :]
        target = tokens[p_len:]
        total = torch.zeros((), device=tokens.device, dtype=torch.float32)
        for h_c, y_c in zip(h.split(256), target.split(256)):
            total = total + F.cross_entropy(model.lm_head(h_c).float(), y_c, reduction="sum")
        return total / float(max(1, target.numel()))

    return run_prefix, run_suffix_loss


def run_flow_probing(
    model_path: str | Path,
    data_path: str | Path,
    out_dir: str | Path,
    domain: str = "math",
    target_path: str | Path | None = None,
    seed: int = 13,
    rho: float = 0.1,
    sketch_dim: int = 1024,
    probe_layers: int = 6,
    lora_rank: int = 16,
    warmup_ratio: float = 0.02,
    warmup_epochs: int = 2,
    warmup_lr: float = 2e-4,
    warmup_batch: int = 8,
    max_length: int = 1536,
    score_batch: int = 8,
    subspace_dim: int = 48,
    pool_limit: int | None = None,
    probe_all: bool = False,
    cpu: bool = False,
) -> Path:
    t0 = time.monotonic()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    store_path = out_dir / "probe_store.npz"
    if store_path.is_file() and (out_dir / "probe_meta.json").is_file():
        log("probe", f"Reusing existing probe store at {store_path}")
        return store_path

    seed_everything(seed)
    device = torch.device("cpu" if cpu or not torch.cuda.is_available() else "cuda")
    resolved, tok_dir = resolve_model_and_tokenizer(model_path)
    local_only = is_local_model(model_path)

    rows = read_jsonl(Path(data_path), limit=pool_limit)
    n = len(rows)
    log("probe", f"Domain={domain} pool={n} model={resolved} device={device} probe_layers={probe_layers}")

    tokenizer = AutoTokenizer.from_pretrained(tok_dir, local_files_only=local_only, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    encoded = [encode_sft_example(tokenizer, domain, r, max_length=max_length) for r in rows]
    resp_tokens = np.array([len(seq) - p_len for seq, p_len in encoded], dtype=np.int32)
    prompt_tokens = np.array([p_len for _, p_len in encoded], dtype=np.int32)
    ids = np.array([str(r.get("id", i)) for i, r in enumerate(rows)])

    dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        resolved,
        torch_dtype=dtype,
        local_files_only=local_only,
        trust_remote_code=True,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    t_score = time.monotonic()
    base_nll, base_entropy, sem_emb = _score_pool_batched(
        model, encoded, tokenizer.pad_token_id, device, batch_size=score_batch, collect_emb=True
    )
    ans_nll = _score_answer_only_batched(
        model, tokenizer, rows, tokenizer.pad_token_id, device, max_length=min(1024, max_length), batch_size=score_batch * 2
    )
    t_score_elapsed = time.monotonic() - t_score
    log(
        "probe",
        f"Base scoring done in {t_score_elapsed:.1f}s | NLL q10={np.quantile(base_nll, 0.1):.3f} "
        f"q50={np.quantile(base_nll, 0.5):.3f} q90={np.quantile(base_nll, 0.9):.3f}",
    )

    q_lo, q_hi = np.quantile(base_nll, [rho, 1.0 - rho])
    valid_mask = (base_nll >= q_lo) & (base_nll <= q_hi)
    probe_indices = np.arange(n) if probe_all else np.flatnonzero(valid_mask)

    num_layers = len(model.model.layers) if hasattr(model, "model") else len(model.transformer.h)
    k_layers = min(probe_layers, num_layers)
    layer_indices = list(range(num_layers - k_layers, num_layers))
    lora_params, lora_meta = attach_lora(
        model,
        rank=lora_rank,
        alpha=float(lora_rank * 2),
        dropout=0.0,
        layer_indices=layer_indices,
        init_scale_b=1e-3,
        seed=seed,
    )
    log("probe", f"Attached upper-{k_layers} LoRA view: {lora_meta['trainable_params']:,} params")

    t_warm = time.monotonic()
    rng = np.random.default_rng(seed)
    n_warm = max(min(24, n), min(n, int(round(n * warmup_ratio))))
    warm_pool = rng.choice(np.flatnonzero(valid_mask), size=min(n_warm, int(valid_mask.sum())), replace=False)

    opt = torch.optim.AdamW(lora_params, lr=warmup_lr, weight_decay=0.0)
    total_steps = max(3, math.ceil(len(warm_pool) / warmup_batch) * warmup_epochs)
    ckpt_steps = sorted({max(1, total_steps // 3), max(2, (2 * total_steps) // 3), total_steps})

    checkpoints: list[tuple[list[torch.Tensor], list[torch.Tensor]]] = []
    step = 0
    model.train()
    for ep in range(warmup_epochs):
        perm = rng.permutation(warm_pool)
        for b_start in range(0, len(perm), warmup_batch):
            batch_ids = perm[b_start : b_start + warmup_batch]
            opt.zero_grad(set_to_none=True)
            for idx in batch_ids:
                loss = _single_example_loss(model, encoded[int(idx)][0], encoded[int(idx)][1], device) / len(batch_ids)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
            step += 1
            if step in ckpt_steps:
                weights_snap = [p.detach().cpu().clone() for p in lora_params]
                v_snap = []
                for p in lora_params:
                    st = opt.state.get(p, {})
                    if "exp_avg_sq" in st:
                        v_snap.append(st["exp_avg_sq"].detach().cpu().clone())
                    else:
                        v_snap.append(torch.ones_like(p, device="cpu"))
                checkpoints.append((weights_snap, v_snap))
    opt.zero_grad(set_to_none=True)
    del opt
    t_warm_elapsed = time.monotonic() - t_warm
    log("probe", f"Warmup ({len(warm_pool)} ex, {step} steps, {len(checkpoints)} ckpts) done in {t_warm_elapsed:.1f}s")

    model.eval()
    calib_nll, calib_entropy, _ = _score_pool_batched(
        model, encoded, tokenizer.pad_token_id, device, batch_size=score_batch, collect_emb=False
    )

    t_grad = time.monotonic()
    projector = BlockSparseSignProjector(lora_params, sketch_dim=sketch_dim, seed=0)
    sketch_sum = np.zeros((n, sketch_dim), dtype=np.float32)
    grad_norm_sum = np.zeros(n, dtype=np.float32)

    target_encoded: list[tuple[list[int], int]] = []
    if target_path is not None and Path(target_path).is_file():
        t_rows = read_jsonl(Path(target_path), limit=32)
        for tr in t_rows:
            if tr.get("prompt") and tr.get("answer"):
                target_encoded.append(encode_sft_example(tokenizer, domain, tr, max_length=max_length))
    if not target_encoded:
        med_order = np.argsort(np.abs(base_nll - np.median(base_nll)))
        for idx in med_order[: min(32, n)]:
            target_encoded.append(encoded[int(idx)])
    target_sketch_sum = np.zeros((len(target_encoded), sketch_dim), dtype=np.float32)

    split_idx = num_layers - k_layers
    split_runner = _try_split_prefix_runner(model, split_idx)
    if split_runner is not None:
        try:
            _rp, _rs = split_runner
            s_seq, s_plen = encoded[int(probe_indices[0])]
            with torch.no_grad():
                ref_l = float(_single_example_loss(model, s_seq, s_plen, device).item())
                hm, pids, pemb, toks = _rp(s_seq, device)
                spl_l = float(_rs(hm, pids, pemb, toks, s_plen).item())
            if abs(ref_l - spl_l) > 1e-2:
                log("probe", f"Split-prefix check diff={abs(ref_l - spl_l):.4f}; using full forward")
                split_runner = None
            else:
                log("probe", f"Exact frozen-prefix acceleration verified (diff={abs(ref_l - spl_l):.2e})")
        except Exception as exc:
            log("probe", f"Split-prefix unavailable ({exc}); using full forward")
            split_runner = None

    gpu_ckpts = [
        ([w.to(device) for w in w_snap], [1.0 / (v.to(device=device, dtype=torch.float32).sqrt() + 1e-5) for v in v_snap])
        for w_snap, v_snap in checkpoints
    ]

    def _project_from_loss(loss: torch.Tensor, inv_sqrt_v: list[torch.Tensor]) -> tuple[np.ndarray, float]:
        grads = torch.autograd.grad(loss, lora_params)
        precond: list[torch.Tensor] = []
        sq_norm = 0.0
        for g, inv_v in zip(grads, inv_sqrt_v):
            pg = g.detach().float() * inv_v
            rms = pg.pow(2).mean().sqrt().clamp_min(1e-8)
            sq_norm += float(pg.pow(2).sum().item())
            precond.append(pg / rms)
        sk = projector.project(precond).cpu().numpy()
        return sk, math.sqrt(max(sq_norm, 1e-12))

    if split_runner is not None:
        run_prefix, run_suffix_loss = split_runner
        for count_j, idx in enumerate(probe_indices):
            seq, p_len = encoded[int(idx)]
            h_mid, pos_ids, pos_emb, tokens = run_prefix(seq, device)
            for w_gpu, inv_v in gpu_ckpts:
                with torch.no_grad():
                    for p, w in zip(lora_params, w_gpu):
                        p.copy_(w)
                loss = run_suffix_loss(h_mid, pos_ids, pos_emb, tokens, p_len)
                sk, gnorm = _project_from_loss(loss, inv_v)
                sketch_sum[int(idx)] += sk
                grad_norm_sum[int(idx)] += gnorm
            if (count_j + 1) % 1000 == 0 or count_j + 1 == len(probe_indices):
                log("probe", f"probed {count_j + 1}/{len(probe_indices)} ({time.monotonic() - t_grad:.1f}s)")

        for tj, (tseq, tplen) in enumerate(target_encoded):
            h_mid, pos_ids, pos_emb, tokens = run_prefix(tseq, device)
            for w_gpu, inv_v in gpu_ckpts:
                with torch.no_grad():
                    for p, w in zip(lora_params, w_gpu):
                        p.copy_(w)
                loss = run_suffix_loss(h_mid, pos_ids, pos_emb, tokens, tplen)
                tsk, _ = _project_from_loss(loss, inv_v)
                target_sketch_sum[tj] += tsk
    else:
        for ckpt_i, (w_gpu, inv_v) in enumerate(gpu_ckpts):
            with torch.no_grad():
                for p, w in zip(lora_params, w_gpu):
                    p.copy_(w)
            for count_j, idx in enumerate(probe_indices):
                loss = _single_example_loss(model, encoded[int(idx)][0], encoded[int(idx)][1], device)
                sk, gnorm = _project_from_loss(loss, inv_v)
                sketch_sum[int(idx)] += sk
                grad_norm_sum[int(idx)] += gnorm
                if (count_j + 1) % 1000 == 0 or count_j + 1 == len(probe_indices):
                    log(
                        "probe",
                        f"ckpt {ckpt_i + 1}/{len(gpu_ckpts)}: {count_j + 1}/{len(probe_indices)} "
                        f"({time.monotonic() - t_grad:.1f}s)",
                    )
            for tj, (tseq, tplen) in enumerate(target_encoded):
                loss = _single_example_loss(model, tseq, tplen, device)
                tsk, _ = _project_from_loss(loss, inv_v)
                target_sketch_sum[tj] += tsk

    s_count = float(max(1, len(checkpoints)))
    sketch_avg = sketch_sum / s_count
    grad_norm = grad_norm_sum / s_count

    norms = np.linalg.norm(sketch_avg, axis=1, keepdims=True)
    u_raw = (sketch_avg / np.where(norms > 1e-12, norms, 1.0)).astype(np.float32)

    t_avg = target_sketch_sum / s_count
    t_norms = np.linalg.norm(t_avg, axis=1, keepdims=True)
    u_target_raw = (t_avg / np.where(t_norms > 1e-12, t_norms, 1.0)).astype(np.float32)

    u_denoised = np.zeros_like(u_raw)
    u_denoised[probe_indices] = spectral_flow_denoise(
        u_raw[probe_indices], subspace_dim=subspace_dim, wiener_strength=0.25
    )

    if sem_emb is not None and sem_emb.shape[1] > 128:
        rng_s = np.random.default_rng(0)
        sub_e = sem_emb[rng_s.choice(n, min(2048, n), replace=False)].astype(np.float64)
        _, _, vt_e = np.linalg.svd(sub_e, full_matrices=False)
        sem_compact = (sem_emb.astype(np.float64) @ vt_e[:128].T)
        sem_compact /= np.maximum(np.linalg.norm(sem_compact, axis=1, keepdims=True), 1e-12)
        sem_emb_out = sem_compact.astype(np.float32)
    else:
        sem_emb_out = sem_emb.astype(np.float32) if sem_emb is not None else np.zeros((n, 16), dtype=np.float32)

    t_grad_elapsed = time.monotonic() - t_grad
    t_total = time.monotonic() - t0

    np.savez_compressed(
        store_path,
        ids=ids,
        base_nll=base_nll,
        base_entropy=base_entropy,
        answer_only_nll=ans_nll,
        calib_nll=calib_nll,
        calib_entropy=calib_entropy,
        response_tokens=resp_tokens,
        prompt_tokens=prompt_tokens,
        valid_mask=valid_mask,
        probed_mask=np.isin(np.arange(n), probe_indices),
        grad_norm=grad_norm,
        u_raw=u_raw,
        u_denoised=u_denoised,
        u_target_raw=u_target_raw,
        semantic_emb=sem_emb_out,
    )

    sample_idx = rng.choice(probe_indices, size=min(500, len(probe_indices)), replace=False)
    g_raw = u_raw[sample_idx] @ u_raw[sample_idx].T
    g_den = u_denoised[sample_idx] @ u_denoised[sample_idx].T
    tri_raw = g_raw[np.triu_indices(len(sample_idx), k=1)]
    tri_den = g_den[np.triu_indices(len(sample_idx), k=1)]

    meta = {
        "domain": domain,
        "model": str(resolved),
        "data_path": str(data_path),
        "pool_size": n,
        "probed_count": int(len(probe_indices)),
        "valid_count": int(valid_mask.sum()),
        "rho": rho,
        "q_lo": float(q_lo),
        "q_hi": float(q_hi),
        "sketch_dim": sketch_dim,
        "subspace_dim": subspace_dim,
        "probe_layers": k_layers,
        "lora_rank": lora_rank,
        "warmup_examples": int(len(warm_pool)),
        "warmup_checkpoints": len(checkpoints),
        "seed": seed,
        "timing_sec": {
            "base_scoring": round(t_score_elapsed, 2),
            "warmup": round(t_warm_elapsed, 2),
            "gradient_probing": round(t_grad_elapsed, 2),
            "total": round(t_total, 2),
        },
        "raw_cos_stats": {
            "mean": round(float(tri_raw.mean()), 4),
            "std": round(float(tri_raw.std()), 4),
            "q90": round(float(np.quantile(tri_raw, 0.9)), 4),
            "neg_frac": round(float((tri_raw < 0).mean()), 4),
        },
        "denoised_cos_stats": {
            "mean": round(float(tri_den.mean()), 4),
            "std": round(float(tri_den.std()), 4),
            "q90": round(float(np.quantile(tri_den, 0.9)), 4),
            "neg_frac": round(float((tri_den < 0).mean()), 4),
        },
    }
    write_json(out_dir / "probe_meta.json", meta)
    log("probe", f"Finished in {t_total:.1f}s -> {store_path} | denoised q90={meta['denoised_cos_stats']['q90']}")
    return store_path
