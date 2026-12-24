from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import math
import re
import resource
import subprocess
import sys
import tempfile
import time
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np

from coflow.utils import (
    format_instruction,
    is_local_model,
    log,
    read_jsonl,
    resolve_model_and_tokenizer,
    seed_everything,
    write_json,
    write_jsonl,
)

MATH_TASKS = ("aime24", "amc23", "math500", "minerva", "olympiadbench")
MEDICAL_TASKS = ("medmcqa", "medqa")
GENERAL_TASKS = ("alpacaeval", "arena")
CODE_TASKS = ("humaneval", "multiple")

SHOTS = {"minerva": 4, "olympiadbench": 4, "medmcqa": 5, "medqa": 5}

_NUM_PAT = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:[Ee][+-]?\d+)?"
_NUM_RE = re.compile(_NUM_PAT)
_LATEX_FRAC = re.compile(r"([+-]?)\\(?:d|t)?frac\s*\{\s*(" + _NUM_PAT + r")\s*\}\s*\{\s*(" + _NUM_PAT + r")\s*\}")
_PLAIN_FRAC = re.compile(r"(" + _NUM_PAT + r")\s*/\s*(" + _NUM_PAT + r")")
_SPAN_RE = re.compile("|".join(f"(?:{p.pattern})" for p in (_LATEX_FRAC, _PLAIN_FRAC, _NUM_RE)))


def extract_boxed(text: str) -> str | None:
    marks = list(re.finditer(r"\\(?:boxed|fbox)\s*\{", text))
    if not marks:
        return None
    start = marks[-1].end()
    depth = 1
    for j in range(start, len(text)):
        if j > 0 and text[j - 1] == "\\":
            continue
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[start:j].strip()
    return None


def _clean_math(s: str) -> str:
    s = unicodedata.normalize("NFC", s).strip().replace("−", "-").replace("–", "-")
    for old, new in (
        (r"\dfrac", r"\frac"),
        (r"\tfrac", r"\frac"),
        (r"\left", ""),
        (r"\right", ""),
        (r"\,", ""),
        (r"\!", ""),
        (r"\;", ""),
        (r"\%", "%"),
        (r"\(", " "),
        (r"\)", " "),
        (r"\[", " "),
        (r"\]", " "),
        ("$", ""),
    ):
        s = s.replace(old, new)
    s = re.sub(r"\\(?:text|mathrm|mathbf|operatorname)\s*\{([^{}]+)\}", r"\1", s)
    return s.strip().rstrip(" \n\t.。;:").strip("*").strip()


def _to_fraction(s: str) -> Fraction | None:
    def _dec(t: str) -> Fraction | None:
        try:
            d = Decimal(t.replace(",", ""))
            if d.is_finite() and abs(d.adjusted()) < 500:
                return Fraction(d)
        except (ValueError, InvalidOperation, OverflowError):
            pass
        return None

    if _NUM_RE.fullmatch(s):
        return _dec(s)
    m = _LATEX_FRAC.fullmatch(s)
    if m:
        sign = -1 if m[1] == "-" else 1
        x, y = _dec(m[2]), _dec(m[3])
        return sign * x / y if (x is not None and y) else None
    m = _PLAIN_FRAC.fullmatch(s)
    if m:
        x, y = _dec(m[1]), _dec(m[2])
        return x / y if (x is not None and y) else None
    return None


def normalize_math_answer(s: str | None) -> str | None:
    if s is None:
        return None
    s = _clean_math(s)
    s = re.sub(r"^[a-zA-Z]\s*=\s*", "", s)
    s = re.sub(r"\\frac\s*(\d)\s*(\d)(?!\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt\s*(\d)(?!\d)", r"\\sqrt{\1}", s)
    frac = _to_fraction(s)
    if frac is not None:
        return str(frac)
    out = re.sub(r"\s+", "", s)
    return out or None


def math_equiv(pred: str | None, ref: str | None) -> bool:
    if not pred or not ref:
        return False
    if pred == ref:
        return True
    f1, f2 = _to_fraction(pred), _to_fraction(ref)
    if f1 is not None and f2 is not None:
        if f1 == f2:
            return True
        return abs(f1 - f2) < Fraction(1, 1_000_000)
    try:
        import sympy as sp

        def _parse(expr: str):
            expr = expr.replace("^", "**")
            expr = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", expr)
            expr = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", expr)
            expr = expr.replace(r"\pi", "pi")
            return sp.sympify(expr)

        e1, e2 = _parse(pred), _parse(ref)
        diff = sp.simplify(e1 - e2)
        if diff == 0:
            return True
        if diff.is_number and abs(complex(diff.evalf())) < 1e-5:
            return True
    except Exception:
        pass
    return False


def grade_math(task: str, text: str, gold: str) -> dict[str, Any]:
    ref_raw = extract_boxed(gold) or gold
    ref = normalize_math_answer(ref_raw)
    boxed = extract_boxed(text)
    if boxed is not None:
        pred = normalize_math_answer(boxed)
        rule = "boxed"
    else:
        cleaned = _clean_math(text)
        spans = list(_SPAN_RE.finditer(cleaned))
        if spans and (task != "math500" or _to_fraction(ref or "") is not None):
            pred = normalize_math_answer(spans[-1].group(0))
            rule = "last_numeric"
        else:
            lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
            pred = normalize_math_answer(lines[-1] if lines else "")
            rule = "last_line"
    return {"extracted": pred, "reference": ref, "correct": math_equiv(pred, ref), "rule": rule}


def grade_medical(text: str, gold: str) -> dict[str, Any]:
    ref = str(gold).strip().upper()[:1]
    boxed = extract_boxed(text)
    cand = boxed if boxed else text
    cand = _clean_math(cand).replace("**", "")
    explicit = re.findall(r"(?i)\b(?:answer|option|choice)\s*(?:is|=|:|：)?\s*(?:option\s*)?[\[(]?([A-D])\b", cand)
    if explicit:
        pred = explicit[-1].upper()
    else:
        m = re.match(r"^\s*[\[(]?([A-D])(?:[\]).:,;\s]|$)", cand, re.I)
        pred = m.group(1).upper() if m else None
    return {"extracted": pred, "reference": ref, "correct": bool(pred == ref), "rule": "option_letter"}


def _clean_code_completion(prompt: str, completion: str, stop_tokens: list[str] | None = None) -> str:
    text = completion
    if "```" in text:
        blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S | re.I)
        if blocks:
            text = blocks[0]
        else:
            text = text.split("```")[0]
    stops = stop_tokens or ["\nclass ", "\ndef ", "\nif __name__", "\nprint(", "\n###"]
    for st in stops:
        if st and st in text:
            text = text[: text.find(st)]
    if prompt.strip().startswith("def ") or "\ndef " in prompt:
        sig_match = re.findall(r"def\s+(\w+)\s*\(", prompt)
        if sig_match and f"def {sig_match[-1]}(" in text:
            return text
    return prompt + text


def _run_code_test(args: tuple[str, str, str, str, float]) -> bool:
    import shutil

    lang, code, test_code, entry_point, timeout_s = args
    lang = (lang or "py").lower()

    def _limits():
        resource.setrlimit(resource.RLIMIT_CPU, (int(math.ceil(timeout_s)) + 1, int(math.ceil(timeout_s)) + 1))
        resource.setrlimit(resource.RLIMIT_AS, (1024 * 1024 * 1024, 1024 * 1024 * 1024))

    if lang in ("py", "python"):
        program = f"{code}\n\n{test_code}\n\ncheck({entry_point})\n"
        cmd_prefix = [sys.executable, "-I"]
        suffix = ".py"
    elif lang == "pl":
        if not shutil.which("perl"):
            return False
        program = f"{code}\n\n{test_code}\n"
        cmd_prefix = [shutil.which("perl")]
        suffix = ".pl"
    elif lang == "sh":
        if not shutil.which("bash"):
            return False
        program = f"{code}\n\n{test_code}\n"
        cmd_prefix = [shutil.which("bash")]
        suffix = ".sh"
    elif lang == "js":
        if not shutil.which("node"):
            return False
        program = f"{code}\n\n{test_code}\n"
        cmd_prefix = [shutil.which("node")]
        suffix = ".js"
    else:
        return False

    try:
        with tempfile.NamedTemporaryFile("w", suffix=suffix, delete=True) as f:
            f.write(program)
            f.flush()
            proc = subprocess.run(
                cmd_prefix + [f.name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout_s,
                preexec_fn=_limits,
            )
            return proc.returncode == 0
    except Exception:
        return False


def unbiased_pass_at_k(n: int, c: int, k: int = 1) -> float:
    if n - c < k:
        return 1.0
    return float(1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def _trim_at_stops(text: str, stops: list[str]) -> str:
    if "</think>" in text:
        text = text.split("</think>", 1)[1].lstrip()
    end = len(text)
    for s in stops:
        if s:
            pos = text.find(s)
            if 0 <= pos < end:
                end = pos
    return text[:end]


def evaluate_task(
    model_path: str | Path,
    data_dir: str | Path,
    task: str,
    out_dir: str | Path,
    adapter_dir: str | Path | None = None,
    demos_path: str | Path | None = None,
    limit: int | None = None,
    batch_size: int = 24,
    max_new_tokens: int | None = None,
    code_samples: int = 5,
    code_temp: float = 0.2,
    seed: int = 13,
    cpu: bool = False,
    model_obj: Any = None,
    tokenizer_obj: Any = None,
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from coflow.lora import load_lora
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    if summary_path.is_file():
        log("eval", f"Reusing existing evaluation summary at {summary_path}")
        import json

        return json.loads(summary_path.read_text(encoding="utf-8"))

    seed_everything(seed)
    data_dir = Path(data_dir)
    rows = read_jsonl(data_dir / f"{task}.jsonl")
    if task == "multiple":
        import shutil

        supported = []
        if shutil.which("perl"):
            supported.append("pl")
        if shutil.which("bash"):
            supported.append("sh")
        if shutil.which("node"):
            supported.append("js")
        if not supported:
            supported = ["py", "python"]
        filtered = [r for r in rows if str(r.get("language", "")).lower() in supported]
        if filtered:
            by_lang = {lg: [r for r in filtered if str(r.get("language", "")).lower() == lg] for lg in supported}
            interleaved = []
            max_l = max((len(v) for v in by_lang.values()), default=0)
            for idx_i in range(max_l):
                for lg in supported:
                    if idx_i < len(by_lang[lg]):
                        interleaved.append(by_lang[lg][idx_i])
            rows = interleaved
    if limit is not None:
        rows = rows[:limit]

    n_shots = SHOTS.get(task, 0)
    demos: list[dict[str, str]] = []
    if n_shots > 0:
        dp = Path(demos_path) if demos_path else (data_dir / "demos.jsonl")
        if dp.is_file():
            demos = read_jsonl(dp, limit=n_shots)

    domain = (
        "math"
        if task in MATH_TASKS
        else ("medical" if task in MEDICAL_TASKS else ("code" if task in CODE_TASKS else "general"))
    )
    if max_new_tokens is None:
        max_new_tokens = 12 if domain == "medical" else (512 if domain == "code" else (768 if domain == "general" else 1024))

    device = torch.device("cpu" if cpu or not torch.cuda.is_available() else "cuda")
    owns_model = model_obj is None
    if owns_model:
        resolved, tok_dir = resolve_model_and_tokenizer(model_path)
        local_only = is_local_model(model_path)
        tokenizer = AutoTokenizer.from_pretrained(tok_dir, local_files_only=local_only, trust_remote_code=True)
        dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
        model = AutoModelForCausalLM.from_pretrained(
            resolved,
            torch_dtype=dtype,
            local_files_only=local_only,
            trust_remote_code=True,
            attn_implementation="sdpa",
        ).to(device)
        if adapter_dir is not None and Path(adapter_dir).is_dir():
            load_lora(model, Path(adapter_dir), merge=True)
        model.eval()
    else:
        model, tokenizer = model_obj, tokenizer_obj

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    eos_ids = []
    if tokenizer.eos_token_id is not None:
        eos_ids.append(tokenizer.eos_token_id)
    if hasattr(model, "generation_config") and model.generation_config.eos_token_id is not None:
        g_eos = model.generation_config.eos_token_id
        for e in ([g_eos] if isinstance(g_eos, int) else list(g_eos)):
            if e not in eos_ids:
                eos_ids.append(e)

    prompts: list[str] = []
    for r in rows:
        if domain == "code":
            prompts.append(r["prompt"])
        else:
            prompts.append(format_instruction(domain, r["prompt"], demos=demos))

    encoded_prompts = [tokenizer.encode(p, add_special_tokens=True) for p in prompts]
    order = sorted(range(len(rows)), key=lambda i: len(encoded_prompts[i]))
    raw_outputs: list[list[str]] = [[] for _ in rows]

    t0 = time.monotonic()
    is_code = domain == "code"
    num_draws = code_samples if is_code else 1
    eff_bs = max(1, batch_size // num_draws) if is_code else batch_size

    stop_strs = ["\n### Problem:", "\n### Question:", "\n### Instruction:", "\nQuestion:"]

    with torch.inference_mode():
        for start in range(0, len(order), eff_bs):
            idxs = order[start : start + eff_bs]
            max_w = max(len(encoded_prompts[i]) for i in idxs)
            max_ctx = getattr(model.config, "max_position_embeddings", 8192)
            max_p = max(128, max_ctx - max_new_tokens - 16)
            seqs = [encoded_prompts[i][-max_p:] for i in idxs]
            max_w = max(len(s) for s in seqs)

            input_ids = torch.full((len(idxs), max_w), tokenizer.pad_token_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((len(idxs), max_w), dtype=torch.long, device=device)
            for j, seq in enumerate(seqs):
                input_ids[j, max_w - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=device)
                attn_mask[j, max_w - len(seq) :] = 1

            gen_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attn_mask,
                "max_new_tokens": max_new_tokens,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": eos_ids,
                "use_cache": True,
                "num_return_sequences": num_draws,
            }
            if is_code and num_draws > 1:
                gen_kwargs.update(do_sample=True, temperature=code_temp, top_p=0.95)
            else:
                gen_kwargs.update(do_sample=False)

            gen = model.generate(**gen_kwargs)
            gen_new = gen[:, max_w:].cpu().tolist()
            for j, orig_i in enumerate(idxs):
                draws = []
                for d_i in range(num_draws):
                    toks = gen_new[j * num_draws + d_i]
                    cut = next((k for k, t in enumerate(toks) if t in eos_ids), len(toks))
                    txt = tokenizer.decode(toks[:cut], skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    if not is_code:
                        txt = _trim_at_stops(txt, stop_strs)
                    draws.append(txt)
                raw_outputs[orig_i] = draws

            if (start // eff_bs + 1) % 5 == 0 or start + eff_bs >= len(order):
                log("eval", f"{task}: {min(start + eff_bs, len(order))}/{len(order)} ({time.monotonic() - t0:.1f}s)")

    if owns_model:
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    predictions: list[dict[str, Any]] = []
    correct_count = 0
    option_dist: Counter[str] = Counter()

    if domain == "code":
        exec_jobs: list[tuple[int, int, str, str, str, str]] = []
        for i, r in enumerate(rows):
            lang = str(r.get("language", "py")).lower()
            test_code = r.get("test") or r.get("tests") or ""
            entry = r.get("entry_point") or ""
            stops = r.get("stop_tokens")
            for s_idx, comp in enumerate(raw_outputs[i]):
                full_code = _clean_code_completion(r["prompt"], comp, stop_tokens=stops)
                exec_jobs.append((i, s_idx, lang, full_code, test_code, entry))

        pass_matrix = [[False] * num_draws for _ in rows]
        if exec_jobs and all(j[4] for j in exec_jobs[:1]):
            with ProcessPoolExecutor(max_workers=8) as pool:
                fut_map = {
                    pool.submit(_run_code_test, (lang, code, tcode, entry, 3.0)): (i, s_idx)
                    for i, s_idx, lang, code, tcode, entry in exec_jobs
                }
                for fut in as_completed(fut_map):
                    i, s_idx = fut_map[fut]
                    try:
                        pass_matrix[i][s_idx] = bool(fut.result())
                    except Exception:
                        pass_matrix[i][s_idx] = False

        pass1_scores = []
        for i, r in enumerate(rows):
            c = sum(pass_matrix[i])
            p1 = unbiased_pass_at_k(num_draws, c, k=1)
            pass1_scores.append(p1)
            predictions.append(
                {
                    "id": r.get("id", str(i)),
                    "task_id": r.get("task_id", r.get("id", str(i))),
                    "prompt": r["prompt"],
                    "completions": raw_outputs[i],
                    "passed": pass_matrix[i],
                    "pass@1": round(p1, 4),
                }
            )
        score_pct = 100.0 * float(np.mean(pass1_scores)) if pass1_scores else 0.0
        metric = "pass@1"
    else:
        for i, r in enumerate(rows):
            out_txt = raw_outputs[i][0]
            if domain == "math":
                g = grade_math(task, out_txt, str(r.get("answer", "")))
                correct_count += int(g["correct"])
            elif domain == "medical":
                g = grade_medical(out_txt, str(r.get("answer", "")))
                correct_count += int(g["correct"])
                option_dist[str(g["extracted"])] += 1
            else:
                g = {"extracted": None, "reference": None, "correct": None, "rule": "llm_judge"}
            predictions.append(
                {
                    "id": r.get("id", str(i)),
                    "prompt": r["prompt"],
                    "output": out_txt,
                    "reference": r.get("answer", ""),
                    "output_chars": len(out_txt),
                    **g,
                }
            )
        score_pct = (100.0 * correct_count / max(1, len(rows))) if domain in ("math", "medical") else None
        metric = "accuracy" if domain in ("math", "medical") else "pending_judge"

    write_jsonl(out_dir / "predictions.jsonl", predictions)
    summary = {
        "task": task,
        "domain": domain,
        "items": len(rows),
        "metric": metric,
        "score_pct": round(score_pct, 2) if score_pct is not None else None,
        "correct": correct_count if domain in ("math", "medical") else None,
        "option_distribution": dict(option_dist) if domain == "medical" else None,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    write_json(summary_path, summary)
    log("eval", f"Finished {task}: {summary['score_pct']} ({metric}) in {summary['elapsed_sec']}s")
    return summary
