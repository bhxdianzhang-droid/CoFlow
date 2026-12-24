from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import random
import tempfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def timestamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(tag: str, *msg: Any) -> None:
    print(f"[{timestamp()}][{tag}]", *msg, flush=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)


def write_json(path: Path, obj: Any) -> None:
    payload = json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    atomic_write_bytes(Path(path), payload.encode("utf-8"))


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    atomic_write_bytes(Path(path), ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8"))


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_model_dir(model_path: str | Path) -> Path:
    p = Path(model_path).expanduser()
    if not p.exists():
        return p
    p = p.resolve()
    if (p / "config.json").is_file():
        return p
    if (p / "weights" / "config.json").is_file():
        return p / "weights"
    candidates = sorted(p.glob("*/config.json"))
    if len(candidates) == 1:
        return candidates[0].parent
    candidates = sorted(p.glob("*/weights/config.json"))
    if len(candidates) == 1:
        return candidates[0].parent
    candidates = sorted(p.rglob("config.json"), key=lambda x: x.stat().st_mtime, reverse=True)
    if candidates:
        return candidates[0].parent
    raise FileNotFoundError(f"Could not find config.json under {model_path}")


def resolve_model_and_tokenizer(model_path: str | Path) -> tuple[Path, Path]:
    wd = resolve_model_dir(model_path)
    if wd.name == "weights" and (wd.parent / "tokenizer").is_dir():
        return wd, wd.parent / "tokenizer"
    return wd, wd


def is_local_model(model_path: str | Path) -> bool:
    return Path(model_path).expanduser().exists()


DOMAIN_PROMPTS = {
    "math": (
        "Below is a mathematical problem. Solve it carefully step by step, "
        "and put the final answer inside \\boxed{{}}.\n\n"
        "### Problem:\n{prompt}\n\n### Solution:\n"
    ),
    "general": (
        "Below is an instruction that describes a task. Write a clear, accurate, "
        "and helpful response that completes the request.\n\n"
        "### Instruction:\n{prompt}\n\n### Response:\n"
    ),
    "medical": (
        "Below is a medical multiple-choice question. Analyze the clinical options "
        "and answer with the single correct option letter (A, B, C, or D).\n\n"
        "### Question:\n{prompt}\n\n### Answer:\n"
    ),
    "code": (
        "Below is a programming task. Write clean, correct, self-contained code "
        "that solves the problem.\n\n"
        "### Task:\n{prompt}\n\n### Solution:\n"
    ),
}


def unwrap_legacy_qa(text: str) -> str:
    t = text.strip()
    if t.startswith("Question: ") and t.endswith("\nAnswer:"):
        return t[len("Question: "): -len("\nAnswer:")].strip()
    if t.startswith("Question: ") and t.endswith("\nAnswer:\n"):
        return t[len("Question: "): -len("\nAnswer:\n")].strip()
    return text


def format_instruction(domain: str, prompt: str, demos: list[dict[str, str]] | None = None) -> str:
    clean_p = unwrap_legacy_qa(prompt)
    if domain == "code_raw":
        return prompt
    if demos:
        demo_blocks = []
        for d in demos:
            dp = unwrap_legacy_qa(d["prompt"])
            da = str(d["answer"]).strip()
            if domain == "medical":
                demo_blocks.append(f"### Question:\n{dp}\n\n### Answer:\n{da}")
            else:
                demo_blocks.append(f"### Problem:\n{dp}\n\n### Solution:\n{da}")
        prefix = "\n\n".join(demo_blocks) + "\n\n"
        if domain == "medical":
            header = (
                "Below are medical multiple-choice questions. Answer each question "
                "with the single correct option letter (A, B, C, or D).\n\n"
            )
            return f"{header}{prefix}### Question:\n{clean_p}\n\n### Answer:\n"
        header = (
            "Below are mathematical problems. Solve each problem step by step and "
            "put the final answer inside \\boxed{}.\n\n"
        )
        return f"{header}{prefix}### Problem:\n{clean_p}\n\n### Solution:\n"
    template = DOMAIN_PROMPTS.get(domain, DOMAIN_PROMPTS["general"])
    return template.format(prompt=clean_p)


def encode_sft_example(
    tokenizer: Any,
    domain: str,
    row: dict[str, Any],
    max_length: int = 2048,
) -> tuple[list[int], int]:
    prompt_text = format_instruction(domain, row["prompt"])
    answer_text = str(row["answer"]).strip()
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=True)
    answer_ids = tokenizer.encode(answer_text, add_special_tokens=False)
    eos = tokenizer.eos_token_id
    if eos is not None and (not answer_ids or answer_ids[-1] != eos):
        answer_ids = answer_ids + [eos]
    if not answer_ids:
        answer_ids = [eos] if eos is not None else [0]
    max_prompt = max(32, max_length - min(len(answer_ids), max(64, max_length // 2)))
    if len(prompt_ids) > max_prompt:
        prompt_ids = prompt_ids[-max_prompt:]
    remain = max_length - len(prompt_ids)
    if len(answer_ids) > remain:
        answer_ids = answer_ids[: max(1, remain - 1)] + ([eos] if eos is not None else [])
    return prompt_ids + answer_ids, len(prompt_ids)
