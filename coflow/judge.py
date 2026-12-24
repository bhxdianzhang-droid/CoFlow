from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from coflow.utils import log, read_jsonl, write_json

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"

JUDGE_SYSTEM = (
    "You are an impartial, expert evaluator assessing two AI assistant responses to the same user instruction. "
    "Evaluate helpfulness, factual accuracy, reasoning clarity, completeness, and instruction following. "
    "Do NOT favor a response simply because it is longer; concise, accurate, well-structured answers beat verbose fluff. "
    'Reply with a strict JSON object: {"winner": "A" | "B" | "tie", "reason": "one concise sentence"}.'
)


def _call_deepseek(
    messages: list[dict[str, str]],
    model: str | None = None,
    max_tokens: int = 256,
    temperature: float = 0.0,
    retries: int = 3,
    disable_thinking: bool = False,
) -> dict[str, Any]:
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY environment variable is required.")
    base_url = os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    model_id = model or os.environ.get("DEEPSEEK_MODEL", DEFAULT_MODEL)

    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if disable_thinking:
        payload["thinking"] = {"type": "disabled"}
    body = json.dumps(payload).encode("utf-8")
    req = Request(
        f"{base_url}/chat/completions",
        data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            with urlopen(req, timeout=90) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"API call failed after {retries} retries: {last_err}")


def _parse_verdict(text: str) -> tuple[str, str]:
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            w = str(obj.get("winner", "tie")).strip().upper()
            if w in ("A", "B", "TIE"):
                return ("tie" if w == "TIE" else w), str(obj.get("reason", ""))
        except Exception:
            pass
    up = text.upper()
    if '"WINNER": "A"' in up or "WINNER: A" in up:
        return "A", text[:160]
    if '"WINNER": "B"' in up or "WINNER: B" in up:
        return "B", text[:160]
    return "tie", text[:160]


def _length_controlled_win_rate(outcomes: np.ndarray, len_diff: np.ndarray) -> float:
    if len(outcomes) < 10 or float(np.std(len_diff)) < 1e-6:
        return round(float(100.0 * np.mean(outcomes)), 2)
    try:
        from sklearn.linear_model import LogisticRegression

        x = ((len_diff - len_diff.mean()) / (len_diff.std() + 1e-8)).reshape(-1, 1)
        x_bin = np.vstack([x, x])
        y_bin = np.concatenate([(outcomes >= 0.5).astype(int), (outcomes > 0.5).astype(int)])
        if len(np.unique(y_bin)) < 2:
            return round(float(100.0 * np.mean(outcomes)), 2)
        clf = LogisticRegression(C=1.0, max_iter=200)
        clf.fit(x_bin, y_bin)
        z_raw = -len_diff.mean() / (len_diff.std() + 1e-8)
        z_zero = np.array([[float(np.clip(z_raw, -1.5, 1.5))]])
        p_lc = float(clf.predict_proba(z_zero)[0, 1])
        return round(100.0 * p_lc, 2)
    except Exception:
        return round(float(100.0 * np.mean(outcomes)), 2)


def judge_pairwise(
    candidate_preds_path: str | Path,
    reference_preds_path: str | Path,
    out_path: str | Path,
    max_items: int = 120,
    workers: int = 12,
    swap_positions: bool = True,
) -> dict[str, Any]:
    out_path = Path(out_path)
    if out_path.is_file():
        log("judge", f"Reusing existing judge report at {out_path}")
        return json.loads(out_path.read_text(encoding="utf-8"))

    cand_rows = read_jsonl(Path(candidate_preds_path))
    ref_rows = read_jsonl(Path(reference_preds_path))
    ref_by_id = {str(r["id"]): r for r in ref_rows}
    pairs = [(r, ref_by_id[str(r["id"])]) for r in cand_rows if str(r["id"]) in ref_by_id]

    if max_items and len(pairs) > max_items:
        step = len(pairs) / float(max_items)
        pairs = [pairs[int(i * step)] for i in range(max_items)]

    log("judge", f"Judging {len(pairs)} pairs (swap={swap_positions}, workers={workers})")

    def _eval_one(cand: dict[str, Any], ref: dict[str, Any]) -> dict[str, Any]:
        prompt = cand["prompt"][:1600]
        c_out = cand["output"][:2400]
        r_out = ref["output"][:2400]

        def _ask(resp_a: str, resp_b: str) -> tuple[str, str]:
            user_msg = (
                f"### User Instruction:\n{prompt}\n\n"
                f"### Response A:\n{resp_a}\n\n"
                f"### Response B:\n{resp_b}\n\n"
                'Return JSON only: {"winner": "A"|"B"|"tie", "reason": "..."}'
            )
            res = _call_deepseek(
                [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user_msg}],
                max_tokens=256,
                temperature=0.0,
                disable_thinking=True,
            )
            txt = res["choices"][0]["message"]["content"]
            return _parse_verdict(txt)

        w1, r1 = _ask(c_out, r_out)
        score1 = 1.0 if w1 == "A" else (0.0 if w1 == "B" else 0.5)
        if swap_positions:
            w2, _ = _ask(r_out, c_out)
            score2 = 1.0 if w2 == "B" else (0.0 if w2 == "A" else 0.5)
            score = 0.5 * (score1 + score2)
        else:
            w2 = "skipped"
            score = score1
        return {
            "id": cand["id"],
            "prompt": prompt[:300],
            "cand_chars": len(cand["output"]),
            "ref_chars": len(ref["output"]),
            "score": score,
            "forward": w1,
            "reverse": w2,
            "reason": r1,
        }

    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_eval_one, c, r): i for i, (c, r) in enumerate(pairs)}
        for fut in as_completed(futs):
            try:
                records.append(fut.result())
            except Exception as exc:
                log("judge", f"Pair {futs[fut]} failed: {exc}")

    records.sort(key=lambda x: str(x["id"]))
    scores = np.array([r["score"] for r in records], dtype=np.float64)
    len_diff = np.array([r["cand_chars"] - r["ref_chars"] for r in records], dtype=np.float64)
    raw_wr = round(float(100.0 * scores.mean()), 2) if len(scores) else 0.0
    lc_wr = _length_controlled_win_rate(scores, len_diff) if len(scores) else 0.0

    report = {
        "model_judge": os.environ.get("DEEPSEEK_MODEL", DEFAULT_MODEL),
        "n_pairs": len(records),
        "raw_win_rate_pct": raw_wr,
        "lc_win_rate_pct": lc_wr,
        "wins": int((scores > 0.5).sum()),
        "ties": int((scores == 0.5).sum()),
        "losses": int((scores < 0.5).sum()),
        "avg_cand_chars": round(float(np.mean([r["cand_chars"] for r in records])), 1) if records else 0.0,
        "avg_ref_chars": round(float(np.mean([r["ref_chars"] for r in records])), 1) if records else 0.0,
        "records": records,
    }
    write_json(out_path, report)
    log("judge", f"Done -> raw WR={raw_wr}%, LC WR={lc_wr}% (W/T/L={report['wins']}/{report['ties']}/{report['losses']})")
    return report
