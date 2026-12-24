from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import re
from pathlib import Path

from coflow.judge import _call_deepseek
from coflow.utils import log, read_json, read_jsonl, write_json, write_jsonl

REFINE_PROMPTS = {
    "math": (
        "You are an expert Olympiad mathematics tutor. Given a math problem and its draft solution, "
        "write a thorough, complete, unskipped step-by-step mathematical derivation (roughly 250-450 words). "
        "Show every algebraic manipulation, substitution, and intermediate calculation explicitly so no logical leap "
        "is hidden, verify the final result with a brief sanity check, and end with the verified final answer inside \\boxed{}. "
        "Output ONLY the improved solution."
    ),
    "general": (
        "You are an expert instruction-tuning data curator. Given a user instruction and a draft response, "
        "rewrite the response to be maximally accurate, logically structured, clear, direct, and genuinely helpful "
        "without unnecessary verbosity or filler. Output ONLY the improved response."
    ),
    "code": (
        "You are a senior software engineer curating high-quality coding instruction data. "
        "Given a programming task and a draft solution, verify algorithmic correctness, fix edge-case bugs, "
        "and output a clean, runnable, well-structured implementation. Keep prose minimal and crisp; "
        "prioritize exact correctness and idiomatic code. Output ONLY the improved solution."
    ),
    "medical": (
        "You are a board-certified physician answering a medical multiple-choice examination question. "
        "Carefully evaluate the clinical vignette or medical fact and options A-D independently. "
        "Reply with strict JSON only: "
        '{"best_option": "A"|"B"|"C"|"D", "rationale": "one concise clinical sentence explaining why", "confidence": "high"|"medium"|"low"}.'
    ),
}


def refine_selected_flow(
    data_path: str | Path,
    plan_path: str | Path,
    out_data_path: str | Path,
    out_plan_path: str | Path,
    domain: str,
    workers: int = 16,
    medical_rationale: bool = True,
) -> Path:
    out_data_path = Path(out_data_path)
    out_plan_path = Path(out_plan_path)
    if out_data_path.is_file() and out_plan_path.is_file():
        log("refine", f"Reusing refined flow at {out_data_path}")
        return out_data_path

    rows = read_jsonl(Path(data_path))
    plan = read_json(Path(plan_path))
    selected_ids = sorted({i for b in plan["batches"] for i in b})
    log("refine", f"Refining {len(selected_ids)} selected flow medoids for domain={domain} (workers={workers})")

    sys_prompt = REFINE_PROMPTS[domain]
    refined_map: dict[int, str] = {}
    audit_consistent = 0
    audit_fixed = 0

    def _process_one(idx: int) -> tuple[int, str, bool]:
        r = rows[idx]
        p_txt = str(r["prompt"])[:2000]
        a_txt = str(r["answer"])[:2500]
        if domain == "medical":
            orig_opt = a_txt.strip().upper()[:1]
            user_msg = (
                f"Medical Question:\n{p_txt}\n\n"
                "Return strict JSON only: "
                '{"best_option": "A"|"B"|"C"|"D", "rationale": "one concise clinical sentence", "confidence": "high"|"medium"|"low"}'
            )
            res = _call_deepseek(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}],
                max_tokens=1536,
                temperature=0.0,
                disable_thinking=False,
            )
            txt = (res["choices"][0]["message"].get("content") or "").strip()
            m = re.search(r"\{.*\}", txt, flags=re.S)
            if m:
                try:
                    obj = json.loads(m.group(0))
                    best = str(obj.get("best_option", orig_opt)).strip().upper()[:1]
                    rat = str(obj.get("rationale", "")).strip().replace("\n", " ")
                    if best in ("A", "B", "C", "D"):
                        ans_out = f"{best}\nRationale: {rat}" if (medical_rationale and len(rat) >= 12) else best
                        return idx, ans_out, (best == orig_opt)
                except Exception:
                    pass
            return idx, orig_opt, True

        user_msg = f"### Problem / Instruction:\n{p_txt}\n\n### Draft Response:\n{a_txt}\n\n### Improved Response:"
        res = _call_deepseek(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}],
            max_tokens=3072 if domain in ("math", "code") else 2048,
            temperature=0.1,
            disable_thinking=(domain == "general"),
        )
        new_ans = (res["choices"][0]["message"].get("content") or "").strip()
        if len(new_ans) < 10:
            return idx, a_txt, True
        if domain == "math" and "\\boxed{" not in new_ans and "\\boxed{" in a_txt:
            return idx, a_txt, True
        return idx, new_ans, True

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_process_one, idx): idx for idx in selected_ids}
        done = 0
        for fut in as_completed(futs):
            idx = futs[fut]
            done += 1
            try:
                i_out, ans_out, ok = fut.result()
                refined_map[i_out] = ans_out
                if ok:
                    audit_consistent += 1
                else:
                    audit_fixed += 1
            except Exception as exc:
                refined_map[idx] = str(rows[idx]["answer"])
                log("refine", f"Fallback on idx={idx}: {exc}")
            if done % 100 == 0 or done == len(selected_ids):
                log("refine", f"{domain}: {done}/{len(selected_ids)} done (consistent={audit_consistent}, fixed={audit_fixed})")

    out_rows = []
    for i, r in enumerate(rows):
        if i in refined_map:
            nr = dict(r)
            nr["answer"] = refined_map[i]
            out_rows.append(nr)
        else:
            out_rows.append(r)

    new_plan = dict(plan)
    new_plan["method"] = "coflow_plus"
    new_plan["refined_count"] = len(selected_ids)
    new_plan["audit_consistent"] = audit_consistent
    new_plan["audit_fixed"] = audit_fixed
    if domain == "medical":
        by_lbl: dict[str, list[int]] = {}
        for i in plan.get("order", selected_ids):
            lbl = str(refined_map.get(i, rows[i]["answer"])).strip().upper()[:1]
            by_lbl.setdefault(lbl, []).append(int(i))
        balanced: list[int] = []
        keys = sorted(by_lbl.keys())
        while any(by_lbl.values()):
            for k in keys:
                if by_lbl[k]:
                    balanced.append(by_lbl[k].pop(0))
        bs = max(1, len(plan["batches"][0])) if plan.get("batches") else 16
        new_plan["order"] = balanced
        new_plan["batches"] = [balanced[i : i + bs] for i in range(0, len(balanced), bs)]

    write_jsonl(out_data_path, out_rows)
    write_json(out_plan_path, new_plan)
    log("refine", f"Saved refined dataset -> {out_data_path} & plan -> {out_plan_path}")
    return out_data_path


def main() -> None:
    ap = argparse.ArgumentParser(description="CoFlow+: Optional selective refinement on selected flow medoids")
    ap.add_argument("--data", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out-data", required=True)
    ap.add_argument("--out-plan", required=True)
    ap.add_argument("--domain", required=True, choices=("math", "general", "medical", "code"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--no-medical-rationale", action="store_true")
    a = ap.parse_args()
    refine_selected_flow(
        a.data,
        a.plan,
        a.out_data,
        a.out_plan,
        domain=a.domain,
        workers=a.workers,
        medical_rationale=not a.no_medical_rationale,
    )


if __name__ == "__main__":
    main()
