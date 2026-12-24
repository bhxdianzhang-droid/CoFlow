from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from baselines.selectors import BASELINE_METHODS, select_baseline
from coflow.cli import build_parser
from coflow.diagnostics import compute_flow_diagnostics, spectral_flow_denoise
from coflow.evaluator import grade_math, grade_medical, unbiased_pass_at_k
from coflow.selection import COFLOW_METHODS, select_subset
from scripts.load_datasets import load_from_local


def _synthetic_probe_store(n: int = 240, dim: int = 64, seed: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(4, dim))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    assign = rng.integers(0, 4, size=n)
    u = centers[assign] + 0.35 * rng.normal(size=(n, dim))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    u_den = spectral_flow_denoise(u, subspace_dim=16)
    base_nll = rng.uniform(0.2, 2.0, size=n).astype(np.float32)
    ans_nll = (base_nll + rng.uniform(0.3, 1.2, size=n)).astype(np.float32)
    base_ent = rng.uniform(0.3, 1.8, size=n).astype(np.float32)
    calib_nll = (base_nll * 0.85).astype(np.float32)
    calib_ent = (base_ent * 0.90).astype(np.float32)
    sem = rng.normal(size=(n, 16)).astype(np.float32)
    sem /= np.linalg.norm(sem, axis=1, keepdims=True)
    u_target = centers[:2].astype(np.float32)
    q_lo, q_hi = np.quantile(base_nll, [0.10, 0.90])
    valid_mask = (base_nll >= q_lo) & (base_nll <= q_hi)
    return {
        "base_nll": base_nll,
        "answer_only_nll": ans_nll,
        "base_entropy": base_ent,
        "calib_nll": calib_nll,
        "calib_entropy": calib_ent,
        "response_tokens": rng.integers(20, 400, size=n).astype(np.int32),
        "grad_norm": rng.uniform(0.5, 3.0, size=n).astype(np.float32),
        "u_raw": u.astype(np.float32),
        "u_denoised": u_den,
        "u_target_raw": u_target,
        "semantic_emb": sem,
        "valid_mask": valid_mask,
        "probed_mask": np.ones(n, dtype=bool),
    }


class TestCoFlowCore(unittest.TestCase):
    def setUp(self) -> None:
        self.store = _synthetic_probe_store()

    def test_coflow_and_ablations(self) -> None:
        for method in COFLOW_METHODS:
            plan = select_subset(self.store, method=method, budget=32, domain="math", seed=13, batch_size=8, target_cones=4)
            self.assertEqual(plan["method"], method)
            self.assertEqual(plan["budget"], 32)
            self.assertEqual(len(set(plan["order"])), 32)
            self.assertIn("conflict", plan["diagnostics"])
            self.assertIn("coherence", plan["diagnostics"])
            self.assertIn("rotation", plan["diagnostics"])

    def test_coflow_reduces_conflict_vs_random(self) -> None:
        cf = select_subset(self.store, method="coflow", budget=40, domain="math", seed=13, batch_size=8, target_cones=4)
        rnd = select_baseline(self.store, method="random", budget=40, domain="math", seed=13, batch_size=8)
        self.assertLess(cf["diagnostics"]["conflict"], rnd["diagnostics"]["conflict"])
        self.assertGreater(cf["diagnostics"]["coherence"], rnd["diagnostics"]["coherence"])
        self.assertLess(cf["diagnostics"]["rotation"], rnd["diagnostics"]["rotation"])

    def test_isolated_baselines(self) -> None:
        for method in BASELINE_METHODS:
            budget = 240 if method == "full" else 24
            plan = select_baseline(self.store, method=method, budget=budget, domain="math", seed=13, batch_size=8)
            self.assertEqual(plan["method"], method)
            self.assertEqual(plan["budget"], budget)

    def test_medical_label_balancing(self) -> None:
        answers = ["A", "B", "C", "D"] * 60
        plan = select_subset(self.store, method="coflow", budget=32, domain="medical", seed=13, batch_size=8, answers=answers)
        self.assertEqual(plan["budget"], 32)
        for batch in plan["batches"]:
            labels = {answers[i] for i in batch}
            self.assertGreaterEqual(len(labels), 2)

    def test_graders(self) -> None:
        self.assertTrue(grade_math("math500", "Therefore \\boxed{\\frac{2}{4}}", "0.5")["correct"])
        self.assertTrue(grade_math("aime24", "Final answer is \\boxed{42}", "42")["correct"])
        self.assertFalse(grade_math("aime24", "Final answer is \\boxed{41}", "42")["correct"])
        self.assertTrue(grade_medical("Answer: B", "B")["correct"])
        self.assertAlmostEqual(unbiased_pass_at_k(5, 2, 1), 0.4, places=6)

    def test_diagnostics_standalone(self) -> None:
        u = self.store["u_denoised"].astype(np.float64)
        diag = compute_flow_diagnostics(u, self.store["base_nll"], [list(range(8)), list(range(8, 16))], np.zeros(240, dtype=np.int64))
        self.assertEqual(diag["n_selected"], 16)
        self.assertEqual(diag["n_batches"], 2)

    def test_cli_parser_subcommands(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["select", "--probe", "p.npz", "--out", "o.json"])
        self.assertEqual(args.method, "coflow")
        self.assertAlmostEqual(args.ratio, 0.041)

    def test_local_loader_csv_and_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "sample.csv"
            csv_path.write_text("problem,answer\n1+1=?,2\n2+3=?,5\n", encoding="utf-8")
            rows_csv, meta_csv = load_from_local(csv_path, domain="math", limit=2)
            self.assertEqual(len(rows_csv), 2)
            self.assertEqual(rows_csv[0]["source_index"], 0)
            self.assertEqual(meta_csv["loader"], "local_csv")

            jl_path = Path(td) / "sample.jsonl"
            jl_path.write_text(json.dumps({"instruction": "Hi", "output": "Hello"}) + "\n", encoding="utf-8")
            rows_jl, meta_jl = load_from_local(jl_path, domain="general", limit=1)
            self.assertEqual(len(rows_jl), 1)
            self.assertEqual(rows_jl[0]["source_dataset"], "sample.jsonl")
            self.assertEqual(meta_jl["loader"], "local_jsonl")


if __name__ == "__main__":
    unittest.main()
