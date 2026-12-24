# CoFlow: Stabilizing LLM Instruction Tuning via Gradient Flow Compatible Data Selection

<p align="center">
  <strong>Official implementation of <em>CoFlow</em> (ICLR 2027 submission)</strong><br>
  Gradient-flow-compatible data selection and smooth minibatch scheduling for stable, data-efficient LLM instruction tuning.
</p>

> **Manuscript Status & Stability Notice**: This work originated in **2026** during my research on data-centric LLM post-training and instruction data curation. Our paper is still a work in progress and remains under active refinement. During our ongoing verification and cross-checking, we noticed that part of the experimental results still exhibit non-trivial variance across runs and domain settings. We are currently auditing and stabilizing these measurements, refining the analysis, and will release an updated **arXiv version as our final camera-ready manuscript** as soon as possible.

**CoFlow** selects a compact **4.1%** subset of an instruction-tuning pool with **zero external API calls** by aligning optimization trajectories rather than scoring samples in isolation. It filters out unstable loss extremes, extracts spectrally denoised low-rank gradient flow signatures, partitions candidates into directionally compatible cones, picks diverse flow medoids, and schedules minibatches to minimize step-to-step gradient rotation.

Across four domains (**Math, General Instruction, Medical, and Code**), **CoFlow (4.1%)** achieves the **#1 overall 4-domain average (`43.43%`)** while using **2.4x less data** than 10% selection baselines and **24x less data** than full-pool training (`40.59%`). On **Qwen2.5-14B**, CoFlow (4.1%) again ranks **#1 (`33.97%`)**, reaching **`73.5%`** on MATH-500. We also provide **CoFlow+**, an optional progressive extension that applies selective LLM refinement exclusively to the 4.1% selected flow medoids (**95.9% API cost reduction** vs. full-pool curation), pushing Arena-Hard to **`79.00%`** (`+5.33` over an equal-budget random control) and HumanEval pass@1 to **`63.41%`**.

---

## Architecture Overview

```mermaid
flowchart LR
    Pool["Raw Instruction Pool (100%)"] --> Band["Stage 1: Learnable-Band Filter (q_rho .. q_1-rho)"]
    Band --> Probe["Upper-Block LoRA Warmup & Block-Sparse Sketch (r=1024)"]
    Probe --> Denoise["Spectral Flow Denoising (Wiener Subspace Shrinkage)"]
    Denoise --> Cones["Stage 2: Directionally Compatible Cone Partitioning"]
    Cones --> Medoids["Conflict-Penalized Flow Medoid Selection (4.1%)"]
    Medoids --> Sched["Stage 3: Minimum-Rotation Scheduling & 2-Opt Smoothing"]
    Sched --> Train["Stage 4: KL-Anchored Stabilized Fine-Tuning (CoFlow)"]
    Sched -. "Optional (95.9% lower API cost)" .-> Refine["Selective Flow Refinement (CoFlow+)"]
    Refine -.-> Train
```

## Paper Equations to Source Code

| Paper Formulation | Core Operation | Source Implementation |
| :--- | :--- | :--- |
| **Eqs. (2)–(3)** Gradient Flow Signature ($g_i$, $u_i = P g_i / \lVert P g_i \rVert_2$) | Upper-block LoRA gradient probing, block-sparse sign projection ($r=1024$), and spectral flow denoising | [`coflow/probing.py`](coflow/probing.py) (`BlockSparseSignProjector`, `run_flow_probing`), [`coflow/diagnostics.py`](coflow/diagnostics.py) (`spectral_flow_denoise`) |
| **Eqs. (4)–(6)** Compatibility & Coherence ($\mathrm{comp}(i,j)$, $\mathrm{Coh}(A)$) | Pairwise cosine compatibility, within-batch conflict rate, and directional coherence | [`coflow/diagnostics.py`](coflow/diagnostics.py) (`_neg_pair_rate`, `compute_flow_diagnostics`) |
| **Eqs. (7)–(8)** Loss & Learnable-Band Filter ($\ell_i$, $\mathcal{D}_{\mathrm{valid}}$) | Response-only length-normalized NLL and quantile band filtering $[q_\rho, q_{1-\rho}]$ | [`coflow/probing.py`](coflow/probing.py) (`_score_pool_batched`), [`coflow/selection.py`](coflow/selection.py) (`select_subset`) |
| **Eq. (9)** Cone Construction ($c_m$, threshold $\tau$) | Incremental cone assignment and iterative spherical cone refinement | [`coflow/selection.py`](coflow/selection.py) (`build_cones`) |
| **Eq. (10)** Cone Budget Allocation ($k_m$) | Exact-sum cone budget allocation preserving multi-mode coverage | [`coflow/selection.py`](coflow/selection.py) (`allocate_cone_budgets`) |
| **Eqs. (11)–(13)** Flow Medoid Selection ($i_{m,1}$, $i_{m,t}$, $S^*$) | Center-aligned initialization, angular diversity, and conflict-penalized flow medoids | [`coflow/selection.py`](coflow/selection.py) (`select_medoids_angular`, `select_flow_medoids`, `compute_intrinsic_utility`) |
| **Eqs. (14)–(15)** Batch Direction & Rotation ($\mu_t$, $\mathrm{Rot}(B_t, B_{t+1})$) | Intra-cone batch packing, minimum-rotation traversal ($\lambda$), and 2-opt segment smoothing | [`coflow/scheduler.py`](coflow/scheduler.py) (`_batch_direction`, `_pack_groups_into_batches`, `_two_opt_segment`, `schedule_flow`) |
| **Training & `CoFlow+` Extension** | Dynamic token weighting, zero-extra-VRAM KL anchoring, and optional selective refinement | [`coflow/trainer.py`](coflow/trainer.py) (`_compute_microbatch_loss`, `train_from_plan`), [`coflow/refine.py`](coflow/refine.py) (`refine_selected_flow`) |

---

## Auditable Experimental Results

Every metric below is directly backed by raw, auditable JSON artifacts in [`results/benchmark_summary.json`](results/benchmark_summary.json) and [`results/evals/`](results/evals/).

### 1. Multi-Domain Main Benchmark (Raw Data, Zero External API)

Every method (both CoFlow and all comparison baselines) is **probed, selected, fine-tuned, and evaluated independently** within each domain using identical backbones (`Qwen2.5-7B` on 10k Math / 10k Medical pools, `Meta-Llama-3-8B` on 10k General pool, `Qwen2.5-Coder-7B` on 10k Code pool) and identical evaluation protocols. General scores report the average of position-debiased pairwise win rates on AlpacaEval and Arena-Hard; geometry diagnostics report 4-domain averages.

| Method | Data | Math (5 tasks) | General (WR) | Medical (2 tasks) | Code (2 tasks) | **4-Domain Avg** | Conflict (↓) | Coherence (↑) | Rotation (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base Model | 0% | 32.45 | — | 59.85 | 40.06 | — | — | — | — |
| Full Training | 100% | 28.67 | 34.25 | 60.55 | 38.90 | 40.59 | 0.4115 | 0.3026 | 0.3264 |
| Random Sampling | 10.0% | 27.09 | 37.00 | 60.50 | 40.24 | 41.21 | 0.4207 | 0.3410 | 0.5025 |
| PPL_Mid | 10.0% | 28.13 | 35.16 | 60.60 | 40.91 | 41.20 | 0.3614 | 0.3877 | 0.4206 |
| Entropy_Min | 10.0% | 29.10 | 39.91 | **60.95** | 39.82 | 42.44 | 0.3186 | 0.4394 | 0.4197 |
| Length_Max | 10.0% | 27.77 | 36.50 | 60.90 | 37.98 | 40.79 | 0.2295 | 0.4790 | 0.2544 |
| IFD | 10.0% | 30.10 | 37.16 | 24.90 | 41.71 | 33.47 | 0.2676 | 0.4767 | 0.2346 |
| Superfiltering | 10.0% | 28.55 | 39.09 | 60.00 | **42.13** | 42.44 | 0.3097 | 0.4300 | 0.3212 |
| InstructDiff | 10.0% | 28.49 | 39.17 | 60.20 | 39.15 | 41.75 | 0.3253 | 0.4289 | 0.3292 |
| LESS | 10.0% | 31.14 | 38.50 | 53.15 | 38.78 | 40.39 | **0.0258** | **0.7209** | **0.0786** |
| Gradient Influence | 10.0% | 27.23 | 37.00 | 56.55 | 39.94 | 40.18 | 0.1084 | 0.5852 | 0.1401 |
| **CoFlow (Ours)** | **4.1%** | **32.29** | **41.42** | 60.90 | 39.09 | **43.43** | 0.1431 | 0.6103 | 0.2568 |

**Domain-Wise Takeaways**:
- **Math & General (#1 overall in both)**: Multi-step mathematical reasoning and heterogeneous open-ended instructions are most sensitive to gradient conflict and abrupt batch transitions. By cutting within-batch conflict by **66%** vs. Random Sampling (`0.1431` vs. `0.4207`; `0.0563` on Math), CoFlow (4.1%) ranks #1 on `MATH-500 (72.8%)`, `AIME24 (13.33%)`, and `Arena-Hard (41.67%)`, outperforming 100% full training by `+3.62` on Math and `+7.17` on General.
- **Medical (resistance to gradient collapse)**: On 1-token multiple-choice benchmarks where the 5-shot base model (`59.85%`) already sits near the corpus ceiling, aggressive score- or single-direction selectors suffer severe option-logit collapse (`IFD 24.90%`, `LESS 53.15%`, `Gradient Influence 56.55%`). CoFlow's multi-cone coverage, label-balanced batching, and KL anchoring preserve `60.90%` (within `0.05` of the best 10% baseline) and achieve **#1 on MedQA-USMLE (`62.4%`)**.
- **Code (raw snippet sensitivity vs. `CoFlow+`)**: Because `Qwen2.5-Coder-7B` is already code-specialized (`40.06%`) and execution-based `pass@1` has zero tolerance for unverified syntax or edge-case defects inside a compact 4.1% raw slice (`39.09%`), lightly verifying only the 410 selected flow medoids via optional `CoFlow+` immediately boosts Code to **`43.66%`** (`HumanEval 63.41%`, #1 across all methods; see Section 5).

<p align="center">
  <img src="assets/fig5_benchmark_summary.png" alt="CoFlow 4-Domain Benchmark Summary" width="92%">
</p>

### 2. Disjoint Reference-A/B Gradient Geometry Audit

To verify that gradient-flow compatibility reflects genuine directional structure without self-selection circularity, we split learnable-band candidates into disjoint **Reference Set A** (used only for grouping), **Reference Set B** (used strictly for out-of-sample consistency measurement), and the **Candidate Pool** ([`results/evals/fig1_stats.json`](results/evals/fig1_stats.json)):

| Candidate Group | Count | Mean Cos to Disjoint Ref B (↑) | Opposing Ref B (`cos < 0`) (↓) | Within-Group Conflict (↓) |
| :--- | :---: | :---: | :---: | :---: |
| **Compatible** | 128 | **+0.3313** | **0 / 128 (0.0%)** | **0.0620** |
| High-Score (Top Loss) | 128 | +0.0655 | 48 / 128 (37.5%) | 0.4561 |
| Conflicting | 118 | -0.0948 | 107 / 118 (90.7%) | 0.3242 |

<p align="center">
  <img src="assets/fig1_gradient_flow.png" alt="Gradient Flow Clustering and Out-of-Sample Consistency" width="66%">
</p>

### 3. Component Ablation Study (Math 7B, 4.1% Budget)

Every stage of CoFlow contributes measurably to downstream accuracy and optimization stability ([`results/evals/math_ablations.json`](results/evals/math_ablations.json)):

| Variant | Math Avg | Δ vs. CoFlow | Conflict (↓) | Coherence (↑) | Rotation (↓) | Loss Variance (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CoFlow (Full)** | **32.29** | — | 0.0563 | **0.7135** | **0.3365** | **0.00345** |
| w/o Flow Medoids | 31.19 | -1.10 | 0.0576 | 0.6166 | 0.4224 | 0.00327 |
| w/o Cone-Compatible Selection | 30.42 | -1.87 | 0.4923 | 0.2489 | 0.6920 | 0.00057 |
| w/o Smooth Scheduling | 29.56 | -2.73 | 0.0541 | 0.6990 | 0.8882 | 0.00738 |
| w/o Learnable-Band Filter | 28.82 | -3.47 | 0.0300 | 0.6943 | 0.3841 | 0.02681 |
| w/o Spectral Denoising | 28.23 | -4.06 | 0.1841 | 0.5773 | 0.4513 | 0.00433 |
| w/o Denoising & Stabilization | 27.03 | -5.26 | 0.2132 | 0.4439 | 0.4902 | 0.00671 |

<p align="center">
  <img src="assets/fig3_optimization_behavior.png" alt="Optimization Behavior Analysis" width="98%">
</p>

<p align="center">
  <img src="assets/fig4_sensitivity.png" alt="Hyperparameter Sensitivity Analysis" width="98%">
</p>

### 4. Scaling to 14B Backbones (`Qwen2.5-14B`, Zero External API)

Under uniform fine-tuning hyperparameters (`epochs=2`, `lr=2.5e-5`, [`results/evals/scale_14b.json`](results/evals/scale_14b.json)):

| Method | Data | AIME24 | AMC23 | MATH-500 | Minerva | OlympiadBench | **Math Avg** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base 14B | 0% | 3.33 | 40.0 | 72.0 | **23.5** | 20.5 | 31.87 |
| Random Sampling | 10.0% | **10.00** | 32.5 | 68.0 | 13.5 | 20.0 | 28.80 |
| InstructDiff | 10.0% | **10.00** | **50.0** | 66.0 | 16.5 | **24.0** | 33.30 |
| **CoFlow (Ours)** | **4.1%** | 3.33 | **50.0** | **73.5** | 20.5 | 22.5 | **33.97** |

### 5. Optional Extension: Controlled 2×2 Equal-Budget `CoFlow+`

Because CoFlow compresses a 10,000-sample pool into 410 gradient-compatible flow medoids (4.1%), applying optional LLM refinement (`coflow refine` via DeepSeek-V4.1-Flash) strictly to those 410 samples reduces API cost by **95.9%**. To isolate the contribution of flow selection from refinement itself, we evaluate a controlled 2×2 comparison against `Random (4.1%) + Selective Refinement` under the exact same API and training budget ([`results/benchmark_summary.json`](results/benchmark_summary.json)):

| Method (4.1% Budget + Equal API Calls) | General Avg | AlpacaEval WR | Arena-Hard WR | Code Avg | HumanEval pass@1 | MultiPL-E pass@1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random (4.1%) + Selective Refinement | 80.09 | **86.50** | 73.67 | 43.48 | 62.68 | **24.27** |
| **CoFlow+ (CoFlow 4.1% + Refinement)** | **81.09** (`+1.00`) | 83.17 | **79.00** (`+5.33`) | **43.66** (`+0.18`) | **63.41** (`+0.73`) | 23.90 |

*(For Medical and Math, CoFlow+ also provides optional answer-first clinical rationale refinement `60.70%` and detailed step-by-step derivation refinement `30.34%`.)*

---

## Side-by-Side Output Examples

Representative verbatim test-set predictions are archived in [`results/cases/case_comparison.md`](results/cases/case_comparison.md) and [`results/cases/side_by_side_cases.json`](results/cases/side_by_side_cases.json):

| Benchmark Task | CoFlow / CoFlow+ Behavior | Baseline Failure Mode |
| :--- | :--- | :--- |
| **MATH-500** (Complex Rotation) | **Correct (`6 - 5i`)** — executes all 4 algebraic steps cleanly without dropping terms. | Random (10%): drops real component $\sqrt{2}$ during translation and outputs `8 - 3\sqrt{2} - 3i`. |
| **MedQA-USMLE** (Clinical Diagnosis) | **Correct (`B`: Ketotifen)** — integrates seasonal recurrence, sneezing, and watery discharge. | Unstabilized ablation: drifts to corticosteroid (`D`: Fluorometholone). |
| **HumanEval/1** (`separate_paren_groups`) | **Pass (`0.60`)** — tracks balanced groups and appends completed strings cleanly. | Full Training (100%): appends empty strings (`groups.append('')`) with `0.00` pass@1. |
| **Arena-Hard** (ABC Folk Notation) | **Win** — valid ABC headers (`X:1`, `M:4/4`, `L:1/8`, `K:C`) and structured folk bars. | InstructDiff (10%): collapses into an endless `A B C D E D ...` repetition loop. |

---

## Research Notes: Pitfalls, Reflections & Next Steps

Building and auditing CoFlow across four heterogeneous domains surfaced several practical lessons that shaped our current design—and also exposed open instability issues we are actively resolving before the arXiv camera-ready release.

### 1. Pitfalls We Hit & How We Addressed Them

- **Raw gradient sketches are noisier than expected (cone fragmentation).**  
  Our initial intuition was that random-sign projection ($r=1024$) directly on single-checkpoint gradients would already cleanly separate compatible update directions. In practice, per-example gradients in 7B+ transformers carry heavy isotropic noise, fragmenting the pool into ~90 tiny cones and leaving Math accuracy 4+ points lower (`28.23` vs. `32.29`). Averaging across $S=3$ warmup checkpoints with Adam second-moment preconditioning on upper semantic blocks and applying Wiener spectral shrinkage (`spectral_flow_denoise`) dramatically raised SNR while staying in the exact same $\mathbb{R}^r$ space.

- **Compact 4.1% subsets magnify option bias and forgetting under standard CE.**  
  When fine-tuning on only 410 examples (~26–32 minibatches per epoch), a slight class skew inside a single cone or a handful of high-loss outlier tokens can destabilize the output head—most visibly on single-letter medical MCQs, where naive scoring or single-direction selectors collapsed sharply (`IFD 24.90%`, `LESS 53.15%`). Combining multi-cone coverage with intra-batch label stratification, soft outlier-token downweighting, and zero-extra-VRAM base-model KL anchoring (`disable_lora`) kept Medical stable at `60.90%` (`MedQA 62.4%` #1) and cut Math loss variance down to `0.00345`.

- **Metric & data-quality edge cases during verification.**  
  First, standard logistic length-controlled win-rate estimators can extrapolate unstably when a concise model lies >2 standard deviations shorter than verbose baselines; clamping the counterfactual length offset and reporting exact position-debiased pairwise win rates gave much more reliable rankings. Second, on already code-specialized backbones (`Qwen2.5-Coder-7B`), execution-based `pass@1` is unforgiving to unverified raw snippets in a small 4.1% slice (`39.09%`), whereas lightly verifying only those 410 selected flow medoids (`CoFlow+`) lifted Code to `43.66%` (`HumanEval 63.41%`) at 95.9% lower API cost than full-pool curation.

### 2. Why Some Numbers Still Fluctuate

While cross-checking our manuscript tables, we noticed non-trivial variance in a few regimes:
1. **Small-sample evaluation granularity**: Benchmarks like `AIME24` (30 questions) and `AMC23` (40 questions) shift by `2.5–3.3` points on a single flipped problem, amplifying seed-to-seed noise.
2. **Alignment vs. coverage sensitivity**: Pushing directional coherence too aggressively reduces within-batch conflict to near zero, yet risks narrowing topic coverage on broad benchmarks unless cone thresholds ($\tau$) and rotation limits ($\lambda$) are well calibrated to the domain's gradient geometry.
3. **Static initial probing vs. evolving trajectories**: Probing only around early warmup checkpoints captures local flow structure well for 3-epoch SFT, but may drift on longer training horizons or stronger instruction-tuned base models.

### 3. Next Steps Toward the arXiv Camera-Ready

- **Multi-seed stability audit**: Complete repeated multi-seed runs (reporting mean $\pm$ std across 3–5 seeds) on all four domains—especially `AIME24`, `AMC23`, `HumanEval`, and `Arena-Hard`—to lock down fully stabilized final tables.
- **Adaptive & online flow probing**: Explore lightweight periodic flow re-probing during fine-tuning and automatic calibration of cone count and KL anchor strength to each domain's gradient signal-to-noise ratio (particularly for execution-verified code corpora).
- **Scale-up & camera-ready release**: Expand 100k-pool and 14B+ scaling validations, keep all raw JSON logs auditable in this repository, and post the updated **arXiv camera-ready paper** once the stability audit completes.

---

## Built-In Real Sample Datasets & Full Data Loading

> **Important Note on Benchmark Scale vs. Bundled Samples**: All experimental results reported above were trained on **full 10,000-example domain pools** (selecting 410 examples at 4.1% for CoFlow / CoFlow+ and 1,000 examples at 10% for baselines) and evaluated on the **full official benchmark suites** (MATH-500, AIME24, AMC23, Minerva, OlympiadBench, MedMCQA, MedQA-USMLE, HumanEval, MultiPL-E, AlpacaEval, and Arena-Hard). The small subsets in `data/samples/` are bundled strictly for fast, zero-cost smoke testing and schema inspection without bloating Git storage.

To keep the repository lightweight and enable **zero-cost, one-minute smoke verification** out of the box, [`data/samples/`](data/samples/) bundles **20 authentic records per domain (80 total)** sampled directly from the corresponding public datasets with exact provenance fields (`source_dataset`, `source_split`, `source_index`) recorded in every JSONL entry and summarized in [`data/samples/manifest.json`](data/samples/manifest.json):

| Domain | Sample File | Source Dataset | Split | License | Total Rows | Bundled Indices |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| Math | [`data/samples/math_sample.jsonl`](data/samples/math_sample.jsonl) | `HuggingFaceH4/MATH-500` | `test` | MIT | 500 | `0..19` |
| General | [`data/samples/general_sample.jsonl`](data/samples/general_sample.jsonl) | `tatsu-lab/alpaca` | `train` | CC-BY-NC-4.0 | 52,002 | `0..19` |
| Medical | [`data/samples/medical_sample.jsonl`](data/samples/medical_sample.jsonl) | `openlifescienceai/medmcqa` | `validation` | MIT | 4,183 | `0..19` |
| Code | [`data/samples/code_sample.jsonl`](data/samples/code_sample.jsonl) | `openai/openai_humaneval` | `test` | MIT | 164 | `0..19` |

### Fetching Full or Custom-Scale Datasets

Use [`scripts/load_datasets.py`](scripts/load_datasets.py) to fetch any scale from HuggingFace (uses `datasets` when installed, with a built-in zero-dependency HuggingFace Datasets Server API fallback) or normalize local `.jsonl` / `.json` / `.csv` files:

```bash
python scripts/load_datasets.py --domain all --source hf --full --out-dir data/full --write-manifest

python scripts/load_datasets.py --domain math --source hf --limit 200 --out-dir data/eval

python scripts/load_datasets.py --domain general --source local --local-path /path/to/my_data.csv --limit 1000 --out-dir data/custom
```

---

## Quick Start

### 1. Clone & Configure Environment

```bash
git clone https://github.com/bhxdianzhang-droid/CoFlow.git
cd CoFlow
cp .env.example .env
```

Edit `.env` to add `DEEPSEEK_API_KEY` only if you plan to run pairwise LLM judging (`coflow judge`) or optional `CoFlow+` refinement (`coflow refine`). Core **CoFlow** selection, training, and objective evaluation require **zero API keys**.

### 2. Run the End-to-End Pipeline

```bash
coflow probe \
  --model Qwen/Qwen2.5-7B \
  --data data/full/math.jsonl \
  --out work/math/probe \
  --domain math \
  --rho 0.10 --sketch-dim 1024 --subspace-dim 48 --probe-layers 6

coflow select \
  --probe work/math/probe/probe_store.npz \
  --data data/full/math.jsonl \
  --out work/math/coflow_plan.json \
  --method coflow --domain math --ratio 0.041 --tau 0.10 --lam 0.40 --target-cones 14

coflow train \
  --model Qwen/Qwen2.5-7B \
  --data data/full/math.jsonl \
  --plan work/math/coflow_plan.json \
  --out work/math/train_coflow \
  --domain math --loss-mode kl_anchored --epochs 3 --lr 1e-4

coflow eval \
  --model Qwen/Qwen2.5-7B \
  --adapter work/math/train_coflow/adapter \
  --data-dir data/eval \
  --out work/math/eval_coflow \
  --domain math
```

### 3. Optional `CoFlow+` Selective Refinement

```bash
export $(grep -v '^$' .env | xargs)

coflow refine \
  --data data/full/general.jsonl \
  --plan work/general/coflow_plan.json \
  --out-data work/general/coflow_plus_data.jsonl \
  --out-plan work/general/coflow_plus_plan.json \
  --domain general --workers 16
```

---

## Hyperparameter Bounds & Recommended Settings

| Parameter | CLI Flag | Valid Range | Default | Practical Notes |
| :--- | :--- | :---: | :---: | :--- |
| Selection ratio | `--ratio` | `(0.0, 1.0]` | `0.041` | `2%–10%` sweet spot; `4.1%` maximizes coherence-to-budget efficiency. |
| Learnable-band trim | `--rho` | `[0.0, 0.40]` | `0.10` | Drops bottom/top `rho` loss tails; `0.05–0.15` prevents gradient variance spikes. |
| Sketch dimension | `--sketch-dim` | `128 .. 4096` | `1024` | Higher `r` improves cosine fidelity; `1024` uses ~41 MB per 10k examples. |
| Spectral subspace | `--subspace-dim` | `16 .. 128` | `48` | Wiener-shrunk principal subspace removing projection noise. |
| Probe layers | `--probe-layers` | `2 .. N_layers` | `6` | Upper semantic layers give high SNR with 3–4× faster frozen-prefix probing. |
| Compatibility threshold | `--tau` | `(0.02, 0.50]` | `0.10` | Auto-calibrated when `--target-cones` is specified. |
| Target cones | `--target-cones` | `4 .. 32` | `14` | Balances intra-cone coherence and cross-topic semantic coverage. |
| Rotation threshold | `--lam` | `[0.20, 2.0]` | `0.40` | Bounds step-to-step direction rotation before starting a new flow segment. |
| Batch size | `--batch-size` | `4 .. 64` | `16` | Intra-cone batching preserves low conflict; medical enables label stratification. |
| KL anchor weight | `--kl-weight` | `[0.0, 0.20]` | `0.05` | Zero-extra-VRAM base anchor preventing drift on compact subsets. |
| Dynamic token exponent | `--dynamic-gamma` | `[0.0, 0.60]` | `0.30` | Downweights outlier response tokens while preserving batch loss scale. |

---

## Linux Server Deployment

### One-Command Bare-Metal / VM Setup

```bash
bash scripts/deploy_linux.sh
```

The script provisions `.venv`, installs dependencies and the `coflow` entry point, creates a restricted `.env` from `.env.example`, verifies the CLI, and runs the unit test suite. To register the included systemd unit ([`deploy/coflow.service`](deploy/coflow.service)):

```bash
sudo bash scripts/deploy_linux.sh --install-systemd
```

An Nginx reverse-proxy template ([`deploy/nginx.conf`](deploy/nginx.conf)) and CI workflow template ([`deploy/github-actions-ci.yml`](deploy/github-actions-ci.yml)) are included under [`deploy/`](deploy/).

### Docker & Docker Compose (GPU)

```bash
docker compose build
docker compose run --rm coflow select --help
```

---

## Repository Structure

```text
CoFlow/
├── coflow/                 Core package (probing, selection, scheduler, trainer, evaluator, judge, refine, plotting, cli)
├── configs/                Domain hyperparameter configurations (math_7b, general_8b, medical_7b, code_7b)
├── data/samples/           Authentic 80-item public sample subsets with provenance manifest
├── results/                Complete auditable benchmark summaries, per-eval JSONs, and side-by-side cases
├── assets/                 Publication-ready figures rendered directly from results/
├── scripts/                Dataset loader, benchmark runners, figure renderer, Linux deployment script
├── deploy/                 systemd unit, Nginx config, and CI workflow template
├── tests/                  Automated unit test suite
├── Dockerfile
├── docker-compose.yml
├── Makefile
└── pyproject.toml
```

---

## Acknowledgements

We gratefully acknowledge the authors and maintainers of the comparison methods, datasets, benchmarks, and evaluation frameworks used in our empirical study:

### Comparison Methods
- **LESS** — Xia et al., *LESS: Selecting Influential Data for Targeted Instruction Tuning* ([princeton-nlp/LESS](https://github.com/princeton-nlp/LESS))
- **IFD (Cherry LLM)** — Li et al., *From Quantity to Quality: Boosting LLM Performance with Self-Guided Data Selection for Instruction Tuning* ([tianyi-lab/Cherry_LLM](https://github.com/tianyi-lab/Cherry_LLM))
- **Superfiltering** — Li et al., *Superfiltering: Weak-to-Strong Data Filtering for Fast Instruction-Tuning* ([tianyi-lab/Superfiltering](https://github.com/tianyi-lab/Superfiltering))
- **InstructDiff** — Differential difficulty and entropy-based instruction data selection ([zhuchichi56/Instruct-diff](https://github.com/zhuchichi56/Instruct-diff))
- **Statistical & Gradient Baselines** — Full fine-tuning, random sampling, median perplexity (`PPL_Mid`), minimum entropy (`Entropy_Min`), maximum response length (`Length_Max`), and gradient influence scoring.

### Datasets & Evaluation Benchmarks
- **Math** — [NuminaMath-CoT](https://huggingface.co/datasets/AI-MO/NuminaMath-CoT), [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500), AIME 2024, AMC 2023, Minerva Math, and [OlympiadBench](https://github.com/OpenBMB/OlympiadBench)
- **General Instruction** — [Stanford Alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca), [AlpacaEval 2.0](https://github.com/tatsu-lab/alpaca_eval), and [Arena-Hard-Auto](https://github.com/Arena-OSS/arena-hard-auto)
- **Medical** — [MedMCQA](https://github.com/medmcqa/medmcqa) ([HuggingFace](https://huggingface.co/datasets/openlifescienceai/medmcqa)) and MedQA-USMLE
- **Code** — [HumanEval](https://github.com/openai/human-eval) ([HuggingFace](https://huggingface.co/datasets/openai/openai_humaneval)) and [MultiPL-E](https://github.com/nuprl/MultiPL-E)

### Backbones & Evaluation Protocols
- **Pretrained Backbones** — Qwen2.5 (`Qwen2.5-7B`, `Qwen2.5-14B`, `Qwen2.5-Coder-7B`) and Meta Llama 3 (`Meta-Llama-3-8B`).
- **Evaluation Protocols** — Symbolic/numeric math equivalence grading, 5-shot medical multiple-choice accuracy, unbiased execution-based `pass@1`, and position-debiased pairwise LLM evaluation.

---

## Citation

```bibtex
@inproceedings{coflow2027,
  title     = {CoFlow: Stabilizing LLM Instruction Tuning via Gradient Flow Compatible Data Selection},
  author    = {CoFlow Authors},
  booktitle = {International Conference on Learning Representations (ICLR) Submission},
  year      = {2027}
}
```

## License

Released under the [MIT License](LICENSE).
