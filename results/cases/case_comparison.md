# Side-by-Side Qualitative Output Comparison

All six examples below are verbatim test-set predictions archived in [side_by_side_cases.json](./side_by_side_cases.json), comparing **CoFlow** (4.1% selected, zero external API) and **CoFlow+** (4.1% + optional selective refinement) against baseline models trained on the exact same backbones.

---

## Case 1 — Mathematical Reasoning (`MATH-500`, `test/precalculus/990.json`)

**Prompt**: Let $z = 2 + \sqrt{2} - (3 + 3\sqrt{2})i$ and $c = 2 - 3i$. Find $w$ when $z$ is rotated around $c$ by $\frac{\pi}{4}$ counter-clockwise.  
**Reference Answer**: `6 - 5i`

| Model | Verdict | Key Derivation Behavior |
| :--- | :---: | :--- |
| **CoFlow (4.1%)** | **Correct** (`\boxed{6 - 5i}`) | Preserves all four steps cleanly: translates $z' = z - c = \sqrt{2} - 3\sqrt{2}i$, multiplies by $e^{i\pi/4} = \frac{\sqrt{2}}{2}(1+i)$ term by term to obtain $4 - 2i$, and translates back to $w = 6 - 5i$. |
| Random Sampling (10%) | Incorrect (`\boxed{8 - 3\sqrt{2} - 3i}`) | Drops the real part $\sqrt{2}$ during subtraction ($z - c \to -3\sqrt{2}i$), collapses the rotated vector into a real number $6 - 3\sqrt{2}$, and carries the algebraic error into the final answer without self-checking. |

**Takeaway**: Eliminating conflicting gradients in the training flow preserves multi-step algebraic discipline instead of collapsing to shortcut expansions.

---

## Case 2 — Physics & Unit Formatting (`Minerva`, `id=2`)

**Prompt**: A glass right-triangle prism ($n = 1.5$) receives light entering leg $L$ normal to the surface and striking hypotenuse $H$ internally. Compute the critical angle in degrees to 3 significant figures.  
**Reference Answer**: `41.8` (`209/5`)

| Model | Verdict | Key Derivation Behavior |
| :--- | :---: | :--- |
| **CoFlow (4.1%)** | **Correct** (`\boxed{41.8}`) | Applies Snell's law $1.5 \sin\theta_c = 1 \Rightarrow \theta_c = \arcsin(2/3) \approx 41.81^\circ$, rounds to three significant figures, and outputs a clean numerical boxed value `\boxed{41.8}` degrees. |
| Random Sampling (10%) | Incorrect (`\boxed{41.8^\circ}`) | Computes the same intermediate angle but injects a non-numeric degree symbol inside `\boxed{}`, failing exact numerical answer formatting. |

---

## Case 3 — Multi-Cue Clinical Diagnosis (`MedQA-USMLE`, `id=4`)

**Prompt**: 35-year-old man with itchy, watery eyes and sneezing for one week (similar springtime episode last year), bilateral conjunctival injection with watery discharge, normal anterior chamber. Most appropriate treatment?  
Options: `A. Erythromycin ointment` | `B. Ketotifen eye drops` | `C. Warm compresses` | `D. Fluorometholone eye drops`  
**Reference Answer**: `B` (topical antihistamine/mast-cell stabilizer for seasonal allergic conjunctivitis)

| Model | Verdict | Key Clinical Behavior |
| :--- | :---: | :--- |
| **CoFlow (4.1%)** | **Correct (`B`)** | Integrates seasonal recurrence, sneezing, pruritus, and watery discharge to select first-line antihistamine therapy (`Ketotifen`). |
| w/o Denoising & Stabilization (4.1%) | Incorrect (`D`) | Defaults to a topical corticosteroid (`Fluorometholone`), reflecting option-logit drift when noisy gradients and unstratified minibatches are left unstabilized. |

---

## Case 4 — Algorithmic Code Generation (`HumanEval/1`, `separate_paren_groups`)

**Prompt**: Separate a string containing balanced nested parentheses (ignoring spaces) into a list of top-level balanced group strings.

| Model | Verdict (`pass@1`) | Key Code Behavior |
| :--- | :---: | :--- |
| **CoFlow (4.1%)** | **Pass (`0.60`)** | Tracks balanced counts cleanly (`current_group.count('(') == current_group.count(')')`) and appends each completed balanced group to `groups`. |
| Full Training (100%) | Fail (`0.00`) | Allocates a `stack` template but appends empty strings (`groups.append('')`) whenever the stack empties, decoupling syntax boilerplate from task semantics. |

---

## Case 5 — Factual Precision (`AlpacaEval`, `id=0`)

**Prompt**: What are the names of some famous actors that started their careers on Broadway?

| Model | Verdict | Key Response Behavior |
| :--- | :---: | :--- |
| **CoFlow (4.1%)** | **Win** | Concise, high-precision answer listing Meryl Streep, Al Pacino, and Robert De Niro without hallucinated or borderline filler. |
| Random Sampling (10%) | Loss | Over-extends into borderline examples with looser factual precision. |

---

## Case 6 — Structured Format Instruction Following (`Arena-Hard`, `328c149ed45a41c0b9d6f14659e63599`)

**Prompt**: Use ABC notation to write a melody in the style of a folk tune.

| Model | Verdict | Key Response Behavior |
| :--- | :---: | :--- |
| **CoFlow+ (4.1% + Refinement)** | **Win** | Produces syntactically valid ABC notation with complete header fields (`X:1`, `T:`, `M:4/4`, `L:1/8`, `K:C`), repeat bars (`|:`, `|]`), A-B-A-B folk phrasing, and concise explanation. |
| InstructDiff (10%) | Loss (Collapse) | Suffers severe repetition collapse (`A B C D E D C D E D ...` repeated hundreds of tokens) with zero ABC headers or bar lines. |

---

## Summary of Observed Failure Modes

| Comparison Method | Observed Failure Pattern | Underlying Optimization Mechanism |
| :--- | :--- | :--- |
| Random Sampling (10%) | Dropped algebraic terms, formatting noise, factual over-extension | High within-batch gradient conflict (`0.4207`) and abrupt transitions (`0.5025`) |
| Full Training (100%) | Syntactic boilerplate decoupled from task semantics (`groups.append('')`) | Unfiltered conflicting gradients (`0.4115`) dilute semantic supervision |
| InstructDiff (10%) | Format collapse into degenerate token repetition loops | Unconstrained update rotation (`0.3292`) and noisy outlier samples |
| w/o Denoising & Stabilization (4.1%) | Option bias drift on multi-cue clinical MCQs | Raw sketch noise and unanchored updates destabilize short-answer logits |
| **CoFlow (4.1%) / CoFlow+** | Consistent multi-step derivations, structured formatting, balanced clinical predictions | Low within-batch conflict (`0.1431`, Math `0.0563`), high coherence (`0.6103`), smooth batch rotation (`0.2568`) |
