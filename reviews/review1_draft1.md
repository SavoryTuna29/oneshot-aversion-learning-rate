# Red-team review: oneshot_delay/paper.md (draft 1)

Reviewer: Claude red-team agent, 2026-11-30. Nothing shipped was edited. All checks ran on a scratch copy of `repro/`.

## Verdict: publishable after the fixes below, not as-is

The short- and medium-delay dampening reproduces exactly and survives every pseudoreplication check. The **delay axis is confounded with generation time** (finding D1). The title, the long-delay row and §5 therefore claim more than the design supports. Several sentences also contradict the paper's own numbers.

## 1. Re-derived numbers

`reproduce_numbers.py` ran cleanly (numpy only). Its output is **byte-identical** to the shipped `numbers.txt` and `numbers.json`. `make_figures.py` reproduces Figs 1–3. The pixel differences are font antialiasing only; I checked visually.

Every bracketed number in the abstract, §4 tables, §4.4 and §6 matches the script. Problems:

| Line | Issue |
|---|---|
| 24, 122 | "falls with K in every seed" is false. Strictly decreasing over K: **59/60 (S), 27/60 (M)**. What holds is ρ<0 in 60/60 and K0>K4 in 60/60. |
| 26 | "effect vanishes" contradicts its own CI [−0.082, −0.004] and line 130 (K0−K1 = +0.22, K1−K4 = −0.27). |
| 33 | "five pre-registered misses": the §6.1 table has **7** MISS rows (GK-2, GK-3, GK-4, GR-3/4, R12-Q1, DS-1..4, R13-2a), covering more than 7 IDs. |
| 99–101 vs 180 | WQ-5–7 are attributed to the headline grid, but WQ-5/6 are the η arms (line 180, table line 231). |
| 99–101 | The headline predictions were registered after the batched grid had been seen. Say "replication, predictions registered after the batched results". |
| 236 | "looked like half" (0.116/0.207 = 0.56) is not printed by the script. |

Numbers with no reproducible source: ICC ≈ 0.55 and "2.4× too narrow" (disclosed as not re-derived), "7–20 CPU-minutes", "about 10 generations" in the assay, and the **2.24** constant (see §3).

## 2. Design-flaw hunt

**D1 (major): delay is confounded with generation time and effective toxicity.** Runs stop at mean generation 46, but the number of steps that takes differs about 5× by delay (from `config.json` t_end):

| Delay | steps to gen 46 | steps/gen | map re-draws per run | generations per re-draw |
|---|---|---|---|---|
| 1–3 | ~7,000–7,200 | ~153 | ~47 | ~1 |
| 5–10 | ~4,700–5,300 | ~108 | ~33 | ~1.4 |
| 10–12 | ~3,400–3,700 | ~77 | ~24 | ~2 |
| 12–20 | ~1,450–1,510 | ~32 | ~10 | ~4.7 |

At long delay a lifetime (~32 steps) is barely longer than the illness delay. The world also stays fixed for about 4–5 generations, and Stephens-type theory predicts learning is lost under exactly those conditions, whatever the credit-assignment difficulty.

A likely cause is in the code (not tested):
- Illness is a deferred debt, `onset = min(due, E)` (`sim2.py` ~1830).
- Newborns start debt-free (`sim2.py` 2745), and the debt of an agent that dies disappears.

So longer delays let more toxin cost be passed on or escaped. That would explain faster breeding and weaker selection for avoidance. The "long delay", "shape over delay" and §5 "why the effect shrinks" claims cannot be attributed to delay as such. Even S vs M differ 1.4× in generation time.

**Fix:** report steps per generation per cell, state the confound in the abstract and §6.4, and reword (see §3). A run with equal steps or with debt inheritance would be needed to claim a delay effect.

**D2: the one-shot term is a free multiplier on the same learner.** `sim2.py` line 805: `dw -= 8·H·η·K·y·e·x_LI`. The cost is charged on η·|H| only (lines 1676–1679), so K raises the effective step on novel foods to α(1+K·novelty) at no cost. If there is a fixed optimal effective rate, the evolved α should fall roughly as 1/(1+K·nov). The dampening is therefore close to built in. §5 must name this as the leading null explanation. "The one-shot step does the graded learner's work" cannot be told apart from it.

**D3: the gradient assay does not isolate the graded learner.** `j2grad.py` multiplies H, which also scales the one-shot step (the `osnoH` variant was not used). β is the gradient on the whole learner's gain. "The graded gain is still favoured, not hidden" is therefore not what was tested.

Minor points:
- The stored w2 offsets are not rescaled when H is multiplied, so the implied a₁ jumps by 1/m (a transient).
- The assay used batched populations and one assay seed (12345).

**D4: the mutation-scale artefact undermines the mechanism and the "flat at K=4" framing, not the dampening direction.**
- All K arms share mutation scales.
- Δlog H alone still falls with K: S 0.48→0.25, M 0.40→0.18.
- But "+0.005, α barely moves" and the "cancellation" story rest on η's fall.
- The 67% relief comes from the evolvable-K `live` arm only; it was never run in the grid cells. Say so.

**Checks that passed:**
- 130 seed tags map to 130 distinct seeds. The seed is CRC32 of the tag only, so arms that share a tag share the seed, block maps and founder positions; seeds differ between tags.
- Every headline run is one world per process. The bootstrap unit is the seed.
- No tag crosses CPU class (900 runs checked).
- All runs end at generation 46.0–46.17. None hit the step cap.
- K is constant at 0/1/2/4 in every grid log and is not in the mutation mask.
- Delay and window settings match each cell.
- The marker loci are never read.
- Sign convention: K0−K4 > 0 means dampening. The long-delay −0.044 means K4 ends higher than K0.

Caveats on pairing:
- Per-cell reliability noise and illness delays draw on the behaviour-coupled `g2` stream, so paired arms share block maps but not cell noise.
- All 60 seeds start from clones of one archived body. That is a generality limit, not pseudoreplication.

## 3. Overclaims and suggested wording

- **Title:** "A one-shot aversion term dampens the evolved rise of a learned illness-avoidance rate in an evolutionary simulation, at short and medium illness delays".
- **Line 24:** "…the net rise of α is lower at K = 4 than at K = 0 in every seed (rank correlation with K negative in 60/60)…".
- **Line 26:** "**Long delay.** α falls at every K. K = 4 ends slightly above K = 0 (K0 − K4 = −0.04 [−0.08, −0.004]), K = 1 and 2 fall most, and generations are about 5× shorter than at delay 1–3 (§6.4)."
- **Line 30:** "In the evolvable-K arm, two controls reduce η's fall: …28% … 67%. The latter was not tested in the fixed-K grid."
- **§4.3 heading:** "Scaling the learner's whole gain (graded and one-shot steps) is still favoured at K = 4".
- **§5, add first:** "Because the one-shot step is η·H·K-scaled and cost-free, the simplest account is that K raises the effective learning step, so less α is needed. Our data do not distinguish this from the blame-accuracy account."
- **§5, delay:** replace the long-delay bullet with the D1 confound.
- **Line 210:** "…holds here at delays 1–3 and 5–10 (not 12–20)…"; delete "across three delays".
- **Novelty (§7):** attenuation of the gradient is the "deceleration" case of Paenke et al.'s (2007) fitness-gain-gradient framework, so say "an instance of" rather than new. Hiding (Mayley) concerns selection on innate traits; here the shielded trait is itself a learning parameter (second order). State that difference instead of implying a test of Mayley's effect. The novelty claim on line 275 is plausible but rests on an unsystematic search; keep "we found no prior report".
- **2.24×:** it equals √(0.1²+0.05²)/0.05, the sd of log(η·H) per mutation relative to one marker. State that. It is approximate: it ignores mean-of-product effects and H drifting above 1. It does not affect the headline, but "55/60 above drift" at 5–10 (mean 0.394 vs null 0.285) is sensitive to it.

## 4. Citations (web-checked)

- Dunlap & Stephens 2014, *PNAS* 111(32):11750–11755: correct.
- Paenke, Sendhoff & Kawecki 2007, *Am Nat* 170(2):E47–E58: correct.
- Mayley 1996, *Evol Comput* 4(3):213–234: correct.
- Giannakakis et al. 2023, arXiv:2303.06734: exists, title correct.
- BadScientist, arXiv:2510.18003: exists. Add the authors (Jiang, Feng, Li, Niu, Alomair & Poovendran) and the venue (ACL 2026).
- Stephens 1991, Garcia & Koelling 1966, Hinton & Nowlan 1987 and Dunlap & Stephens 2009 match standard records (not web-checked).

## 5. Repro hygiene

Grep found no user paths, "amd-2", "amd-1", "intel-1", e-mails, tokens or host names (including inside binary files).
- "cpu3" appears only in the word "cpu3" (`tournament.py`).
- "@" appears only in Python decorators.
[line removed for publication: machine scheduling, an unrelated project, or an account name]
- `reproduce_numbers.py` and `make_figures.py` overwrite the shipped `numbers.json` and `figs/`. The README should say to run them on a copy.
- Unrelated scripts in `sim/` (`tournament.py`, `h2h_*`) are harmless.

## Top 5 fixes

1. Disclose and reframe the delay confound: steps per generation (153 → 32), map re-draws per generation, and debt escape. Retitle, and recast the long-delay row and §5 accordingly.
2. State the multiplicative, cost-free K term as the leading null explanation of the dampening.
3. Re-scope §4.3: the assay scales the whole learner, not the graded gain.
4. Correct the false or contradictory sentences: lines 24/122 "every seed", line 26 "vanishes", line 33 miss count, the WQ labels, and line 210 "three delays".
5. Make clear that the 67% mutation-scale relief comes from the evolvable-K arm only. Derive the 2.24 constant in §3, and position the work as an instance of Paenke et al. 2007.
