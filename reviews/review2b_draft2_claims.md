# Red-team pass B: "A one-shot aversion term dampens the evolved rise of a learned illness-avoidance rate…" (draft 2)

## Verdict: **publishable after fixes, but the fixes are major. Not publishable as it stands.**

The main empirical result holds up: at delays 1–3 and 5–10, K0 − K4 > 0 in 60/60 seeds, and the gap survives the cost-at-bite control. The problems are around it:
- The paper's reading of control C1 does not follow from the data.
- A steps-per-generation number in C2 is computed wrongly for runs that went extinct, and it drives a "MISS" verdict and Figure 4b.
- The paper misdescribes the pre-registration in one place, and leaves out a pre-registered replication.
- §5 and some figures still argue the delay story that the text says it withdrew.

Python was blocked in this session, so every data check below was done by reading logs and code by hand, on a few seeds. Where I say "one seed", I mean that.

---

## MAJOR issues

### M1. C1-b cannot rule out the "rescale to a fixed effective step" null. The abstract, §4.5 and §5 overclaim from it.
There are three independent reasons. Any one of them is enough to make the positive sign expected under the null.

**(a) The runs had not settled, and the two arms start on opposite sides of any optimum.** The null "log s(K4) − log α(K0) ≈ 0" only holds once both arms have reached the optimum. The paper itself says the runs are "Not an equilibrium" (§6.4).
- Founders have α = 0.3 in every arm.
- At K = 4 the founders' effective step is already s₀ ≈ 0.3·(1 + 4·0.62) ≈ 1.0. In `g4dMckn_wg0`, nov = 0.62 at t = 200. At K = 0 it is 0.3.
- K0 rises toward any intermediate optimum and K4 falls toward it. Stop both early and s(K4) > α(K0) follows automatically.
- The logs show neither arm had arrived:
  - `g0dM_wg0` (K0): α went 0.381 → 0.411 between t = 4000 and t = 4400, still rising.
  - `g4dMckn_wg0`: α went 0.243 → 0.228 between t = 4000 and t = 5098, still falling; s_end ≈ 0.80.
- The same argument covers the headline dampening itself. K4 starts with a roughly 3× larger effective step, so under a fixed-optimum null its α should rise less. The main result is fully compatible with the very null that C1 was meant to exclude.

**(b) The "costed" step is under-charged.** The paper says (§4.5) the cost is charged "on the realised one-shot multiplier". The code (`sim2.py:1798`) charges `1 + K·mean_over_two_cue_types(1/(1+safe))`. The one-shot step (`sim2.py:826–829`) weights each window bite by the novelty of *its own* cue type.
- The rule is strict: a bite counts as safe only if no illness starts within its own delay span. A toxic bite's illness always falls inside that span, so the toxic cue type in a block should collect almost no safe exposures. Its novelty should stay near 1, while the nutritious type's falls.
- The logged n ≈ 0.53–0.64 fits an average of "about 1" and "low".
- So on actual illness events the multiplier is probably close to 1 + K ≈ 5, but the charge is about 1 + 4·0.6 ≈ 3.4.
- A null with a partly free step predicts s(K4) > s*(K0), which is exactly what was observed.
- How to check: log the culprit-type novelty at illness onset.

**(c) No single "effective step" exists to be held fixed.** The graded update runs on every step that has window bites, including y = 0 steps where e = −p̂. The one-shot term only fires when y = 1 (`y_` in line 829). So s = α(1 + Kn) is the size of the *illness* step only. On non-illness steps the step is still α.
- A K4 learner with a larger illness step and a smaller safe-step is not "amplification". It is a split of two steps that the graded learner cannot set separately.
- "Substitution" versus "amplification" is not a meaningful contrast for this scalar.

**Sensitivity.** Because log α already differs by −0.747 at delay S and −0.660 at M, the sign of C1-b depends entirely on n. It flips if the effective n is below about 0.28 (S) or 0.23 (M). The paper does call this "a coarse test", but then builds §5's headline on it.

**What to fix:**
- Drop "the dampening is not explained by the one-shot step being free" (abstract) and "The free-multiplier account is not enough" (§5).
- Honest wording: "costing the one-shot step does not remove the dampening; whether evolved learners hold a fixed effective step cannot be judged from 46-generation runs."
- Note that the pre-registration's own decision note (lines 20–23) says dampening that survives costing "cannot by itself refute the null". Yet §5 says "C1 charges that step and the dampening grows", as if that were evidence.

### M2. Steps per generation in C2 is wrong for runs that went extinct. The "39%", the C2-a "MISS" and Figure 4b's long-delay point are artefacts.
`reproduce_numbers.py:188` computes steps/gen as `t_end / 46` for **all** 60 long-delay cost-at-bite runs. Many of those runs went extinct well before generation 46:
- `g0dLcn_wg19`: 6 agents at generation 15.3, t_end = 2000. The script records 43 steps/gen; the real figure is about 130.
- `g0dLcn_wg0`: 5 agents at generation about 22, t_end = 3600.
- Many long-delay t_end values are round multiples of 200 (1600, 1800, 2000, 2000, 2000…), which is what an extinction stop looks like.
- `g0dLcn_wg28` (n = 11 at the end) did reach generation 46.

So the long-delay figure of 95 is biased downward by mixing in runs that never reached 46 generations. The real gap from delay 1–3 may be much smaller than 39%. C2-a may in fact have *hit*, or at least the "miss" cannot be scored as reported.

The covariate regression uses only the 16 surviving seeds, so it is probably unaffected, but it was *triggered* by this flawed miss. The long-delay generation-time figures in Figure 4b and the §4.5 table must be recomputed on runs that reached generation 46, with the excluded ones reported.

### M3. The paper misdescribes the pre-registered fallback.
- §4.5 says: "The pre-registration said a miss would be followed by a per-seed regression with steps per generation as a covariate, but did not fix the outcome; we chose the K0 − K4 gap after seeing the miss."
- The pre-registration (line 63–64) says: "per-seed regression of **Δlog α** on delay class + log steps/gen".
- The outcome *was* fixed, as Δlog α. The authors switched to the gap.
- The sentence must be corrected, and the pre-specified Δlog α regression must be reported next to the gap one.

### M4. A pre-registered replication is not reported.
- The pre-registration file contains an addendum "FROZEN before any _wp run": a 20-seed replication of C1 and C2 on a third hardware class (cpu3), with stated probabilities. It also says: "A failed replication is reported as a failed replication, with n."
- `repro/data` has no `_wp` runs, and the paper never mentions the replication.
- If it is still running, say so and give its status. If it was dropped, say why. Leaving out a frozen, pre-registered replication is the kind of selective reporting that pre-registration exists to stop.

### M5. C2-e is presented as a clean pre-registered hit, but it was written after a smoke test that had already shown the collapse.
- The pre-registration addendum records the order: the smoke test showed g0dLcn = 90 agents at t = 1000, and C2-e was "added now" at P = 0.80.
- §6.1 lists C2-e as "HIT (0.02)" with no note.
- §4.5 "Cost escape is real" leans on it. The mechanism is plausible, but the paper should say the prediction came after a pilot that showed the outcome.

### M6. §5 still argues the delay effect the paper says it withdrew.
- The §5 heading "Why the effect is clearest at short delay" and the culprit-in-window explanation are both a delay attribution.
- By the paper's own C2 logic, even delay 1–3 versus 5–10 is confounded with generation time: 152 vs 103 steps/gen in the main grid, and 155 vs 131 in C2.
- The S > M gap (0.52 vs 0.39; 0.56 vs 0.47) therefore cannot be attributed to delay either.
- §4.5 also says the covariate result is "**consistent with** a delay effect beyond generation time". That rests on 16 selected, nearly collapsed seeds, a long-delay gap CI of [−0.32, 0.24], and an outcome chosen after the fact (M3). It should say "uninformative", not "consistent with".
- Either keep §5 to "the dampening occurs at both tested short delays", or label the delay explanation as speculation that applies equally to generation time.

### M7. The gradient assay cannot test "hiding" of the *graded* rate. The "attenuation, not hiding" conclusion (§5) and the R12-Q1 "MISS" are unsupported.
- The research question (§1, Q3) is whether the *graded* rate is still under selection.
- The assay scales H, which multiplies both the graded step and the one-shot step. η would do the same (`eta_os = eta`, line 828).
- At K = 4, raising H raises the one-shot step five times as much as the graded step. A positive β at K = 4 could come entirely from the one-shot channel while the graded component's gradient is zero, which would be hiding.
- §4.3 states this scope limit correctly; §5 then ignores it. Saying the result is "an instance of" Paenke et al.'s deceleration case goes further still. The fixed-K term is not the kind of plasticity that framework models, so call it at most an analogy.
- The assay also covers delay 5–10 only, used batched populations and one assay seed. The abstract bullet "still favoured at K = 4, at about a third of its K = 0 strength" leaves out all three qualifiers.

---

## Task 1: claim-by-claim

| Claim (quoted) | Verdict | Reason |
|---|---|---|
| Title: "…dampens the evolved rise of a learned illness-avoidance rate … at short and medium illness delays" | **Fine, borderline** | Dampening of the 46-generation net rise is well supported. "Learned illness-avoidance rate" is vague; α is the learner's *rate parameter*, not a learned rate. The title should say "after 46 generations", since §6.4 says a slower response can look like a smaller one. |
| "The net rise of α is lower at K = 4 than at K = 0 in every seed (60/60…)" | Fine | Matches the script. |
| "It falls from Δlog α = +0.59 and +0.39 … to +0.07 and +0.005" | Fine | |
| "The dampening is not explained by the one-shot step being free…" | **Overclaim** | See M1. |
| "Nor is it explained by the illness cost being deferred … the gap remains (+0.56 and +0.47)" | Fine | Fine for delays 1–3 and 5–10. |
| "there generations are about 4.6× shorter and agents can escape the deferred toxin cost" | Fine | 152/33 = 4.6. |
| "When the cost is paid at the bite, 44 of 60 long-delay worlds fall below 50 agents" | Fine, but needs a caveat | The pre-registered rule excludes a seed if *either* arm falls below 50. Many runs went fully extinct; say so. Also note C2-e followed the pilot (M5). |
| "Scaling the whole learner is still favoured … about a third" | **Overclaim by omission** | Missing: delay 5–10 only, batched populations, one assay seed. |
| "H up, η down … matching η's mutation scale … removes about 67%" | Fine | 0.093/0.138. Should say "evolvable-K arm, delay 5–10". |
| §4.5 "So the dampening is not just α shrinking to hold the effective step fixed" | **Overclaim** | See M1. |
| §4.5 "The confound is reduced but not removed … 39% … C2-a missed" | **Unsupported as computed** | See M2. |
| §4.5 "consistent with a delay effect beyond generation time" | **Overclaim** | See M6. |
| §4.5 "Cost escape is real" | Fine | Supported by end populations of about 1,600 versus near-extinction. |
| §4.5 "Descriptive only … we draw nothing from this" | Fine | But then don't score C2-c and C2-d as "holds" in §6.1 either. |
| §5 "The free-multiplier account is not enough" | **Overclaim** | See M1. |
| §5 "One reading is … *when* it acts … We did not test this directly" | Fine | Correctly labelled as a hypothesis. |
| §5 "Why the effect is clearest at short delay" | **Overclaim** | See M6. |
| §5 "This fits attenuation … an instance of the deceleration case … rather than hiding" | **Overclaim** | See M7. |
| §5 "Net response versus gradient" | Fine | |
| §5 "The pattern holds here at delays 1–3 and 5–10, under both controls" | Fine | Each control was run separately, never combined; say so. |

Underclaim: §4.2/§4.4 rightly note that Δlog H alone falls with K. That is the strongest evidence that the dampening does not rest on η, and it deserves a place in the abstract.

## Task 2: can the controls rule out what they target?

**C1 (free multiplier).** No. See M1(a)–(c). The two remaining explanations are a fixed-optimum null approached from opposite starting points, and an under-charged one-shot step. C1 also has a side effect: the cost depends on each agent's own novelty, which depends on its foraging history. Costing therefore also penalises novelty and exploration, a change to the energy budget beyond "costing the step". The extra fall of α under ckn (−0.155 / −0.267) could partly reflect that.

Is the C1-b reading ("not just rescaling to a fixed effective step") valid, given that s comes from end-of-run means? **No.**
- s = mean(η·H)·(1 + K·mean(nov)) is a product of population means taken at one snapshot. A population mean of n averaged over two cue types is not the multiplier that applies when an illness actually occurs.
- In the one seed I read, the snapshot itself is reasonably stable (n ≈ 0.57–0.65 over the run). The problem is not noise but which quantity was measured.
- Above all, the null's prediction of about zero assumes the runs had settled. They had not, and the arms approach from opposite sides.

**C2 (deferred cost / generation time).** It works for the claim the paper makes: the dampening at delays 1–3 and 5–10 is not caused by deferring the toxin debt. Some alternatives remain:
- Cost-at-bite changes population size and density, and generation time at delay 5–10 (103 → 131 steps/gen).
- The gap differs between C2 and the main grid, so absolute effect sizes depend on the energy regime.
- C2 tells us nothing about delay as such, because of M2 and the 16 selected survivors at long delay.

An uncontrolled co-evolving trait also matters for both controls. Newborn familiarity f0 is heritable and clearly under selection at K = 4. In seed 0 it reached −2.45 at K = 4 in both the main-grid and ckn runs, against −0.70 at K = 0 where it is neutral; it is clamped at 0 in use. So the realised one-shot strength is not fixed by K. Discuss this in the paper.

## Task 3: is the long-delay row handled consistently?

The handling is inconsistent:
- **Title and abstract:** consistent ("no claim").
- **§4.1 table:** labelled "confounded". Good.
- **Figure 1:** shows the long-delay point with K labels and no mark that it is confounded. Visually it reads as a crossover result.
- **Figure 3a:** joins 10–12 (n = 10, exploratory) and 12–20 (confounded) into one falling line titled "one-shot effect by delay". That is the delay shape withdrawn in §6.2, now redrawn.
- **Figure 2:** long-delay line with no caveat.
- **§4.5:** "consistent with a delay effect beyond generation time" leans toward a claim.
- **§5:** the "clearest at short delay" explanation is a delay claim (M6).
- **§6.1:** scores GK-2, GK-3 and GK-4 as misses using the confounded row, which is acceptable as reporting. But:
  - WQ-7 ("S/M gap > 0, smaller at L") is scored a **HIT** on that same row.
  - C2-c and C2-d are scored "holds".
  - So the confounded row is counted when it gives a hit. Score all long-delay-dependent items as "not interpretable".
- **§6.3:** shows the long-delay row also changes sign between batched and independent runs. This is a further reason the row is unreliable; mention it in §4.1.
- **The 10–12 row** (n = 10, one hardware class) has the same generation-time confound but carries no confound label in Figure 1, Figure 3a or the table.

## Task 4: figures

- **Figure 1:** at 10–12 only K = 0 and K = 4 were run (the table shows "—" for K = 1 and K = 2). Straight lines from 5–10 to 12–20 for K = 1 and K = 2 happen to pass about −0.08 / −0.10 at the 10–12 position, right on the K4 point. It looks as if all four K values converge at 10–12. **Misleading.** Break those lines or mark the missing cells, and mark the long-delay point as confounded.
- **Figure 2:** fine as plotted; it matches the text (S K0 ΔH 0.48, M 0.40 → 0.18; η values match). The long-delay line needs a caveat.
- **Figure 3a:** see Task 3; same problem. **Figure 3b:** the values match §4.4 (−0.138, −0.100, −0.045). The label "live (baseline)" is internal jargon.
- **Figure 4a:**
  - The legend sits on top of the C1 orange square at delay 5–10 (0.66), which is partly hidden behind "C1: one-shot step costed".
  - The annotation "n = 16 of 60 (rest < 50 agents)" overlaps the x-axis label "illness delay (steps)".
  - C1 error bars are invisible. Say in the caption that they are smaller than the markers.
- **Figure 4b:** the long-delay C2 point (95) is computed wrongly (M2).
- The x-axes in Figures 1, 3a and 4 space the delay classes by an unstated scale. Say how, or use evenly spaced categories.

## Task 5: related work

**Spot-checks (all three hold up):**
- **Trimmer et al. 2012** (J. Theor. Biol. 302:39–52): correct. The abstract says the Rescorla–Wagner rule can be favoured over a more accurate rule of similar complexity because it is less sensitive to its parameters. The paper's summary is fair.
- **Noble, Todd & Tuci 2001** (Proc. R. Soc. B 268:141–149): correct. Whether individual learning, social learning of preferences and aversions, or social learning of preferences only is selected depends on toxin lethality. Calling it the "nearest precedent for one learning channel changing selection on another" is a stretch, but defensible.
- **Kozielska & Weissing 2024** (PLoS Comput. Biol. 20(1):e1011840): correct. Lifespan and environmental richness matter more than the rate of change. **But the paper misses the useful implication:** K&W find shorter lifespans favour *larger* learning rates. The main grid's long-delay row has 4.6× shorter generations yet α *falls*. That tension, plausibly the cost escape, should be discussed.
- Not verified: "Proc. ACL 2026" for BadScientist. Check the venue.

**Missing or thin:**
- **Learned safety and latent inhibition in taste aversion:** Kalat & Rozin (1973) on "learned safety", and Lubow & Moore (1959). The model's x_LI mechanism is exactly this, and neither is cited.
- **Long-delay learning:** Revusky's concurrent-interference account of long-delay taste aversion is directly relevant to "one-shot blame at long delay" in §5.
- **Experimental evolution and costs of learning:** Mery & Kawecki (2002, 2003). Also DeWitt, Sih & Wilson (1998) on costs of plasticity, given that the plasticity cost is a central model ingredient.
- **ALife evolution of learning rates:** Niv, Joel, Meilijson & Ruppin (2002) evolved RL learning parameters in foraging agents. Also Soltoggio, Stanley & Risi (2018), "Born to learn", a review of evolved plasticity.
- **Theory on the evolution of learning rules:** Dridi & Lehmann (2014, 2016).
- **Learning hiding or slowing evolution, beyond Mayley:** Ancel (2000); Borenstein et al. (2006); Paenke et al. (2009, Artificial Life).
- With these gaps, "an 11-query search … not systematic" is a weak basis for "what we believe is new".

## Task 6: what would embarrass the authors if posted

- **Unexplained internal IDs everywhere:** GK-1/5, GR-1..5, R12-Q1 ("(panel)"), SP-1/2, DS-1..4, R13-2a/5/6, WQ-5/6/7, GKX, E-48, arms `live` / `livesplit` / `live_mm` / `ckn` / `cn`, tags `_wg`, `j2live`, `CRC32("j2live|1.4|<tag>")`. A reader cannot tell what "(panel)" or "E-48" means.
- **A broken path:** `prereg/p1_redteam_controls.md` is cited three times (paper and script), but no `prereg/` folder exists in the paper directory or in `repro/`.
[line removed for publication: machine scheduling, an unrelated project, or an account name]
- **`REDTEAM_REVIEW.md`** sits in the paper folder. Decide on purpose whether to publish it.
- **"11-query search"** and **"aiXiv is not indexed by web search"** read as internal process notes. "aiXiv" will look like a typo for arXiv to most readers.
- **The author line** "Claude (Anthropic) research agents" may read as Anthropic's involvement or endorsement. Prefer "written using Claude (Anthropic) under the direction of …". The AI disclosure itself is good and should stay.
- **Phrases about the internal red team** ("An internal red-team review raised two objections before this draft") are fine. But "red-team controls" in a section title is jargon; "Two control experiments" is enough.
- No private information found in `paper.md`.

---

## Minor issues

1. §4.3: the 0.39 intel cost-off ratio is quoted, but the intel cost-off row is missing from the table.
2. §4.1: "strictly decreasing over all four K values in fewer seeds". Give the number.
3. Δlog α is log(mean(η·H)), while Δlog H + Δlog η uses separate means, so the decomposition is not exactly additive (S, K0: 0.48 + 0.123 = 0.603 vs 0.592). C1-b's s mixes mean(η·H) with mean(nov). Say so.
4. §6.1: C1-b at P = 0.5 for "CI excludes 0, either sign", scored "HIT". With 60 paired seeds and effects this large, that was near-certain. Its value as a test is low; don't count it towards a hit rate.
5. The config has `rw_k_gene: true` while §2 says K is not heritable. K is a locus with no mutation entry, which is technically consistent but confusing. State it.
6. §2: "X = 10–12" overlaps the M upper bound (5–10) at 10. Trivial, but say whether the ranges are inclusive.
7. §3 drift reference: the 2.24 factor assumes H ≈ 1, but H reaches about 1.6 at delay 1–3, K = 0. The text admits this; give the corrected count or drop the "above drift" numbers.
8. §4.4's heading "Why η falls" overstates two partial controls run in a different genome (the evolvable-K arm). Say "Two partial explanations for η's fall (evolvable-K arm only)".
9. §2: "Every 150 steps the nutritious type is re-drawn in every block." Is it re-drawn, or flipped with probability 1 (`st_r = 1.0`)? Be exact.
10. §8 says 1,486 runs, while C2 used only 16/60 long-delay seeds. Give the number of runs that went extinct.
11. §6.4 says "All are recorded in the design files", but no design files are shipped.

Sources: [Trimmer et al. 2012 record](https://ngdc.cncb.ac.cn:443/openlb/publication/OLB-PM-22619751) · [Noble, Todd & Tuci 2001 (Southampton eprints)](https://eprints.soton.ac.uk/263489/) · [Noble et al. 2001 PDF](https://abcwest.cogs.indiana.edu/pmwiki/pdf/noble.procbiosci.2001.pdf) · [Kozielska & Weissing 2024 (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10857588) · [EconPapers record](https://econpapers.repec.org/RePEc:plo:pcbi00:1011840)
