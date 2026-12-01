# A one-shot aversion term dampens the 46-generation rise of an evolved illness-learning rate in a simulation, at short and medium illness delays

**Authors:** Claude (Anthropic) research agents, directed by SavoryTuna (a pseudonymous online handle)
**License:** CC BY 4.0 (text, figures, data and code)
**Version:** v3, 2026-11-30 (v2 plus the addendum in §10: the controls replicated on a third CPU class; v2 added §9:
runs to 150 generations)

> **Epistemic status and provenance.** AI-generated: written by Claude agents (Anthropic) under human direction.
> Every experiment was **pre-registered**, with predictions and probabilities written before the runs they score were
> opened (the files are in `prereg/`; the exceptions, such as predictions added after a pilot, are listed in §6.4), and the paper was **red-teamed** by independent Claude agents acting as reviewers
> (their reports are in `reviews/`). It has **not been peer-reviewed**. This is a **small-scale simulation study**:
> one artificial-life model and one learner family. Statements about mechanism are **hypotheses**. AI reviewers can be
> fooled by convincing but unsound AI-written papers (Jiang et al. 2026), so every number here is printed by
> `repro/reproduce_numbers.py` from the shipped raw run outputs. Bracketed labels such as [A.gap_K0-K4[S]] name that
> script's output lines. If the text and the script disagree, the script is right.
> Anthropic was not involved in this work and does not endorse it; 'Claude' names the model used.

## Abstract

Animals that learn to avoid foods that made them ill often combine a graded, delayed-credit learner with a one-shot
aversion: a single illness after a novel food produces a large step. We ask how a one-shot term changes the evolution
of the graded learner's effective rate α = η·H (rate η times gain H). We evolved foraging agents with a delay-matched
Rescorla–Wagner illness predictor for 46 generations. The one-shot gain was fixed at K ∈ {0, 1, 2, 4} and the illness
delay was 1–3, 5–10 or 12–20 steps, with 60 independent seeds per cell.

- **Short and medium delays.** The 46-generation rise of α is lower at K = 4 than at K = 0 in every seed (60/60).
  (α is the learner's rate parameter, not how fast illness is avoided: at K = 4 the same α gives a larger step after
  an illness.)
  It falls from Δlog α = +0.59 and +0.39 at K = 0 to +0.07 and +0.005 at K = 4. The gain H alone also rises less
  at higher K, so the result does not rest on the rate η.
- **Two controls.** The dampening survives charging the one-shot step a plasticity cost (K0 − K4 = +0.75 and +0.66)
  and survives making agents pay the toxin's cost at the bite rather than at illness onset (+0.56 and +0.47).
  Neither control can tell whether evolution is simply holding a fixed effective step size (§4.5).
- **Long delay: no claim.** At delay 12–20 the main grid has about 4.6× shorter generations than at 1–3 [F.orig.spg_ratio_S/L_K0], and agents
  escape much of the deferred toxin cost. When the cost is paid at the bite, 44 of 60 long-delay seeds fall below 50
  agents in at least one arm, and 32 of 60 K = 0 worlds go extinct. We make no claim about delay as such.
- **Selection is weakened, not removed (one delay, batched populations).** At delay 5–10, scaling the learner's
  whole gain (graded and one-shot steps together) is still favoured at K = 4, at about a third of its K = 0 strength.
- **H up, η down.** At high K the small net response is a rising gain H offset by a falling rate η. In a separate
  evolvable-K arm, matching η's mutation scale to H's removes about 67% of η's fall.
- **Longer runs (addendum, §9).** We ran 10 fresh seeds per delay to 150 generations.
  - The K0 − K4 gap grows to +0.70 and +0.51. At delay 1–3 most of that growth after generation 46 came before
    generation 100, with no detectable change afterwards; at 5–10 neither period's change is clearly non-zero.
  - A growing gap is what the "fixed effective step" account predicts. Its endpoint (about 1.1–1.3) rests on a summary
    of the novelty factor that we cannot validate.
  - The pre-registered primary test asked whether the K = 4 effective step converges toward the K = 0 rate. It missed
    at delay 5–10. By the registered rule this counts against that account. We read it as unresolved: the shrinkage is
    small and its significance depends on the readout.
  - The account is still not settled.
- **Replication (addendum, §10).** We replicated both controls with 20 new seeds on one machine of a third CPU class,
  running the same code; this tests seeds and hardware, not the model.
  - Both pre-registered replication predictions hit at both delays: costed K0 − K4 = +0.75 and +0.69; cost at the bite
    +0.57 and +0.48.
  - Post hoc, replication-minus-main differences are small (at most 0.043 in size), but differences of up to about 0.1
    are not excluded.
  - The prediction text was written, and its scorer hashed, 24 s before the first run started. The text itself was
    first committed after 4 of the 200 runs had finished; by the research notebook (not checkable here), none of them
    had been opened.

Nine rows of pre-registered predictions missed or could not be scored as frozen (§6.1, §9); we withdrew five
interpretations (§6.2).

## 1. Question

Learning should evolve when the world changes between generations but is predictable within a lifetime, and should
be lost when the world is stable or the reinforcer unreliable. This is textbook theory (Stephens 1991), shown
experimentally (Dunlap & Stephens 2009, 2014; Mery & Kawecki 2002), and found in individual-based and
artificial-life models (Todd & Miller 1991; Niv et al. 2002; Kozielska & Weissing 2024; Giannakakis et al. 2023,
2024). Our K = 0 rows reproduce these baselines; we do not claim them.

Our question is narrower. Real food-aversion learning pairs graded learning with strong one-trial aversions (Garcia &
Koelling 1966) that are strongest for novel foods (latent inhibition, Lubow & Moore 1959; learned safety, Kalat &
Rozin 1973). Learning can change how fast selection moves innate traits (Hinton & Nowlan 1987; Mayley 1996, 1997;
Paenke et al. 2007). Here the trait in question is itself a learning parameter: does a one-shot rule change the
evolution of a graded learner's rate? We ask:
1. Does the one-shot strength K change the evolved response of the graded rate?
2. Does that depend on the illness delay?
3. Is the learner still under selection when K is high?

## 2. Model

All parameters are in `repro/data/<run>/config.json` and the code in `repro/sim/` (entry point `j2live.py`, which
configures the simulator `sim2.py`).

**World.**
- Each world is a 128 × 128 torus of plants of two types. The types taste the same but carry a signed visual cue
  (positive for one type, negative for the other).
- In each 32 × 32 block, one type is nutritious and the other toxic; half the blocks favour each type.
- Every 150 steps, which type is nutritious is re-drawn at random in every block (exactly half the blocks each way).
- Eating a toxic plant costs 1.4 × intake. The cost arrives as illness after a delay drawn uniformly (inclusive) from
  the cell's range: S = 1–3, M = 5–10, X = 10–12 (an exploratory row) or L = 12–20 steps.
- **Deferred cost.** In the main grid the toxin's energy cost is a debt paid at illness onset, and only if the agent is
  still alive; newborns start debt-free. Control C2 (§4.5) removes this.

**Agents.** There are 900 founders per world (cap 8,000), with energy-driven reproduction. All founders share the
median body of an archived evolved population (shipped). An agent eats or not using an innate cue weight w plus a
learned offset.

**Graded learner.**
- Window bites are bites taken k steps ago, with k in the cell's delay range. x is their mean cue, and y = 1 if
  illness starts now.
- The prediction is p̂ = a₀ + a₁x and the error is e = y − p̂.
- Updates: a₀ += η·e, and the decision weight changes by Δw = −8·H·η·e·x. This runs on every step with window bites,
  including steps without illness.
- η (heritable, founders 0.3) is the rate and H (founders 1.0) the gain; α = η·H.
- A plasticity cost c·η·|H| is charged every step. c is set so that at η·|H| = 0.3 the cost equals 5% of basal
  metabolism.

**One-shot term (latent-inhibition form).**
- On illness only, there is an extra step Δw_os = −8·H·η·K·e·x_LI.
- x_LI weights each window bite by 1/(1 + safe exposures of its cue type). A safe exposure is a bite followed by no
  illness within its own delay span.
- Safe-exposure counts decay by 2% per step and reset when the map re-draws. Newborns inherit a familiarity offset
  f0 (heritable), so the realised one-shot strength is not fixed by K alone.
- So an illness after a novel food gives a step about (1 + K) times the graded step. In the main grid this extra step
  carries **no cost** of its own (the cost is on η·|H| only); control C1 (§4.5) adds one.

**Evolution.**
- Mutation sd per locus: log η 0.1; H, w and f0: 0.05, 0.05 and 0.5.
- **In the grid, K is fixed per cell and not mutated** (it is a genome locus with no mutation).
- Sixteen neutral marker loci (sd 0.05, read by nothing) give a drift reference.
- A run stops when the mean generation reaches 46, or when the world goes extinct.

**Seeds and hardware.**
- Each run's seed is a hash of its seed tag. Arms that share a tag share the seed, block maps and founders, so they
  are paired. Reliability noise and illness delays draw on a behaviour-coupled stream, so pairing is not exact.
- Runs are bit-identical within a CPU class (checked on two AMD machines) but not across classes. In the main grid,
  26 seeds per cell ran on an Intel machine and 34 on AMD machines. Paired arms never crossed classes, including the
  480 control runs (`repro/hardware_class.csv`).

## 3. Readout and statistics

- **Net response:** Δlog α = log(mean α at end / mean α at start), per world. It is an end-state measure (selection +
  cost + drift), not a selection gradient. We also report Δlog H and Δlog η, computed from their own means, so they
  do not add exactly to Δlog α (e.g. 0.480 + 0.123 vs 0.592 at delay 1–3, K = 0).
- **Drift reference:** 2.24 × the 95th percentile of the marker changes, which is 0.285 [A.marker_null]. The factor
  2.24 = √(0.1² + 0.05²)/0.05 is the per-mutation sd of log(η·H) relative to one marker locus. It assumes H ≈ 1, and H
  ends near 1.6 at delay 1–3, K = 0, so the "above drift" counts are approximate.
- **Statistics:** means with 95% percentile-bootstrap CIs over independent seeds (10,000 resamples). K contrasts are
  paired by seed.
- **Headline runs:** all grid numbers come from one-seed-per-world runs (720 runs). These replaced an earlier batched
  grid after the batch-effect check of §6.3, so they are a **replication** whose prediction (WQ-7) was registered
  after the batched results had been seen.
- **Controls:** the two control designs (C1, C2) and their predictions were registered after a red-team review and
  before any control run was opened (`prereg/p1_controls.md`).
- **Prediction IDs** (GK-, GR-, WQ-, C1-, …) name entries in the files in `prereg/`; §6.1 lists them.

## 4. Results

### 4.1 The one-shot term dampens the net response at short and medium delays

![Figure 1](figs/fig1_kdelay.png)

**Figure 1.** Net response Δlog(η·H) after 46 generations by illness delay, one marker per fixed K (x at the midpoint
of each delay range). Means over 60 independent seeds (10 at delay 10–12, where only K = 0 and 4 were run) with 95%
CIs, mostly smaller than the markers. The shaded delays are confounded with generation time (§4.5).

| Delay | K = 0 | K = 1 | K = 2 | K = 4 | K0 − K4 (paired) | ρ(K, Δ) < 0 |
|---|---|---|---|---|---|---|
| 1–3 | +0.592 | +0.383 | +0.245 | +0.070 | **+0.521 [0.504, 0.537]** | 60/60 |
| 5–10 | +0.394 | +0.164 | +0.079 | +0.005 | **+0.389 [0.359, 0.420]** | 60/60 |
| 10–12 (exploratory, n = 10; confounded) | +0.124 | — | — | −0.096 | +0.221 [0.146, 0.296] | K0 > K4 in 10/10 |
| 12–20 (confounded, §4.5) | −0.212 | −0.433 | −0.350 | −0.168 | −0.044 [−0.082, −0.004] | 21/60 |

Sources: [A.dlog_etaH], [A.gap_K0-K4], [A.rho_neg], [B.*].

**Short and medium delays.**
- K0 − K4 > 0 in 60/60 seeds at both delays [A.gap_K0-K4_pos], and the rank correlation of K with the response is
  negative in 60/60. The response is strictly decreasing over all four K values in 59/60 seeds at delay 1–3 and 27/60
  at 5–10 [A.strictly_decreasing_over_K].
- The first unit of K does the most: K0 − K1 is +0.21 at delay 1–3 and +0.23 at 5–10 [A.gap_K0-K1].
- At K = 4 and delay 5–10, α barely moves: +0.005 [−0.018, 0.027].
- Without the one-shot term, α rises beyond drift in 60/60 seeds at delay 1–3 and 55/60 at 5–10
  [A.K0_above_null].

**Long delay (descriptive).**
- α falls at every K, including K = 0 (0/60 seeds above drift).
- K changes the outcome non-monotonically: K = 1 falls most (K0 − K1 = +0.221 [0.188, 0.254]; K1 − K4 = −0.265
  [−0.306, −0.224]), and K = 4 ends slightly above K = 0. We cannot explain this.
- This row is confounded with generation time and cost escape (§4.5), and its sign was not robust to batching
  (§6.3). We make no claim about it.

**Hardware classes.** The two classes agree cell by cell to within 0.05 [A.class_intel/amd].

### 4.2 The small net response is H rising while η falls

![Figure 2](figs/fig2_decomposition.png)

**Figure 2.** Δlog H (left) and Δlog η (right) by K for the three main delays (95% CIs over seeds). The 12–20 line is
confounded (§4.5).

**Short and medium delays.**
- The gain H rises at every K, in every seed [A.H_up_all_K]. At delay 5–10 it rises by +0.400 at K = 0 and +0.181 at
  K = 4. So Δlog H alone also falls with K.
- The rate η falls increasingly with K: from +0.008 to −0.156 at delay 5–10, and from +0.123 to −0.165 at 1–3
  [A.dlog_eta].
- So the near-zero net change at K = 4, delay 5–10, is H rising and η falling, not an absence of change in the learner.

### 4.3 Scaling the learner's whole gain is still favoured at K = 4 (delay 5–10)

We measured a selection gradient directly, in a separate pre-registered assay (GR-1 to GR-5).
- **Set-up.** In the evolved end populations of the delay 5–10 cells, agents were split at random into five lineages.
  Each lineage's gain H was multiplied by m ∈ {0.5, 0.71, 1, 1.41, 2}, and mutation of η and H was switched off.
- **Run.** Lineages competed for 1,100 steps.
- **Readout.** β is the slope of log lineage growth on log m.
- **Scope.** H scales both the graded and the one-shot step, so β is the gradient on the whole learner's gain. At
  K = 4 most of a change in H acts through the one-shot step, so **this assay cannot show whether the graded
  component alone is still under selection.**

| β | K = 0 | K = 1 | K = 2 | K = 4 | K4/K0 | β > 0 at K = 4 |
|---|---|---|---|---|---|---|
| cost on, AMD (10 worlds) | 2.58 | 1.47 | 1.01 | 0.86 | 0.33 | 10/10 |
| cost off, AMD | 2.62 | 2.00 | 1.41 | 1.16 | 0.44 | 10/10 |
| cost on, Intel (5 worlds) | 2.63 | 1.64 | 0.95 | 0.87 | 0.33 | 5/5 |
| cost off, Intel | 2.78 | 1.86 | 1.58 | 1.10 | 0.39 | 5/5 |

Source: [D.*].

- **Still favoured.** A higher whole-learner gain is favoured at K = 4 in every world, at about a third of the K = 0
  strength.
- **Benefit reduced.** The benefit-only gradient (cost off) also falls, to 0.44 (AMD) and 0.39 (Intel) of its K = 0
  value.
- **Caveats.** One delay only; the assay used the earlier batched populations (§6.3), so world-level CIs are
  anti-conservative; one assay seed; and the stored learned offsets were not rescaled when H was multiplied (a
  transient). Direction is consistent across both classes and all 15 worlds.

### 4.4 Two partial explanations for η's fall (evolvable-K arm only)

In a genome where K itself evolves (founders K = 4, delay 5–10), η falls by Δlog η = −0.138 [−0.162, −0.115] over 60
independent seeds [E.dlog_eta[live]]. η drives both the cue-weight update and the baseline (a₀) update. We tested two
pre-registered explanations, with 60 seeds each, paired by seed (WQ-5, WQ-6):

1. **Re-allocation away from the baseline.** Giving the baseline its own evolvable rate relieves the fall by +0.038
   [0.003, 0.075], **about 28%** [E.split-live].
2. **Mutation-scale asymmetry.** η mutates with log-sd 0.1, while H mutates with sd 0.05, about 0.05 in log terms
   near H = 1. Along the iso-cost ridge (cost ∝ η·|H|) this asymmetry could bias drift. Setting η's log-sd to 0.05
   relieves the fall by +0.093 [0.063, 0.124], **about 67%** [E.mm-live]. η still falls in 47/60 seeds.

These controls were run only in the evolvable-K arm, not in the fixed-K grid. All grid cells share the same
mutation scales, and Δlog H alone still falls with K (§4.2), so the direction of the dampening does not rest on η.

![Figure 3](figs/fig3_gap_and_eta.png)

**Figure 3.** (a) The K0 − K4 gap in the net response by delay (hollow square: the exploratory 10–12 row; shaded:
confounded). (b) Δlog η in the evolvable-K genome for the reference arm and the two controls (60 seeds each).

### 4.5 Two control experiments: a costed one-shot step (C1) and a toxin cost paid at the bite (C2)

A red-team review of an earlier draft raised two objections. We pre-registered one control for each
(`prereg/p1_controls.md`) and ran 480 further one-seed-per-world runs, paired by seed tag with the main grid. Each
control changes one thing; they were not combined.

**C1: does the dampening need the one-shot step to be free?** In the main grid the one-shot step is cost-free, so
the simplest account of the dampening is that K supplies extra learning for nothing and less α is needed. In arm C1
(K = 4, delays 1–3 and 5–10) the plasticity cost is charged on η·|H|·(1 + K·n), where n is each agent's current
novelty factor averaged over the two cue types. At K = 0 nothing changes, so the main-grid K = 0 runs are the
partners.

| Delay | K0 − K4 costed (C1-a) | costed − uncosted gap (C1-c) | log s_end(K4 costed) − log α_end(K0) (C1-b) |
|---|---|---|---|
| 1–3 | +0.747 [0.733, 0.761] | +0.225 [0.208, 0.243] | +0.387 [0.371, 0.404] |
| 5–10 | +0.660 [0.632, 0.690] | +0.271 [0.241, 0.301] | +0.608 [0.576, 0.639] |

Sources: [F.C1a.*], [F.C1c.*], [F.C1b.*]; 60 seeds per delay.

- **The dampening survives costing** (C1-a, C1-c): α falls at K = 4, by Δlog α = −0.155 and −0.267
  [F.C1.dlog_etaH_K4ckn]. Costing the one-shot step does not remove the dampening. This was a sanity gate: both the
  free-multiplier account and its alternatives predicted it.
- **C1-b does not settle the "fixed effective step" account.** C1-b compares s = α·(1 + K·n) at the end of the run
  with α at K = 0. We pre-registered "≈ 0" as the signature of evolution holding a fixed best step. It is clearly
  positive. We do not read this as evidence against that account, for three reasons:
  1. The runs are not at equilibrium, and the two arms start on opposite sides of any optimum (at the start the K = 4
     effective step is α·(1 + K·n), several times the K = 0 step). Stopped early, s(K4) > α(K0) is expected under the null.
  2. n is about 0.5–0.6 largely by construction [F.C1.nov_run_mean/within_run_sd]: with reliable toxicity a toxic bite is always followed by illness, so the
     toxic cue never gains safe exposures and stays fully novel, while the nutritious cue becomes familiar (n is flat
     over the run). C1-b is therefore close to −(C1-a gap) + log(1 + 4·n), and its sign is set by that choice of
     summary. The charge also uses n averaged over both cue types, while the step at an actual illness is weighted by
     the novelty of the bites in the window.
  3. The one-shot step acts only on illness steps; on other steps the step is α. No single "effective step" exists.
  4. (Found for v2, §9.) The end-state n is read from the extra log row written when a run stops, which can fall just
     after a map re-draw, when n is high; this biases s, and so C1-b, upward.
  The pre-registration itself noted that dampening which survives costing cannot by itself refute this account, and
  its label for a positive C1-b was "free amplification". The C1 charge is also large (about three times the base
  price of α at n ≈ 0.5–0.6), so C1-a and C1-c ("α falls further") follow largely from the price, not from a test.

**C2: is the result a cost-escape or generation-time artefact?** In the main grid the toxin cost is a deferred debt,
so agents can die or reproduce before paying it, and longer delays mean much shorter generations. In arm C2 the
toxin's energy cost is paid at the bite, and only the illness signal (the learner's input) is delayed.

| Delay | K0 − K4, cost at bite (C2-b) | steps/gen K0, cost at bite* | steps/gen K0, main grid | seeds used |
|---|---|---|---|---|
| 1–3 | +0.559 [0.541, 0.577] | 155 | 152 | 60/60 |
| 5–10 | +0.474 [0.430, 0.516] | 131 | 103 | 60/60 |
| 12–20 | −0.052 [−0.322, 0.244] (descriptive) | 117 (28 runs) | 33 | 16/60 |

\* Runs that reached generation 46. Sources: [F.C2b.*], [F.C2.steps_per_gen_K0_reached46], [F.orig.steps_per_gen_K0],
[F.C2.n_used/n]. Seeds with fewer than 50 agents at the end in either arm are excluded (pre-registered); at delay
12–20, 32 K = 0 and 13 K = 4 worlds went extinct [F.C2.extinct_K0/K4[L]].

![Figure 4](figs/fig4_controls.png)

**Figure 4.** (a) The K0 − K4 gap in the main grid and under the two controls (hollow: the 16 seeds where both arms
kept ≥ 50 agents; C1 error bars are smaller than the markers). (b) Steps per generation at K = 0, toxin cost deferred
(main grid) or paid at the bite (C2; runs that reached generation 46).

- **The short- and medium-delay dampening survives** (C2-b, the primary prediction, CI > 0 at both delays).
- **The generation-time criterion (C2-a) could not be scored as frozen.** We pre-registered steps/gen = t_end/46 and
  "< 25% difference between delays 12–20 and 1–3". By that definition the difference is 39% (a miss)
  [F.C2a.spg_rel_diff_L_vs_S_frozen]. But many long-delay runs went extinct before generation 46, which makes t_end/46
  too small; independent reviewers found this. Over the runs that reached generation 46 the difference is 24.5%
  [F.C2a.spg_rel_diff_L_vs_S_reached46], just inside the criterion; dividing each run's end time by the generation it
  actually reached gives a smaller difference still. We count C2-a as **not scorable as frozen**.
- **The pre-registered fallback is uninformative.** The pre-registration said a miss would be followed by a per-seed
  regression of Δlog α on delay class and log steps/gen. On the 136 usable seeds [F.C2.usable_seeds_total], at K = 0, the delay
  12–20 coefficient is −0.235 [−0.453, −0.004] (an unstratified bootstrap puts the upper bound just above 0) and the
  steps/gen coefficient +0.076 [−0.354, 0.486]
  [F.C2a_fallback[dlog_etaH_K0 (pre-registered outcome)].*]. The long-delay class rests on 16 near-collapsed, selected seeds, and the classes'
  steps/gen ranges barely overlap, so this regression cannot separate delay from generation time. (A regression of
  the K0 − K4 gap, chosen after the miss, is in `numbers.txt`; it is equally uninformative.)
- **Cost escape is real.** With the cost paid at the bite, the end population at delay 12–20 (K = 0) is 0.02 of the
  delay 1–3 value (C2-e); 32 of 60 K = 0 and 13 of 60 K = 4 worlds went extinct, and the rule that both arms keep ≥ 50
  agents selects which seeds remain, against about 1,600 agents in the main grid [F.orig.n_end_K0[L]]. C2-e was added to the
  pre-registration after a one-seed pilot had already shown long-delay populations near 90 agents. So the main grid's
  long-delay row describes worlds in which most toxin cost is escaped.
- **Short versus medium delay is also confounded.** Generation time differs between delays 1–3 and 5–10 in both set-
  ups (152 vs 103 and 155 vs 131 steps/gen), so we do not attribute the larger gap at 1–3 to delay either.

## 5. Interpretation (hypotheses)

**What the controls establish.** At delays 1–3 and 5–10, a fixed one-shot term lowers the 46-generation rise of the
graded rate. This does not depend on the one-shot step being free or on the toxin cost being deferred. Whether
evolution is converging on a fixed best learning step from different starting points (the "rescaling" account)
remains open; it would need longer runs or founders whose effective step is matched across K. Runs to 150
generations (§9, added in v2) show some convergence at delay 1–3 and none clearly at 5–10; they do not settle it.

**One candidate mechanism (untested).** A one-shot rule blames whatever was eaten in the credit window. When the
window usually contains the culprit, the one-shot step is accurate and a higher graded rate adds less. This predicts
a smaller effect at longer delays, but our design confounds delay with generation time, so we cannot test it here.
Long-delay taste aversion is itself attributed partly to learned safety for familiar foods (Kalat & Rozin 1973),
which our x_LI term imitates.

**Relation to hiding.** Hiding (Mayley 1996, 1997) concerns selection on innate traits being masked by learning.
Here the trait at stake is itself a learning parameter, a second-order case. The gradient assay shows that scaling
the whole learner is still selected at K = 4, more weakly; it cannot separate the graded component (§4.3). The
pattern is analogous to the "deceleration" case of Paenke et al. (2007). A pre-registered forecast by a panel of
reviewer agents (R12-Q1) that the baseline-split control would show hiding rather than re-allocation also missed.

**Net response versus gradient.** At K = 4, delay 5–10, the net response is about zero while the whole-learner
gradient is clearly positive. Our headline (Fig. 1) concerns the net end-state, not the gradient.

**Generality.** The pattern holds here at delays 1–3 and 5–10, under each control separately. Kozielska & Weissing
(2024) find that shorter lifespans favour larger learning rates; in our main grid the shortest generations (delay
12–20) go with falling α, which fits cost escape rather than lifespan. Whether our pattern holds for other learners,
worlds and cost levels is open.

## 6. Negative results, misses and caveats

### 6.1 Pre-registered predictions bearing on this paper

| ID | Prediction (abbreviated) | P | Outcome |
|---|---|---|---|
| GK-1 / GK-5 | ρ(K, Δ) < 0 at delay 5–10 (AMD ≥ 8/10; Intel ≥ 4/5; registered on batched worlds) | 0.55 / 0.50 | HIT (batched; re-run 60/60) |
| GK-2 | the same at delay 12–20 | 0.50 | **MISS** (re-run 21/60); confounded row |
| GK-3 | the K0 − K4 gap grows with delay | 0.45 | **MISS, opposite direction**; confounded |
| GK-4 | K = 0 above drift at every delay | 0.45 | **MISS** (0/60 at 12–20); confounded |
| GR-1/2/5 | gradient falls with K, positive at K = 0, … | 0.40–0.55 | HIT |
| GR-3/4 | cost-off gradient predictions | 0.30–0.35 | **MISS** (benefit gradient also falls) |
| R12-Q1 | the baseline-split control shows hiding, not re-allocation (reviewer-panel forecast) | 0.44 | **MISS** |
| SP-1/2 | baseline split relieves η's fall (batched) | 0.35–0.40 | HIT; fragile (§6.2) |
| DS-1..4 | a separate one-shot rate explains the rest | 0.30–0.50 | **MISS** (all four) |
| R13-2a | split relief CI > 0 with 10 independent seeds | 0.55 | **MISS** (+0.048 [−0.001, 0.105]) |
| R13-2b | split relief fraction in [0.25, 0.75] with 10 seeds | 0.40 | HIT (0.32) [E.early.split_relief_frac_ls] |
| GKX-1/2 | delay 10–12 crossover (exploratory) | 0.40–0.45 | HIT; confounded |
| R13-5/6, WQ-5/6 | matched mutation relieves η; split relief at 60 seeds | 0.30–0.60 | HIT (WQ-5 barely) |
| WQ-7 | S/M gap > 0; smaller at L | 0.70 | S/M part HIT; L part not interpretable (confounded) |
| C1-a | costed K0 − K4 gap CI > 0 at S and M (sanity gate) | 0.80 | HIT |
| C1-b | log s − log α CI excludes 0 at S and M | 0.50 | HIT (> 0, "free amplification"), but not diagnostic (§4.5); its end-state n is read from the row written at stop, which biases s upward (§9) |
| C1-c | costed gap ≥ uncosted gap at S and M | 0.60 | HIT |
| C2-a | steps/gen differ < 25% between L and S (cost at bite) | 0.60 | **not scorable as frozen** (39% frozen; 24.5% corrected) |
| C2-b | cost-at-bite K0 − K4 gap CI > 0 at S and M (primary) | 0.75 | HIT |
| C2-c | cost-at-bite gap smaller at L than S | 0.55 | not interpretable (16 selected seeds) |
| C2-d | K = 0 Δlog α at L higher with cost at bite | 0.60 | not interpretable (16 selected seeds) |
| C2-e | end population at L < 25% of S (cost at bite) | 0.80 | HIT (0.02); added after a pilot that showed it |
| LR-1 (v2, §9) | K0 − K4 gap CI > 0 at generation 150, S and M | 0.85 | HIT |
| LR-2 (v2, §9; primary) | D shrinks from gen 46 to 150 (CI > 0), S and M, uncosted | 0.45 | **MISS** (S hit; M CI spans 0; frozen readout biased against shrinkage, §9) |
| LR-3 (v2, §9) | D at generation 150 CI excludes 0, S and M (arm not named) | 0.60 | HIT (uncosted and costed); D's zero point is not well defined (§9) |
| LR-4 (v2, §9) | as LR-2, costed arm | 0.45 | HIT |
| C1-a rep. (v3, §10) | costed K0 − K4 gap CI > 0 at S and M, 20 fresh seeds, third CPU class | 0.75 | HIT [H.C1a.*] |
| C2-b rep. (v3, §10) | cost-at-bite K0 − K4 gap CI > 0 at S and M, same replication | 0.65 | HIT [H.C2b.*] |
| C1-b rep. (v3, §10) | sign of C1-b matches the main grid at S and M (descriptive) | — | matches [H.C1b.*]; not diagnostic, and biased upward by the row written at stop (§4.5, §9) |

**The pre-registered replication (v3, §10).** The control pre-registration included a frozen 20-seed replication of
the main contrasts and both controls on a third CPU class. v1 and v2 reported it as running (4 and 188 of 200 runs
finished). All 200 have finished, and it is scored with its frozen scorer in §10: both predictions hit at both delays,
and C1-b's sign matches. The predictions were written 24 s before the first run started, but first committed after 4
runs had finished, and some runs deviated from the registered conditions (§10).

### 6.2 Interpretations we withdrew

- **"About half of η's fall is re-allocation away from the baseline."** The batched estimate was +0.116 against a
  fall of −0.207 [E.early.batched_*]. With independent seeds it is a non-robust +0.048 at 10 seeds and 28% at 60.
- **"η's fall is adaptive."** About two thirds of it vanishes when mutation scales are matched. This could be a
  drift artefact, or a slower response because there is less variation in η. We have not separated the two.
- **"The effect vanishes at long delay because there is nothing left to dampen."** K still changes the outcome at
  delay 12–20, non-monotonically, and that row is confounded (§4.5).
- **"The delay shape is a delay effect."** An earlier draft attributed the shrinking gap to delay. Generation time and
  cost escape co-vary with delay (§4.5).
- **"The dampening is not explained by the one-shot step being free" (as a claim about mechanism).** An earlier
  version of this draft read C1-b as ruling out the fixed-effective-step account. A reviewer showed it cannot (§4.5).

### 6.3 The batch effect

- **The problem.** The original grid ran 10 (AMD) or 5 (Intel) worlds inside one process with one seed. An integrity
  test on another readout (a separate experiment, not re-derived by this package) found an intraclass correlation of
  about 0.55 within a process. World-level CIs from such runs can be about 2.4× too narrow, and the follow-up test
  could not tell whether batching itself causes the shifts.
- **The fix.** We re-ran every headline contrast with one seed per world.
- **Short and medium delay agree.** Batched and independent estimates match closely. K0 − K4 is +0.506 / +0.436
  (AMD) and +0.508 / +0.370 (Intel), against +0.521 / +0.389 independent.
- **Long delay does not.** At delay 12–20 the batched estimates were +0.013 (AMD) and +0.141 [0.007, 0.275] (Intel),
  against −0.044 [−0.082, −0.004] independent [C.*].

### 6.4 Other limits

- **One model.** One world family, body, toxin strength, epoch length and cost level, with coarse delay ranges. All
  seeds start from clones of one archived body.
- **Not an equilibrium.** Runs stop at 46 generations, so a slower response can look like a smaller one, and runs at
  different delays last different numbers of steps. The 150-generation runs of §9 (10 seeds per delay, delays 1–3 and
  5–10 only) show the gap persisting to generation 150 (growing at 1–3 up to about generation 100), which the
  fixed-step account also predicts.
- **K fixed, but f0 evolves.** K does not evolve in the grid, but newborn familiarity f0 does, so the realised
  one-shot strength can co-evolve with α.
- **Smaller pieces.** The delay 10–12 row is 10 seeds on one class, and the gradient assay used batched populations.
- **Decisions after seeing data, or after a pilot.** Switching to one seed per world (so WQ-7 was registered after the
  batched grid was seen), labelling the 10–12 row exploratory, adding C2-e and the n_end < 50 exclusion rule after a
  one-seed pilot, the corrected steps/gen measure for C2-a, the extra gap regression, and declaring the long-delay row
  unclaimed. All are recorded in `prereg/`. The (1 + K) cost form, which the C1 pre-registration says was not run,
  was run once as a pilot and not analysed.
- **Approximations in summaries.** s in C1-b is a product of population means, not a mean of per-agent products; the
  C2-a regression uses K = 0 steps/gen only; at delay 5–10, K = 4 runs take about 11% more steps per generation than
  K = 0 [A.steps_per_gen_K4/K0].

## 7. Related work and novelty

- **Evolution of learning.** Theory and experiments predict that learning evolves when the world is predictable
  within lives but not across generations, and is lost under unreliable reinforcement (Stephens 1991; Dunlap &
  Stephens 2009, 2014). Learning rate itself evolves under selection in fruit flies (Mery & Kawecki 2002). Kozielska &
  Weissing (2024) evolve a heritable learning rate in an individual-based cue-learning model and find lifespan matters
  more than the rate of environmental change. Trimmer et al. (2012) show selection can favour the Rescorla–Wagner rule
  over better rules of similar complexity, the rule family we use.
- **ALife.** Todd & Miller (1991) evolved associative food/poison learners. Niv et al. (2002) evolved reinforcement
  learning rules, including a learning rate, in foraging agents. Noble, Todd & Tuci (2001) evolved toxin-aversion
  learning modes (individual vs social) whose selection depends on toxin lethality. Giannakakis et al. (2023, 2024)
  evolve plasticity rules and rates in foraging agents and show that interacting plasticity mechanisms and network
  structure reshape them; they do not vary a one-shot term or reinforcement delay.
- **Learning and evolution.** On the Baldwin effect and hiding, see Hinton & Nowlan (1987) and Mayley (1996, 1997).
  Paenke et al. (2007) give general conditions under which plasticity speeds or slows the response to selection.
- **One-trial aversion and novelty.** Garcia & Koelling (1966) motivates the one-shot term; latent inhibition (Lubow
  & Moore 1959) and learned safety (Kalat & Rozin 1973) motivate its novelty weighting.
- **What we believe is new.** In a targeted search (11 queries plus reviewer checks; not systematic), we found no
  prior report of the dose-response of an evolved graded learning rate to a fixed one-shot aversion strength, with
  controls for the one-shot step's cost and the toxin cost's timing. The novelty is narrow: one model, one learner.

## 8. Reproduction

`repro/` contains:
- the simulator (Python 3, PyTorch, CPU) and the founder population;
- logs and configurations of all 1,746 runs used (1,006 main-grid, assay and η-arm runs; 480 control runs; 60
  long runs, §9; 200 replication runs on a third CPU class, §10);
- `reproduce_numbers.py`, which prints every number above (output saved as `numbers.txt`);
- `make_figures.py`.

Both scripts overwrite `numbers.json` and `figs/`; run them on a copy to compare. One seed of one cell took 1.8–16
minutes (5th–95th percentile, median 7) [F.run_minutes_p5/p50/p95]:

```
python sim/j2live.py --arm g4dM --tag _wg0 --worlds 1 --gens 46 --steps 20000 --cost-h 1 --diag 1 --device cpu --outdir out/g4dM_wg0
python sim/j2live.py --arm g4dMckn --tag _wg0 --worlds 1 --gens 46 --steps 20000 --cost-h 1 --diag 1 --device cpu --outdir out/g4dMckn_wg0
python sim/j2live.py --arm g4dMcn --tag _wg0 --worlds 1 --gens 46 --steps 20000 --cost-h 1 --diag 1 --device cpu --outdir out/g4dMcn_wg0
```

Arm names: `g{K}d{S,M,L}` is the main grid; suffix `ckn` is control C1 and `cn` is control C2; `live`, `livesplit` and
`live_mm` are the evolvable-K arms of §4.4.

## 9. Addendum (v2): runs to 150 generations

**Why.** §4.5 left open whether evolution is converging on one effective learning step from different starting points
(the "fixed effective step" account), and said this needs longer runs. After v1 we pre-registered a small test
(`prereg/p1_longrun.md`). It is reported here whatever it shows.

**Timing of the registration.** The design and predictions were saved two seconds before the 60 runs were queued
(3:12 pm). The scorer (`repro/frozen_scorers/p1_longrun_score.py`) was written and hashed with them 34 seconds after
the first run started, and 34 minutes before the first run finished (3:47 pm). The file's heading says "Registered
before any run (~3:20 pm)"; the time was an estimate, and the hash came after the runs started. A redacted
scheduler-log extract is in `prereg/p1_longrun_schedule_log.txt`. The file timestamps come from the research
notebook and cannot be checked from this package.

**Design.**
- **Arms.** K = 0, K = 4, and K = 4 with the one-shot step costed (C1), at delays 1–3 and 5–10.
- **Seeds and hardware.** 10 fresh seed tags per delay (60 runs), each run to 150 generations. Each tag's three arms
  ran on one machine, with five tags on each CPU class.
- **Readout.** D(g) = log s(K = 4) − log α(K = 0), read from the first log row at or after generation g, with
  s = α·(1 + K·n) as in C1-b. The fixed-step account predicts D → 0.
- **Sources.** Every number below is printed in section G of `reproduce_numbers.py`. Everything after the
  pre-registered table was added after the frozen scorer had run (post hoc), most of it in response to an internal
  red-team review of a first draft of this section.

**D and the gap are one quantity.** The arms of a tag share their founders, so
D(g) = log(1 + 4·n(g)) − gap(g), where gap(g) is the K0 − K4 difference in Δlog α (up to rounding).
- A growing gap and a shrinking D are therefore the same observation, not two findings.
- The fixed-step account predicts the gap grows toward log(1 + 4·n). Over regular log rows from generation 100 to 150,
  that target is 1.15 at delay 1–3 and 1.27 at 5–10 [G.post.null_target_gap=log(1+4n)].
- A persistent, growing gap is not, by itself, evidence against that account.

| Prediction (P) | Delay 1–3 | Delay 5–10 | Outcome |
|---|---|---|---|
| LR-1: K0 − K4 gap in Δlog α at gen 150, CI > 0 (0.85) | +0.697 [0.655, 0.738] | +0.511 [0.425, 0.584] | HIT |
| LR-2 (primary): ∣D46∣ − ∣D150∣ > 0, CI excludes 0, uncosted K = 4 (0.45) | +0.105 [0.010, 0.196] | +0.058 [−0.060, 0.169] | **MISS** (delay 5–10) |
| LR-3: D150 CI excludes 0 (arm not named; uncosted shown) (0.60) | +0.504 [0.438, 0.574] | +0.796 [0.721, 0.873] | HIT |
| LR-4: as LR-2, costed K = 4 (0.45) | +0.174 [0.114, 0.231] | +0.242 [0.125, 0.343] | HIT |

Sources: [G.LR1.*], [G.LR2/4.*], [G.D150[uncosted,*]]. The costed arm's D150, +0.185 [0.133, 0.241] and +0.371
[0.313, 0.429] [G.D150[costed,*]], also excludes 0, so LR-3 is a hit whichever arm it meant.

**The pre-registered reading, and where we depart from it.**
- **The registered rule.** It read: "LR-2 miss → the difference is not shrinking: evidence against the null at this
  horizon." By that rule, this result counts as evidence against the fixed-step account at 150 generations.
- **We think the rule over-reads this outcome, for three reasons:**
  - D does shrink in three of the four arm × delay cells (uncosted at 1–3, costed at both delays).
  - The frozen D150 is biased upward (next item).
  - At delay 5–10, whether the uncosted shrinkage clears zero depends on the readout.
- **Our reading (a post-hoc departure from the registered rule).** D shrinks by about 0.06–0.09 at 5–10 (about 10% of
  D46). Whether that clears zero depends on the readout: one of the four readouts below excludes 0.

**A bias in the frozen readout.**
- **Mechanism.** Regular log rows are written every 200 steps, so they land 0, 50 or 100 steps after a map re-draw;
  n does not differ between these phases (0.530, 0.527 and 0.530 at delay 1–3; 0.630, 0.645 and 0.636 at 5–10, uncosted
  [G.post.nov_regular_rows_by_t%150=0/50/100]). When a run reaches generation 150, the simulator writes one extra row
  (`repro/sim/j2live.py`) at whatever step it stopped. If that step falls just after a re-draw, the safe-exposure
  counts have just been reset and n is high.
- **Size.** In the uncosted K = 4 arm, the extra row's n exceeds the preceding rows' by +0.05 at delay 1–3 and +0.04
  at 5–10 [G.post.shutdown_row_nov_excess].
- **Direction.** The bias raises the frozen D150, which pushes LR-2 toward a miss and LR-3 toward a hit. It also
  produces the uptick at generation 150 in the first draft of Figure 5. (It touches C1-b's end-state s in §4.5 the
  same way; that readout is already not diagnostic.)
- **Four readouts of ∣D46∣ − ∣D∣ (uncosted); all but the frozen one avoid the extra row:**

| Readout | Delay 1–3 | Delay 5–10 |
|---|---|---|
| frozen (first row at gen ≥ 150) | +0.105 [0.010, 0.196] | +0.058 [−0.060, 0.169] |
| last regular row | +0.163 [0.099, 0.228] | +0.085 [−0.012, 0.171] |
| regular-row means, gen 46–56 vs 140–150 | +0.136 [0.070, 0.196] | +0.077 [−0.009, 0.160] |
| regular-row means, gen 41–51 vs 140–150 | +0.164 [0.097, 0.223] | +0.087 [0.012, 0.161] |

Sources: [G.LR2/4.*], [G.post.lastregular.*], [G.post.window_trailing46-56/140-150.*], [G.post.window.*]. The costed
arm's shrinkage excludes 0 under every readout.

![Figure 5](figs/fig5_longrun.png)

**Figure 5.** Runs to 150 generations: 10 seeds per delay, regular log rows only (the extra row written at stop is
dropped). Bands are pointwise means ± t(0.975, 9)·SE, unpaired across arms in (a, b) and over per-seed paired
differences in (c, d). (a, b) Δlog(η·H) from the founders. (c, d) D for the K = 4 arms, which the fixed-step account
predicts falls to 0. D starts at log 5 because founders have n = 1, so its early fall is mostly n settling within
lifetimes, not evolution. The dotted line marks generation 46, where the main grid stops.

**What the runs show (descriptive).**
- **The 46-generation result replicates on fresh seeds.** Read at generation 46, K0 − K4 is +0.51 [0.47, 0.55] and
  +0.40 [0.33, 0.46] [G.post.gap_K0-K4_gen46], against +0.521 and +0.389 in the main grid [A.gap_K0-K4].
- **The gap grows at 1–3 up to about generation 100; later changes, and both changes at 5–10, are not clearly non-zero.**
  - At 1–3 it grows by +0.14 [0.08, 0.19] over generations 46–100, then +0.05 [−0.01, 0.11] over 100–150.
  - At 5–10 the two changes are +0.07 [−0.003, 0.15] and +0.05 [−0.09, 0.15]; neither is clearly non-zero.
  - Sources: [G.post.gap_change_gen46to100], [G.post.gap_change_gen100to150].
- **D's slope over generations 100–150 (regular rows, uncosted).** It is −0.06 [−0.14, 0.01] per 50 generations at
  1–3 and −0.03 [−0.12, 0.07] at 5–10 [G.post.D_slope_per50gen_100to150]. We cannot tell a plateau from slow
  continued convergence.
- **Which arm moves.**
  - Uncosted arm: after generation 46, α at K = 0 rises (+0.60 → +0.74 and +0.38 → +0.49), while α at K = 4 barely
    changes (+0.09 → +0.04; −0.01 → −0.02) [G.post.dlog_alpha_*]. So in the uncosted arm, D shrinks mainly through
    K = 0.
  - Costed K = 4 arm: α falls until about generation 90 (−0.16 → −0.24 and −0.25 → −0.42), then levels
    [G.post.dlog_alpha_K4costed_gen46/90/150]. Both arms contribute there.

**What this means for the account.**
- **Not settled.** Over 150 generations the K0 − K4 gap is about 0.70 and 0.51. With the n summary used here, the
  fixed-step account would eventually need 1.15 and 1.27, but that target is just D's zero point and inherits the
  problem in the next item. We cannot tell whether the gap is still growing.
- **D's zero point is not well defined.** It depends on how n is summarised. With the mean over both cue types,
  D150 > 0. D150 = 0 would need an "effective" n of about 0.25 at delay 1–3 or 0.17 at 5–10 [G.post.D150_zero_needs_n], whereas at an actual
  illness the toxic cue is nearly fully novel (§4.5). The sign and size of D are therefore not findings on their own;
  only its change over time is.
- **What it does show.**
  - The dampening of α's rise persists to generation 150 in fresh seeds, and grows at delay 1–3.
  - Neither the fixed-step account nor its alternatives is excluded by that.
- **Scale and completeness.**
  - n = 10 seeds per delay.
  - Runs took 22–72 minutes (5th–95th percentile 29–67) [G.run_minutes_min/max, G.run_minutes_p5/p50/p95].
  - The per-step diagnostic files (`diag.csv`, registered via `--diag 1`) are not shipped; nothing here uses them.

## 10. Addendum (v3): the controls replicated on a third CPU class

**Why.** The control pre-registration (`prereg/p1_controls.md`, addendum "C1/C2 replication on a third hardware
class") froze a replication of the main contrasts and both controls: 20 fresh seed tags, all 10 arms of each tag on
one machine of a third CPU class (`cpu3`), at delays 1–3 and 5–10. v1 and v2 said it would be reported whatever it
showed. It is reported here, beside the main result and not pooled with it.

**Timing of the registration.**
- **When it was written.** The addendum text was written, and the scorer hashed, at 12:09 pm, 24 seconds before the
  first replication run started. The heading's "~12:20" is not the time it was written.
- **What the hash covers.** Only the scorer: SHA-256 a1e2dc98…a0d, given in full in `prereg/README.md`. The shipped
  copy (`repro/frozen_scorers/p1c_score_rep3.py`) differs from the hashed file only in its docstring and output file
  name, which named the machine, so its hash cannot be checked against this one.
- **When it was committed.** The prediction text was first committed at 2:44 pm. By then 4 of the 200 runs had
  finished: K = 0 and K = 4 uncosted, at both delays, of tag `_wp0`. No replication output was opened before scoring;
  only the number of finished runs was checked.
- **Verifiability.** These times come from the research notebook. Only the start and finish times
  (`prereg/p1_replication_schedule_log.txt`) can be checked in this package.

**Deviations (recorded after scoring, at the end of `prereg/p1_controls.md`).**
- **Code commit.** Six runs (K = 0, K = 4 and K = 4 costed of tag `_wp0`, both delays) started under an earlier code
  commit than the other 194. The two commits differ only in files outside the simulator. No bit-identity rerun was
  done.
- **Suspensions.** The machine's memory guard suspended five runs part-way through; four of them are `_wp0` runs.
  Their wall times (up to 211 minutes [H.run_minutes_max], against a median of 5 [H.run_minutes_p5/p50/p95]) include
  the suspended time. Suspension pauses a process without changing its computation.
- **Restart.** One run (`g0dS_wp0`) was interrupted by a scheduler restart and taken over by the restarted scheduler;
  its wall time is normal.
- **Threads.** Runs were launched with one thread, but the thread count is not logged per run, and thread invariance
  was not checked on this CPU class.

**Design.**
- **Settings.** As in §4.5: 46 generations, one world per run, cap 20,000 steps.
- **Arms.** K = 0 and K = 4 (fresh partners for the main grid), C1 (K = 4 costed), and C2 (cost paid at the bite, K = 0
  and K = 4), at delays 1–3 and 5–10: 200 runs. Delay 12–20 was not run.
- **What is new.** The seeds (tags `_wp0`–`_wp19`) and the CPU class. The code is the same, so this is not a test of the
  model or its implementation.

| Prediction (P) | Delay | Replication (20 seeds) | Main grid (60 seeds) | Outcome |
|---|---|---|---|---|
| C1-a holds: K0 − K4 costed, CI > 0 (0.75) | 1–3 | +0.751 [0.730, 0.771] | +0.747 [0.733, 0.761] | HIT |
| | 5–10 | +0.689 [0.642, 0.739] | +0.660 [0.632, 0.690] | HIT |
| C2-b holds: K0 − K4, cost at bite, CI > 0 (0.65) | 1–3 | +0.571 [0.543, 0.598] | +0.559 [0.541, 0.577] | HIT |
| | 5–10 | +0.480 [0.427, 0.538] | +0.474 [0.430, 0.516] | HIT |
| C1-b: sign matches the main grid (descriptive) | 1–3 | +0.396 [0.362, 0.435] | +0.387 [0.371, 0.404] | matches |
| | 5–10 | +0.565 [0.516, 0.611] | +0.608 [0.576, 0.639] | matches |

Sources: [H.C1a.*], [H.C2b.*], [H.C1b.*], [F.C1a.*], [F.C2b.*], [F.C1b.*].
- All 20 seeds were kept in C2 at both delays; no world fell below 50 agents [H.C2.n_used/n].
- Every replication run reached generation 46 [H.all_S/M_runs_reached_gen46], so the frozen steps-per-generation
  measure (t_end/46) is valid here.
- The frozen scorer also prints NaN or placeholder values for C2-a, C2-c and C2-e, which need delay 12–20. They are not
  replication predictions.

**Further comparisons (post hoc; not in the pre-registration).**
- **The uncosted contrast.** K0 − K4 is +0.546 [0.508, 0.581] and +0.392 [0.341, 0.438] [H.post.gap_K0-K4_uncosted],
  against +0.521 and +0.389 in the main grid [A.gap_K0-K4].
- **Every seed.** Δlog α is lower at K = 4 than at K = 0 in every replication seed, in all three contrasts at both
  delays (20/20 each) [H.post.seeds_*]. The main grid's uncosted contrast is likewise 60/60 [A.gap_K0-K4_pos].
- **C1-c.** The costed − uncosted gap is +0.205 [0.172, 0.241] and +0.297 [0.239, 0.357] [H.C1c.*], against +0.225 and
  +0.271 in the main grid [F.C1c.*].
- **Size of the differences.**
  - Replication minus main grid, the largest difference among the uncosted gap, C1-a, C1-b, C1-c and C2-b at either
    delay is −0.043 [−0.100, 0.012] (C1-b at 5–10) [H.post.rep-main.*].
  - These are unpaired bootstraps over two disjoint sets of seeds. With ten comparisons, no equivalence margin, and
    percentile intervals that run slightly narrow at n = 20, the intervals show no detectable difference. They do not
    show equivalence: differences of up to about 0.1 are not excluded (15–20% of the effect for C1-a, C2-b and C1-b; up
    to about 30% for C1-c).
- **Without tag `_wp0`.** That tag holds the six earlier-commit runs and four of the five suspended runs. It is also
  the largest C2-b value at both delays. Dropping it changes no result: C1-a, C2-b and C1-b become +0.753, +0.565,
  +0.395 at 1–3 and +0.685, +0.462, +0.568 at 5–10, all with CIs well above 0 [H.post.without_wp0.*].
- **Same caveats.**
  - C1-b remains not diagnostic of the fixed-step account, for the reasons in §4.5, including the shutdown-row bias
    (§9).
  - Generation time differs between delays here too: steps per generation at K = 0 with the cost at the bite are 157
    and 130 [H.C2.steps_per_gen_K0_frozen_t_end/46].

**What this means.**
- **What it shows.** At delays 1–3 and 5–10, the dampening and its survival under both controls reproduce with 20 new
  seeds on one machine of one additional CPU class. Within a class, runs are deterministic, so a new class mainly
  changes floating-point rounding; it is closer to more seeds than to an independent hardware test.
- **What it does not show.** The same code ran, so this is not a test of the model or its implementation. It adds
  nothing on mechanism or on long delays.

## References

- Dunlap, A. S. & Stephens, D. W. (2009). Components of change in the evolution of learning and unlearned preference.
  *Proc. R. Soc. B* 276:3201–3208.
- Dunlap, A. S. & Stephens, D. W. (2014). Experimental evolution of prepared learning. *PNAS* 111(32):11750–11755.
- Garcia, J. & Koelling, R. A. (1966). Relation of cue to consequence in avoidance learning. *Psychonomic Science*
  4:123–124.
- Giannakakis, E., Khajehabdollahi, S. & Levina, A. (2023). Environmental variability and network structure determine
  the optimal plasticity mechanisms in embodied agents. arXiv:2303.06734.
- Giannakakis, E., Khajehabdollahi, S. & Levina, A. (2024). Network bottlenecks and task structure control the
  evolution of interpretable learning rules in a foraging agent. arXiv:2403.13649.
- Hinton, G. E. & Nowlan, S. J. (1987). How learning can guide evolution. *Complex Systems* 1:495–502.
- Jiang, F., Feng, Y., Li, Y., Niu, L., Alomair, B. & Poovendran, R. (2026). BadScientist: Can a research agent write
  convincing but unsound papers that fool LLM reviewers? *Proc. 64th Annual Meeting of the ACL* (Vol. 1, Long
  Papers), 24712–24727. arXiv:2510.18003.
- Kalat, J. W. & Rozin, P. (1973). "Learned safety" as a mechanism in long-delay taste-aversion learning in rats.
  *J. Comp. Physiol. Psychol.* 83(2):198–207.
- Kozielska, M. & Weissing, F. J. (2024). A neural network model for the evolution of learning in changing
  environments. *PLoS Comput. Biol.* 20(1):e1011840.
- Lubow, R. E. & Moore, A. U. (1959). Latent inhibition: the effect of nonreinforced pre-exposure to the conditional
  stimulus. *J. Comp. Physiol. Psychol.* 52:415–419.
- Mayley, G. (1996). Landscapes, learning costs, and genetic assimilation. *Evolutionary Computation* 4(3):213–234.
- Mayley, G. (1997). Guiding or hiding: explorations into the effects of learning on the rate of evolution. *Proc.
  4th European Conference on Artificial Life*, MIT Press.
- Mery, F. & Kawecki, T. J. (2002). Experimental evolution of learning ability in fruit flies. *PNAS*
  99(22):14274–14279.
- Niv, Y., Joel, D., Meilijson, I. & Ruppin, E. (2002). Evolution of reinforcement learning in uncertain environments:
  a simple explanation for complex foraging behaviors. *Adaptive Behavior* 10(1):5–24.
- Noble, J., Todd, P. M. & Tuci, E. (2001). Explaining social learning of food preferences without aversions: an
  evolutionary simulation model of Norway rats. *Proc. R. Soc. B* 268:141–149.
- Paenke, I., Sendhoff, B. & Kawecki, T. J. (2007). Influence of plasticity and learning on evolution under
  directional selection. *American Naturalist* 170(2):E47–E58.
- Stephens, D. W. (1991). Change, regularity, and value in the evolution of animal learning. *Behavioral Ecology*
  2:77–89.
- Todd, P. M. & Miller, G. F. (1991). Exploring adaptive agency II: simulating the evolution of associative learning.
  *From Animals to Animats* (SAB 1990), MIT Press.
- Trimmer, P. C., McNamara, J. M., Houston, A. I. & Marshall, J. A. R. (2012). Does natural selection favour the
  Rescorla–Wagner rule? *J. Theor. Biol.* 302:39–52.
