# Paper 1 red-team controls C1 and C2 (papers/oneshot_delay/REDTEAM_REVIEW.md). Registered before any run

Paper 1 is ON HOLD until these are scored. The settings are those of the headline grid unless stated:
- one seed per world, 60 seeds per cell (tags `_wg0`..`_wg59`);
- every new run is pinned to the CPU class of its tag's existing `g0d*_wg<k>` run (repro/hardware_class.csv), so it
  pairs with the existing runs by seed and within class;
- 46 generations, `--cost-h 1 --diag 1`.

The new code is flag-gated. With the flags off, the simulator is bit-identical to the stored runs: g4dM_wg1 was re-run
for 400 steps and its log is identical. j2live now also logs `nov`, the population mean of the one-shot novelty
factor 1/(1 + safe exposures). Logging only reads state.

## C1: costed one-shot (the "free multiplier" objection)

**Objection (D2).** The one-shot step is −8·H·η·K·e·x_LI. It scales with α = η·H, but the plasticity cost is charged
on η·|H| only. So K raises the effective illness step to about α(1 + K·n) (n = novelty factor) for free, and a
"fixed optimal effective step" null already predicts that α falls with K.

**Note on the decision rule.**
- Costing the one-shot contribution does NOT make that null predict "no dampening". If the cost is charged on the
  effective step s = α(1 + K·n), the null's optimum s* is independent of K, so α* = s*/(1 + K·n): it still falls with
  K, and more cleanly.
- So "dampening of α survives costing" cannot by itself refute the null.
- The discriminating quantity is the **effective step at the end, s_end = α_end·(1 + K·n_end)**, compared between K4
  (costed) and K0 (where s = α).
  - **Null (pure rescaling to a fixed optimal step):** log s_end(K4, costed) − log α_end(K0) ≈ 0.
  - **Substitution (the one-shot rule makes graded learning less valuable beyond rescaling):** the difference is < 0.
  - **Free amplification without a fixed optimum:** the difference is > 0.

**Arms.**
- g4dSckn and g4dMckn: cost on η·|H|·(1 + K·n_t), with n_t each agent's current novelty factor (mean over the two cue
  types), i.e. the realised one-shot multiplier.
- These pair with the existing g0dS_wg / g0dM_wg runs. At K = 0 the cost is unchanged, so the existing runs ARE the
  costed K0 arms.
- Delays S and M only, where the dampening is claimed: 120 runs.
- The ceiling form (1 + K) is not run. Under the null it only sharpens α's fall, and it is the less faithful cost.

**Predictions.**
- **C1-a:** paired Δlog α, K0 − K4ckn > 0 with CI lower bound > 0 at both S and M (α still falls with K when the
  one-shot step is costed). ALife 0.8. (It is predicted by both readings, so it is a sanity gate.)
- **C1-b (primary, discriminating):** paired log s_end(K4ckn) − log α_end(K0), CI excludes 0, at S and at M. The sign
  is reported as substitution (< 0) or free amplification (> 0). If the CI includes 0 at both delays, we report "the
  dampening is consistent with pure rescaling to a fixed optimal step". ALife 0.5 that the CI excludes 0 at both.
- **C1-c:** the K0 − K4 gap in Δlog α with costing (ckn) is ≥ the uncosted gap (+0.52 / +0.39) at both S and M
  (costing pushes α down further). ALife 0.6.

## C2: cost now, signal later (the delay ↔ generation-time confound)

**Objection (D1).**
- Steps per generation fall from about 153 (delay 1–3) to about 32 (12–20). Map re-draws per generation therefore
  rise about 5×.
- Toxin is a deferred debt, paid only if the agent is alive at onset, and newborns start debt-free. So long delays
  let agents escape toxin cost.

**Arm (`st_cost_now`).**
- The toxin's energy cost is paid at the bite, clamped at the agent's energy as in the immediate-toxin branch.
- Only the illness SIGNAL, the learner's input, arrives after U[lo, hi]. The delay then changes credit assignment
  only, not when costs are paid.
- Cells: g{0,4}d{S,M,L}cn, paired with each other by tag: 360 runs.

**Predictions.**
- **C2-a (confound removed):** mean steps per generation in the cn arms differ by < 25% between delay L and delay S
  (K0 cells). ALife 0.6. If this MISSES, the delay effect is analysed with steps per generation as a covariate
  (per-seed regression of Δlog α on delay class + log steps/gen) and reported as such.
- **C2-b (primary):** K0 − K4 gap in Δlog α > 0 with CI lower bound > 0 at S and at M in the cn arms (the dampening
  is not a debt / generation-time artefact). ALife 0.75.
- **C2-c:** the cn gap is smaller at L than at S (the delay shape survives). ALife 0.55.
- **C2-d:** at K0, Δlog α at L in cn > Δlog α at L in the original grid (−0.212): debt escape had been weakening
  selection for learning at long delay. ALife 0.6.

## Readout and scorer
`p1c_score.py`, with the same conventions as repro/reproduce_numbers.py:
- per-seed Δlog α;
- paired bootstrap over seeds (10,000 resamples, numpy default_rng(0));
- steps per generation = t_end / 46;
- s_end from the last log row's eta, H, K and nov.

The gate is reported in ONE digest before any paper revision.

## Addendum (before launch): smoke test, 1 seed (tag _wg1), 1,000 steps
These predictions were written before the smoke test.
- Population at t = 1000: g4dMck1 1121, g4dMckn 1167, g0dLcn **90**, g4dLcn **143**; the original g0dL had 1614.
- So with the cost paid at the bite, long-delay worlds nearly collapse. The deferred-debt mode let agents escape most
  of the toxin cost at delay 12–20, which supports the review's D1 mechanism directly.
- **C2-e (added now):** mean population at the end of the cn L cells is < 25% of the cn S cells (K0). ALife 0.8.
- At L, the cn arms may go extinct or run at very small N. Seeds with n_end < 50 are reported and excluded from the
  Δlog α means; the count of excluded seeds is part of the gate. C2-d is therefore confounded by population size at L,
  and is reported as descriptive.

## Deviation 11-30 07:13: per-job thread pinning (threads only, outputs verified identical)
- Change: from 07:13 every new CPU job launches with OMP_NUM_THREADS = MKL_NUM_THREADS =
  max(1, logical cores // (jobs on the host + 1)), with amd-1 and amd-2 at 16 logical cores and intel-1 at 8.
  A running job keeps its count. Each start line logs `threads=`.
- Verification: a 1000-step g4dMckn_wg1 smoke run produced a bit-identical log.csv (SHA-256) at 1, 2, 4, 8 threads and
  the default (16) on amd-1, the same hash on the amd-2 at 1, 4 and 8 threads, and the same intel-1 hash at 1, 2, 4, 8 and
  the default.
- No change to science code. The pool restart killed and relaunched three in-flight jobs (cevo_wc12, cnone_wc12,
  rwp100_wn12). Runs are deterministic, so this costs only time.

## Deviation 11-30 (~09:40): code commit mid-batch (threads 1; Exp SL flags)
- From this commit on, CPU jobs launch with 1 thread. Outputs were verified identical across thread counts within each
  class.
- The commit adds Exp SL flags (sim2 sl_*, j2live sl* arms; all off by default).
- With the flags off, 400-step runs of g4dMcn, g4dSckn and cevo give bit-identical log.csv and diag.csv to bf43f0f.
- C1/C2 jobs launched after this point record the new commit hash. Their science code path is unchanged.

[line removed for publication: machine scheduling, an unrelated project, or an account name]

## Addendum 11-30 (~12:20): C1/C2 replication on a third hardware class (cpu3). FROZEN before any _wp run.
Requested by the project lead. This is a REPLICATION. It is reported beside the main C1/C2 result, never pooled with it.
- **Hardware:** cpu3, its own determinism class. Every arm of a tag runs on cpu3, so pairs stay within the class.
- **Settings:** 1 thread, BelowNormal priority.
- **Seeds:** 20 fresh tags _wp0.._wp19. These are disjoint from _wg, and the seed is the crc32 of the tag.
- **Arms (10):** g0dS, g0dM, g4dS, g4dM (fresh partners for the original grid), g4dSckn, g4dMckn, g0dScn, g4dScn,
  g0dMcn, g4dMcn. Same settings as C1/C2: 46 generations, cap 20,000 steps, `--cost-h 1 --diag 1`, 1 world.
- **Total:** 200 jobs, about 30 CPU-h.
- **Scorer:** p1c_score_rep3.py. It is p1c_score.py with only the tag pattern changed (_wg{k} → _wp{k}, range 20) and
  writes runs/p1c_rep3_score.json.
- **Delay L:** not run (C2-c/e need it, but they are not the claims the paper rests on).
- **Replication predictions:**
  - C1-a holds: K0 − K4ckn Δlog α CI lower bound > 0 at S and M. ALife 0.75.
  - C2-b holds: cn K0 − K4 gap CI lower bound > 0 at S and M. ALife 0.65 (n 20, so less power than the main 60).
  - C1-b: the sign of the cpu3 mean matches the main result at S and at M (descriptive; P not set before the main
    result is known).
- **Reporting:** the main result stands as the primary result whatever the replication shows. A failed replication is
  reported as a failed replication, with n.

[line removed for publication: machine scheduling, an unrelated project, or an account name]
[line removed for publication: machine scheduling, an unrelated project, or an account name]
[line removed for publication: machine scheduling, an unrelated project, or an account name]
- Scheduling only; no science code changed. Jobs in flight were adopted or relaunched by the restart.

## GATE RESULT (11-30, 480/480 runs; runs/p1c_score.json, runs/p1c_c2a_covariate.json). Mean [95% seed-bootstrap CI]
| Pred | Result | Verdict |
|---|---|---|
| C1-a | gap K0−K4ckn: S +0.747 [0.733, 0.761]; M +0.660 [0.632, 0.690] | PASS |
| C1-b | log s_end(K4ckn) − log α_end(K0): S +0.387 [0.371, 0.404]; M +0.608 [0.576, 0.639] | CI excludes 0 at both, sign > 0: free amplification, not substitution |
| C1-c | costed − uncosted gap: S +0.225 [0.208, 0.243]; M +0.271 [0.241, 0.301] | PASS |
| C2-a | steps/gen L vs S rel. diff 0.386 (≥ 0.25) | MISS → covariate fallback below |
| C2-b (primary) | cn gap K0−K4: S +0.559 [0.541, 0.577]; M +0.474 [0.430, 0.516] | PASS |
| C2-c | gap L −0.052 [−0.322, 0.244] (n 16) < gap S | holds on the mean; weak, n 16 |
| C2-d | K0 Δlog α at L cn +0.384 > −0.212 | holds; descriptive (confounded by N) |
| C2-e | pop L / pop S (K0) 0.02 | PASS; 44/60 L seeds excluded (n_end < 50) |

C2-a fallback (p1c_c2a_covariate.py; outcome choice made after the miss and disclosed): per-seed OLS on delay class +
log steps/gen, cn arms, S 60 / M 60 / L 16 seeds. Gap K0−K4: delayL −0.744 [−1.146, −0.302], delayM −0.158
[−0.276, −0.018], log spg −0.424 [−1.101, 0.328]. The delay shape survives the covariate; log spg ranges overlap only
partly between classes (S 4.92–5.13, M 4.72–5.02, L 4.54–4.86), so the separation is partial.
Hit count against stated P: C1-a, C1-b(excludes 0), C1-c, C2-b, C2-c, C2-d, C2-e hit; C2-a missed: 7/8 hits against 5.2 expected; C2-c and C2-d count only as weak or descriptive.

## Correction 11-30 (~15:00, found by both independent red-teams of paper-1 draft 2)
- The frozen steps/gen definition (t_end / 46) is wrong for runs that went extinct before generation 46: at delay L
  (cost at bite) 32/60 K0 worlds went extinct, so t_end/46 understates their generation time.
- Over K0 runs that reached generation 46: S 155.2, L 117.2 steps/gen, relative difference 0.245 (< 0.25). C2-a is
  therefore reported as "not scorable as frozen" (0.386 frozen; 0.245 corrected), not as a MISS.
- The pre-registered fallback outcome was dlog alpha (K0), not the gap: delayL −0.235 [−0.453, −0.004], log spg +0.076
  [−0.354, 0.486] on 136 seeds; uninformative (16 selected near-collapsed L seeds). The gap regression above was a
  post-hoc choice. C2-c / C2-d: not interpretable. C1-b: positive, but not diagnostic of the fixed-step null
  (non-equilibrium, opposite starting points, nov ≈ 0.5 by construction).
- Source of record: paper-1 repro/reproduce_numbers.py section F.

## Deviations in the replication (recorded 11-30 ~11:00 pm, AFTER it was scored; found by the v3 red-team)
- **Timing.** The addendum above was appended and p1c_score_rep3.py hashed (cpu3_blocks_1220.sha256) at 12:09:32-33, 24 s
  before the first _wp run started (12:09:57). The heading's "~12:20" (and the "1220" in the hash file's name) is not the
  writing time; why 12:20 was written is not recorded. The text was first
  committed at 14:44 (fcf7cef), when 4 runs had finished (g0dS_wp0, g0dM_wp0, g4dS_wp0, g4dM_wp0); no _wp output was
  opened before scoring (only finished-run counts were read).
- **Code commit.** Six runs (g0d{S,M}_wp0, g4d{S,M}_wp0, g4d{S,M}ckn_wp0) started under d44c41f, the other 194 under
  fcf7cef. The two commits differ only in files outside the simulator (designs, scorers, e1_*, test_e1.py,
  remote_pool.py, sl_confirm_score.py); sim2.py and j2live.py are byte-identical. No bit-identity rerun was done.
- **Suspensions.** The cpu3 memory guard suspended 5 runs mid-run (g4dSckn_wp0, g4dMckn_wp0, g4dS_wp0, g0dScn_wp0,
  g4dM_wp16) and held new cpu3 launches 12:20-15:36. Their wall times (up to 211 min) include the suspended time.
  Suspension pauses the process; it does not change its computation.
- **Restart.** g0dS_wp0 was interrupted by the 12:13 scheduler restart and adopted by the restarted scheduler
  ("done (adopted)" at 12:15:22); its wall time is normal.
- **Threads.** cpu3 jobs launch with OMP_NUM_THREADS=MKL_NUM_THREADS=1 (remote_pool.py local launch). The thread count is
  not logged per run, and thread invariance was never checked on cpu3.
