# Paper-1 follow-up: long runs (150 generations) to test the "fixed effective step" null. Registered before any run (11-30, ~3:20 pm)

**Why.** Both red-teams of paper-1 draft 2 showed C1-b cannot test the "rescale to a fixed effective step" null: 46
generations is not equilibrium, and the K = 0 and K = 4 arms start on opposite sides of any optimum (founder
effective step 0.3 vs about 0.3·(1 + 4·n)). If the null holds, the end-state effective illness step
s = α·(1 + K·n) at K = 4 should approach α at K = 0 as runs lengthen; if the one-shot term changes what is optimal,
the difference should persist.

**Arms.** g0dS, g4dS, g4dSckn, g0dM, g4dM, g4dMckn (existing arms, no code change), fresh tags `_lg0`..`_lg9`
(never used), `--worlds 1 --gens 150 --steps 60000 --cost-h 1 --diag 1`. 60 runs. Even tags on intel-1, odd tags
on amd-1; all arms of a tag on one host (pairs within a class). The log (every 200 steps) gives the state at
generation 46 as well, so the 46-generation values are read from the same runs.

**Readout.** Per seed: D(g) = log s(K4 arm) − log α(K0 arm) at the first logged row with mean generation ≥ g, for
g = 46 and g = 150, with s = mean(η·H)·(1 + K·mean nov) as in C1-b. Paired by tag, bootstrap (10,000, default_rng(0)).
Scorer: `p1_longrun_score.py`, written before any output is opened.

**Predictions (ALife probabilities).**
- LR-1: the K0 − K4 gap in Δlog α (start → gen 150) is > 0 with CI lower bound > 0 at S and M (uncosted K4). 0.85.
- LR-2 (primary): |D(150)| < |D(46)| on average (paired, CI of |D(46)| − |D(150)| excludes 0, positive) for the
  uncosted K4 arm at both delays, i.e. the arms move toward a common effective step. 0.45.
- LR-3: D(150) CI still excludes 0 at both delays (the difference does not vanish within 150 generations). 0.6.
- LR-4: the same as LR-2 for the costed arm (ckn). 0.45.
**Reading.** LR-2 hit and LR-3 miss → consistent with the fixed-step null. LR-2 miss → the difference is not shrinking:
evidence against the null at this horizon. Mixed → reported as such. n = 10 per delay; this is a pilot-sized test,
reported as an addendum to paper 1 whatever it shows.
