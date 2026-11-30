# Weekend unattended queue (11-29 -> Monday). Registered before launch; NO scoring until Monday

- Resume-safe: completed outputs (an end marker in config.json) are skipped; running jobs are adopted.
- BelowNormal; per-job commit check; up to 5 retries per job.
- One seed per world everywhere. Pairs share a tag and sit in one class (even k: intel-1; odd k: AMD = amd-1 / amd-2).

Blocks (priority order) and the question each answers:
2. **The eta mechanism** (60 seeds; tags _wq): live, livesplit, live_mm. Answers whether the baseline-split relief is
   real (the r13 replicate's CI touched 0) and whether matched mutation scales shrink eta's fall.
3. **K x delay grid, one seed per world** (60 seeds per cell; tags _wg): 12 cells. Answers the K x delay net-response
   surface with batch-free CIs.

Monday predictions are to be registered BEFORE opening any output: the scorers exist (r11_score / hv_score / r13_score
patterns).

## Interim predictions (11-30, registered BEFORE opening any weekend output; lead asked for an interim pass)
- WQ-5 (eta): paired dlog eta livesplit - live, bootstrap CI lower bound > 0 at n = 60. ALife 0.5.
- WQ-6 (eta): paired live_mm - live, CI lower bound > 0. ALife 0.6.
- WQ-7 (grid): the K0 - K4 gap in dlog(eta*H) is > 0 with CI lower bound > 0 at S and M, and smaller at L than at S. ALife 0.7.

### Interim scores (11-30 ~03:00; wq_score.py -> runs/weekend_score_interim.json)
- WQ-5 HIT (barely): split - live is +0.038 [0.0025, 0.075], n = 60; relief 28%.
- WQ-6 HIT: mm - live is +0.093 [0.063, 0.124]; relief 67%.
- WQ-7 HIT: the K0 - K4 gap is S +0.52 [0.50, 0.54], M +0.39 [0.36, 0.42], L -0.04 [-0.08, -0.003] (it reverses at L).

## Deviation 11-30 07:13: per-job thread pinning (threads only, outputs verified identical)
- Change: from 07:13 every new CPU job launches with OMP_NUM_THREADS = MKL_NUM_THREADS =
  max(1, logical cores // (jobs on the host + 1)), with amd-1 and amd-2 at 16 logical cores and intel-1 at 8.
  A running job keeps its count. Each start line logs `threads=`.
- Verification: a 1000-step g4dMckn_wg1 smoke run produced a bit-identical log.csv (SHA-256) at 1, 2, 4, 8 threads and
  the default (16) on amd-1, the same hash on the amd-2 at 1, 4 and 8 threads, and the same intel-1 hash at 1, 2, 4, 8 and
  the default.
- No change to science code. The pool restart killed and relaunched three in-flight jobs (cevo_wc12, cnone_wc12,
  rwp100_wn12). Runs are deterministic, so this costs only time.

_Extract: this registration file also covered experiments that are not part of this paper; only this paper's items are reproduced above, verbatim apart from machine names._
