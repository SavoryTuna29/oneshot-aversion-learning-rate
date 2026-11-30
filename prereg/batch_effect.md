# r12 batch-effect test: one seed and one process per world (project lead). Registered before any run

**Background (facts).** ccult − cnone end population, 4 batches × 10 worlds (one process + one seed per batch, arms
paired by world index across the two arms' processes): +60 / +367 / +153 / +287.
- Within-batch SD 119; between-batch SD of the true means 131 (method of moments); ICC 0.55; total SD 165.
- If each batch carries a shift shared by its worlds, world-level CIs from batched runs are too narrow by about
  √(1 + 9 × ICC) ≈ 2.4×. This applies to EVERY paired between-process contrast in r11/r12 (culture, grid, split
  controls, noise dose).

**Design.** 20 seeds; each world is its own process (`--worlds 1`, tag `_iwNN`). ccult and cnone share a tag, so
they share seed and block maps (paired). 46 generations, `--cost-h 1 --diag 1`. Seeds 00–09 on intel-1, 10–19 on amd-1
[line removed for publication: machine scheduling, an unrelated project, or an account name]

**Readout.** Per-seed difference d_k = n_end(ccult) − n_end(cnone).

## Predictions
- **BE-1 (primary):** mean d > 0 with bootstrap CI lower bound > 0, and d > 0 in ≥ 15/20 seeds. ALife 0.75.
- BE-2: SD(d) across the independent seeds ≥ 150. The batch shifts are real seed-level variability, so they reappear
  as world-to-world variance (expected about 177 if so, about 119 if not). ALife 0.5.
- BE-3: |mean d − 217| < 100 (the independent estimate agrees with the 40-world pooled mean). ALife 0.6.

**Reading.**
- BE-2 HIT: batch shifts are genuine seed-to-seed variation that batching hides inside each batch. World-level
  bootstrap CIs from batched runs are anti-conservative. r11/r12 between-process contrasts should be read with the
  batch (process) as the unit, or replicated across independent batches. Results replicated across two independent
  batches (culture intel-1 + AMD; grid AMD + intel-1) are protected; single-batch results (noise dose, split controls,
  gradient AMD half) need wider intervals.
- BE-2 MISS (SD ≈ 119): batching itself induces the shifts (within-process coupling). Batched means are biased per
  batch, and the independent-seed mean is the estimate to quote. The same widening applies.
