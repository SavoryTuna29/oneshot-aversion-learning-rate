# r12 selection-gradient assay: hiding vs redundancy for the one-shot term (project lead). Registered before any assay run

**Why.** The grid's readout, Δlog(η·H) after 46 generations, is a NET end-state: gradient + cost + drift. "Blocks" or
"hides" are claims about the SELECTION GRADIENT on the learning rate α = η·H at fixed K, which was never measured.
The novelty scan's recipe is a within-generation regression of fitness on α at fixed K. Here it is done as a
frozen-gain competition inside the evolved populations.

**Assay (`j2grad.py`, CPU).**
- Load the end dump of each delay-M grid cell (K ∈ {0, 1, 2, 4} fixed, 46 evolved generations).
- In every world, assign agents at random (fixed seed) to 5 groups whose gain H = hebb2[0,0,5] is multiplied by
  m ∈ {0.5, 0.71, 1, 1.41, 2}. So α is scaled by m; η is unchanged, so the baseline rate is untouched.
- Mutation of η and H is switched off: offspring inherit the group and the exact gain (verified: 2,055 newborns,
  0 mismatches).
- Run 1,100 steps (about 10 generations).
- Per world and group, fitness w = log((n_T + 1)/(n_0 + 1)) (lineage growth). Phenotype = the mean share of the
  group's agents that are currently ill (a toxin-intake proxy).
- Per world: selection gradient β = OLS slope of w on log m; phenotype gradient pβ = slope of the ill share on log m.
- Two cost conditions:
  - "on": the evolved world's cost on η·|H| → the NET gradient;
  - "off": cost removed → the BENEFIT-only gradient.
- Classes, each paired within itself:
  - AMD: _r11g dumps, 10 worlds; amd-1 / amd-2. The dumps were copied to the amd-2 and verified by SHA-256 (G22).
  - intel-1: _r11gm dumps, 5 worlds.
  - 16 jobs.

**Readings (set before running).**
- **Hiding (Mayley):** with a strong one-shot term, the gain no longer changes behaviour. The phenotype gradient
  collapses at high K, and so does the benefit gradient.
- **Redundancy:** the gain still changes behaviour at high K, but that change no longer pays. The benefit gradient
  collapses while the phenotype gradient does not.
- **Cost-only:** the benefit gradient does not fall with K. The end-state fall is then a cost effect (other channels
  shift the optimum).

## Predictions (G24: mechanism rows shaded −0.10)
- **GR-1 (primary):** net gradient, cost on, AMD. Per-world Spearman(K, β) < 0 in ≥ 8/10. ALife 0.55.
- GR-2: β (cost on) at K0 > 0 in ≥ 8/10 AMD worlds (α is still under positive selection at K0 at the evolved state).
  ALife 0.4.
- GR-3: benefit gradient (cost off), mean β(K4) < 0.25 × mean β(K0), AMD. ALife 0.35.
- GR-4 (hiding signature): phenotype gradient (cost off), |mean pβ(K4)| < 0.25 × |mean pβ(K0)|, AMD. ALife 0.3.
- GR-5: intel-1 replicate: the GR-1 sign in ≥ 4/5. ALife 0.45.

Hiding = GR-3 + GR-4 HIT. Redundancy = GR-3 HIT, GR-4 MISS. Cost-only = GR-3 MISS.

**Not covered** (evo panel's saturation control, queued as the next design if this is informative): a matched-
performance K = 0 arm with reduced toxin damage. If the gradient flattens there too, the effect is "performance
saturation", not specific to a one-shot term.
