# r11 K × delay grid: does the one-shot term's blocking of selection on the learning rate scale with K and with delay? Registered before any run

**Why (novelty scan, lead 11-28).** Rises and falls of evolved plasticity are textbook (Stephens 1991; Dunlap &
Stephens 2009, 2014). The fresh observation is that the one-sided one-shot term flattens selection on the effective
learning rate α = η·H:
- live: Δ(η·H) ≈ 0 in 4d;
- livek0 restores it (+0.148 [0.128, 0.173]).
This is close to Mayley's hiding effect. The figure that would make it a result is a selection-response surface over
the one-shot strength K and the illness delay.

**Grid (AMD CPU class: amd-1 / cpu3 / amd-2; tag `_r11g`; 10 worlds per cell).** Live genome (osli_fixed + decay +
reset; η, H, w and f0 evolvable; neutral markers on; cost on η·|H|; 46 generations), with the one-shot gain K FIXED
(not evolvable):
- K ∈ {0, 1, 2, 4} (4 = the osli default);
- toxin delay ∈ {S: U[1,3], M: U[5,10] (current), L: U[12,20]}, with the rw credit window matched to it.
12 cells, arms g{K}d{S|M|L}.

**Replicate in an independent class.** intel-1 (cpu-intel), tag `_r11gm`, **5 worlds per cell** (cost: intel-1 is shared with
the culture replication).

**Readout.** Per world, Δlog(η·H) (founders η 0.3, H 1.0, so the log is safe at the start). Null = the scaled marker
null, 2.24 × p95 of the marker changes, pooled over all 12 cells of the class.

## Split-rate control (G20 discriminating control for the KE reading)
KE found H rising and η falling in live at about constant η·H. The HYPOTHESIS (G20) is that selection re-allocates
away from the baseline rate (η also drives the rwa0 baseline update) toward the cue gain.
sim2 `rw_eta_split`: the baseline learns at η · exp(bsp), with bsp = hebb2[2,4,5] an evolvable log-ratio (founders 0,
sd 0.1). The cue weight keeps η·H, and the cost is unchanged. Flag off is bit-identical (test_r11_rw_eta_split;
suite run before launch).
Arms (AMD, `_r11g`, 10 worlds): rw, rwsplit, live, livesplit (K evolvable as in live).

## Predictions (probabilities shaded down per G24: recent ALife misses lean overconfident)
- **GK-1 (primary):** at delay M, per-world Spearman ρ(K, Δlog(η·H)) over K ∈ {0, 1, 2, 4} < 0 in ≥ 8/10 AMD
  worlds. ALife 0.55.
- GK-2: the same at delay L in ≥ 8/10. ALife 0.5.
- GK-3 (blocking grows with delay): per world, [Δ(K0) − Δ(K4)] at L > at S in ≥ 7/10. ALife 0.45.
- GK-4: K = 0 cells have Δlog(η·H) > null in ≥ 8/10 at every delay. ALife 0.45.
- GK-5: intel-1 replicate: the GK-1 sign (ρ < 0) in ≥ 4/5 worlds. ALife 0.5.
- SP-1: rwsplit end bsp < −2 × marker p95 (bsp sd 0.1 vs marker 0.05) in ≥ 7/10 (selection lowers the baseline
  rate). ALife 0.4.
- SP-2: livesplit bsp falls in ≥ 7/10 AND livesplit mean Δη > live mean Δη (paired; the η fall is relieved once
  the baseline has its own rate). ALife 0.35.
- Reading: SP-1 + SP-2 HIT → the H-up / η-down pattern is re-allocation away from the baseline. Otherwise the KE
  reading is dropped.

Order: grid rows M, then L, then S, then split, ahead of every not-yet-started queued job (project lead).

## Addendum (11-28, after GK-2 MISS; project lead: nice-to-have, idle slots only): crossover cells at delay U[10,12]
Arms g0dX, g4dX (AMD, `_r11g`, 10 worlds), queued last.
- GKX-1: g0dX dlog(eta*H) mean > 0 (selection for plasticity still present at delay 10-12). ALife 0.45.
- GKX-2: g0dX - g4dX paired > 0 with CI lower bound > 0 (blocking visible where selection exists). ALife 0.4.

## Amendment 2 (11-29 ~03:05, before any GKX run): one seed per world
Per E-48, the crossover cells run as 10 independent one-world processes per cell (tags `_gx0`..`_gx9`, `--worlds 1`),
all on the amd-2 (AMD class; K0 / K4 paired by tag). GKX-1 / GKX-2 are otherwise unchanged and stay EXPLORATORY.
GKX-2's CI is a bootstrap over the 10 independent seeds.
