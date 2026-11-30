# r13 panel follow-ups (ALife, cheap CPU). Registered before any run

2. **One-seed-per-world replicate of live vs livesplit:** j2live, `--worlds 1`, tags `_ls0`..`_ls9`; seeds 0–4 on
   intel-1, 5–9 on amd-1 (pairs within a class). This decides whether "about half of η's fall via the baseline" can be
   quoted. The iso-cost trade-off (the η·|H| cost) is the panel's leading explanation of the remainder.
## Predictions
- **R13-2a (primary, item 2):** paired Δlog η livesplit − live > 0 with bootstrap CI lower bound > 0, over 10
  independent seeds. ALife 0.55.
- R13-2b: relief fraction (mean livesplit − mean live) / |mean live Δlog η| in [0.25, 0.75] ("about half").
  ALife 0.4.

## Addendum (11-29 ~03:45, before running): matched mutation scales (the remainder of eta's fall)
In live, eta mutates with sd 0.1 (log) and H with sd 0.05 (about 0.05 log near H = 1). On the eta*|H| iso-cost ridge,
this asymmetry could bias drift. Arm live_mm: eta sd 0.05; all else as live. Paired with live, one seed per world,
tags `_mm0`..`_mm9`, all on the amd-2 (AMD); both arms run there.
- R13-5: paired dlog eta live_mm - live > 0 with bootstrap CI lower bound > 0 (eta falls less with matched mutation).
  ALife 0.3.
- R13-6: mean dlog eta live_mm < -0.05 (eta still falls: mutation asymmetry is not the whole remainder). ALife 0.65.

_Extract: this registration file also covered experiments that are not part of this paper; only this paper's items are reproduced above, verbatim apart from machine names._
