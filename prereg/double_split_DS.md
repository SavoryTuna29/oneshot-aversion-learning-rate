# r12 double split: does the one-shot term account for the rest of η's fall in live? Registered before any run

**Background (facts).**
- Grid M row: H rises at every K; η falls more as K grows (live K4: Δlog η −0.207).
- Split-rate control: giving the baseline (rwa0) its own rate relieves about half of that (livesplit Δlog η −0.091;
  paired Δη +0.030 [+0.003, +0.053]).
- HYPOTHESIS (G20): the remainder is the one-shot update, which also learns at η (dw −= G·H·η·K·y·e·xl).

**Manipulation (sim2 `rw_os_split`).** The one-shot update learns at η·exp(osp), with osp = hebb2[2,6,5] an evolvable
log-ratio (founders 0, sd 0.1). The cue weight keeps η·H. The cost is unchanged (η·|H|), so the one-shot rate carries no
direct cost. Flag off is bit-identical (test_r12_rw_os_split; the flag-on linearity check passes). The full suite was
[line removed for publication: machine scheduling, an unrelated project, or an account name]

**Arms** (AMD, tag `_r11g` so the worlds pair with live, livesplit, rw and rwsplit; 10 worlds; 46 generations):
- liveos: one-shot rate split only;
- liveboth: baseline AND one-shot rates split.

## Predictions (G24: mechanism shaded down)
- **DS-1 (primary):** liveboth mean Δlog η > livesplit mean Δlog η, paired CI lower bound > 0 (decoupling the
  one-shot term relieves more of η's fall). ALife 0.45.
- DS-2: liveboth mean Δlog η ≥ −0.03 (η's fall fully relieved with both channels decoupled). ALife 0.3.
- DS-3: liveos mean Δlog η > live mean Δlog η, paired CI lower bound > 0 (the one-shot channel alone relieves some).
  ALife 0.45.
- DS-4: osp in liveos moves beyond ±2 × marker p95 in ≥ 7/10, sign not predicted. It is cost-free, so it may rise;
  reported as a fact. ALife 0.5.

Reading:
- DS-1 + DS-3 HIT → η is selected down because it drives both the baseline and the one-shot update.
- DS-1 MISS → the remainder is not the one-shot rate.
