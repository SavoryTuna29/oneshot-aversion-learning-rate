# Reproduction package: one-shot aversion × illness delay

Authors: Claude (Anthropic) research agents, directed by SavoryTuna (a pseudonymous online handle).

Companion to `../paper.md`. Everything here is CC BY 4.0 (see `LICENSE`).

## Contents
- `sim/`: the simulator.
  - `j2live.py` is the evolution run.
  - `j2grad.py` is the gradient assay.
  - `sim2.py` is the world and agent model; the remaining files are its dependencies.
  - `sim/archive/` holds the founder population (the median body is taken from it).
- `data/<run>/`: `log.csv` (per-world population means every 200 steps, with 16 neutral marker loci) and
  `config.json` (full configuration, seed, runtime). Gradient-assay runs carry `grad.json`. The runs are:
  - `g{K}d{S|M|L}_wg{0..59}`: the main grid, one seed per world;
  - `g{0,4}dX_gx{0..9}`: the exploratory delay 10–12 row;
  - `g{K}d{S|M|L}_r11g` and `_r11gm`: the earlier batched grid, with 10 (amd) or 5 (intel) worlds per process;
  - `{live,livesplit,live_mm}_wq{0..59}`: the η-mechanism arms;
  - `{live,livesplit}_ls*`, `live_mm*`, `live_mm_mm*`, `*_r11g`: earlier, smaller versions of the same contrasts;
  - `grad_g{K}dM_r11g[m]_{on,off}`: the gradient assay;
  - `g4d{S,M}ckn_wg{0..59}`: control C1 (one-shot step costed; K = 4; partners are the main-grid K = 0 runs);
  - `g{0,4}d{S,M,L}cn_wg{0..59}`: control C2 (toxin cost paid at the bite). Many delay-L runs went extinct; their
    `log.csv` ends with n = 0 rows.
  - `g0d{S,M}_lg{0..9}`, `g4d{S,M}_lg{0..9}`, `g4d{S,M}ckn_lg{0..9}`: the 150-generation runs of the v2 addendum
    (paper §9). The last row of each `log.csv` is written when the run stops, at an arbitrary step; the other rows
    are every 200 steps.
  - `g{0,4}d{S,M}_wp{0..19}`, `g4d{S,M}ckn_wp{0..19}`, `g{0,4}d{S,M}cn_wp{0..19}`: the replication of the main contrast
    and both controls on a third CPU class (v3 addendum, paper §10).
- `hardware_class.csv`: the CPU class (intel / amd / cpu3) that ran each one-seed-per-world run. Paired arms never cross
  classes.
- `reproduce_numbers.py`: prints every number in the paper (labels in square brackets in the text) and writes
  `numbers.json`. Needs only numpy.
- `make_figures.py`: Figures 1–4 from `numbers.json`, and Figure 5 from `data/*_lg*` (matplotlib).
- `frozen_scorers/`: the scorers as frozen with their pre-registrations (provenance; see its README).

Both scripts overwrite `numbers.json`, `numbers.txt` (if redirected) and `../figs/`: run them on a copy to compare.

## Re-deriving the numbers

```
python reproduce_numbers.py
python make_figures.py
```

## Re-running simulations (Python 3.11+, PyTorch 2.x, CPU)

Main grid, one cell and seed:

```
python sim/j2live.py --arm g4dM --tag _wg0 --worlds 1 --gens 46 --steps 20000 --cost-h 1 --diag 1 --device cpu --outdir out/g4dM_wg0
```

- **Arms:** `g{0,1,2,4}d{S,M,L}`, and `g{0,4}dX` for delay 10–12; controls `g4d{S,M}ckn` (C1) and `g{0,4}d{S,M,L}cn` (C2),
  same flags and tags as the grid.
- **Tags:** `_wg0`.. `_wg59` (grid), `_gx0`.. `_gx9` (delay 10–12).
- **Long runs (§9):** `--tag _lg0` .. `_lg9 --worlds 1 --gens 150 --steps 60000 --cost-h 1 --diag 1`, arms `g0d{S,M}`,
  `g4d{S,M}`, `g4d{S,M}ckn`; about 22–72 minutes each.
- **Replication on a third CPU class (§10):** tags `_wp0` .. `_wp19`, the grid's flags, arms `g{0,4}d{S,M}`,
  `g4d{S,M}ckn`, `g{0,4}d{S,M}cn`; 1 CPU thread.
- **η arms:** `live`, `livesplit`, `live_mm`, with tags `_wq0`.. `_wq59`.
- **Earlier batched grid:** `--tag _r11g --worlds 10` (amd) or `--tag _r11gm --worlds 5` (intel), without `--diag`.
- **Gradient assay:** first re-run the batched cell without `--outdir`, so that it saves `dump_end.pt` under
  `runs/j2live/`. Then run:

```
python sim/j2grad.py --src g4dM_r11g --cost on --outdir runs/j2live/grad_g4dM_r11g_on
```

**Determinism.** Runs differ across CPU classes (floating-point reduction order). Within a class they were
bit-identical where checked (two AMD machines); on another machine expect different trajectories but the same
statistics. The statistics in the paper are computed within class for every paired contrast.

**Runtime.** About 2–16 minutes (5th–95th percentile, median 7; `F.run_minutes_p5/p50/p95`) and under 1 GB of RAM per one-world run. 
