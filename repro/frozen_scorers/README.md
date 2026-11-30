# Frozen scorers for the control experiments

These are the scorers as frozen with the control pre-registration (`../../prereg/p1_controls.md`), kept for provenance.
They read the research notebook's run folder (`runs/j2live/`), not `../data/`; `../reproduce_numbers.py` re-derives
the same numbers from `../data/` (section F) and adds the corrected steps-per-generation measure.
- `p1c_score.py`: C1/C2 gate (frozen definition steps/gen = t_end / 46, which is wrong for runs that went extinct).
- `p1c_c2a_covariate.py`: the C2-a fallback regression, written after C2-a was scored; it fits both K = 0 Δlog α
  (the pre-registered outcome) and the K0 − K4 gap.
- `p1c_score_rep3.py`: scorer for the frozen replication on a third CPU class (still running; not yet reported).
