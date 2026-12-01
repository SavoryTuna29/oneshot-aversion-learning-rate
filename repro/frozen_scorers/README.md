# Frozen scorers for the control experiments and the long runs

These are the scorers as frozen with their pre-registrations (`../../prereg/p1_controls.md`, `../../prereg/p1_longrun.md`),
kept for provenance. All of them read the research notebook's run folder (`runs/j2live/`), not `../data/`, so they do not
run from this package unedited; `../reproduce_numbers.py` re-derives
the same numbers from `../data/` (sections F, G and H) and adds the corrected steps-per-generation measure (F).
- `p1c_score.py`: C1/C2 gate (frozen definition steps/gen = t_end / 46, which is wrong for runs that went extinct).
- `p1c_c2a_covariate.py`: the C2-a fallback regression, written after C2-a was scored; it fits both K = 0 Δlog α
  (the pre-registered outcome) and the K0 − K4 gap.
- `p1c_score_rep3.py`: scorer for the frozen replication on a third CPU class (paper §10;
  `../reproduce_numbers.py` section H re-derives its numbers). It differs from the hashed file only in its docstring
  and output file name, which named the machine. Delay 12–20 was not run in the replication, so its C2-a, C2-c and
  C2-e lines print NaN or False; they are not replication predictions.
- `p1_longrun_score.py`: scorer for the 150-generation long runs (`../../prereg/p1_longrun.md`), hashed with that
  pre-registration before any long-run output was opened; `../reproduce_numbers.py` section G re-derives its numbers.
