## Verdict: **publishable as v3** (three wording fixes recommended, none blocking)

Every number and bracket label I checked matches the script output. All 4 MAJOR issues and 7 of the 8 minor issues are fixed. Minor 6 (the scorer's first line) is only partly fixed. The new text agrees with the schedule log. The new problems are small wording errors.

**Reproduction.** `python reproduce_numbers.py` finished with exit code 0. Its output is byte-identical to the shipped `repro/numbers.txt`, and the regenerated `numbers.json` is identical to the shipped one.

## Task 1: per-issue table

| Issue | Status | Evidence |
|---|---|---|
| Uncited numbers (60/60; the 6.1 rows) | FIXED | `paper.md:654` cites [A.gap_K0-K4_pos]; `paper.md:387-389` now carry [H.*] tags. |
| Scorer README should explain the NaN/False lines | FIXED | `repro/frozen_scorers/README.md:12-13`; `paper.md:647-648` |
| **M1** "same results" / post-hoc reading | FIXED | `paper.md:54-55` ("Post hoc ΓÇª up to about 0.1 are not excluded"); `paper.md:660-662` (no equivalence margin, ten comparisons, intervals run narrow). "Same results" is gone. |
| **M2** "does not depend on seeds/CPU" | FIXED | `paper.md:50-51`, `631-632` and `673-677`: one machine, same code, "closer to more seeds than to an independent hardware test". |
| **M3** registration timing and provenance | FIXED (by disclosure), wording nit below | The four finished runs are named (`paper.md:612`, `prereg/README.md:30`, `p1_controls.md:165`). The 6.1 paragraph is qualified (`paper.md:394-395`). The full scorer hash is published (`prereg/README.md:28`) and so is the commit ID fcf7cef (`p1_controls.md:165`). The notebook-only provenance is stated (`paper.md:614-615`). The heading "FROZENΓÇª ~12:20" (`p1_controls.md:109`) is left as written, with the correction recorded below it. |
| **M4** commit change, anomalous runs | FIXED | The deviation is now in the prereg file (`p1_controls.md:162-174`). The six runs are named and match the log start times at lines 7-15. "No bit-identity rerun" is stated (`paper.md:619-620`). The thread setting is stated as unverified (`paper.md:624-625`). The suspensions are explained (`paper.md:621-623`), and a result without `_wp0` is reported (`paper.md:663-665`). |
| m1 C1-b caveat in its row | FIXED | `paper.md:389` |
| m2 main contrast in the abstract | FIXED | `paper.md:50-53` now says "both controls" and gives only the registered numbers. The uncosted contrast is marked post hoc at `paper.md:651`. |
| m3 reached generation 46 | FIXED | `paper.md:645-646`; `H.all_S/M_runs_reached_gen46 True` |
| m4 bootstrap details | FIXED | `paper.md:660-662` |
| m5 "one machine" in the abstract | FIXED | `paper.md:50` |
| m6 scorer docstring | PARTLY | `p1c_score_rep3.py:1` still names `p1c_score.py` and a `designs/` path. The edit is disclosed (`paper.md:609-610`, scorer README) but not corrected. This is cosmetic. |
| m7 maximum wall time | FIXED | `paper.md:622` [H.run_minutes_max] |
| m8 C1-c | FIXED | `paper.md:655-656` |

## Task 2: numbers against the script output

**┬º10, the abstract and the 6.1 rows.** These all match H, F and A, and every bracket label exists in the output:
- C1-a, C2-b and C1-b, for both the replication and the main grid.
- The uncosted gap, 0.546 / 0.392 against 0.521 / 0.389.
- 20/20 seeds in every contrast.
- C1-c, 0.205 / 0.297.
- The largest difference, ΓêÆ0.043 [ΓêÆ0.100, 0.012]. It is the largest of the 10 in absolute size.
- Steps per generation, 157 / 130.
- Wall times: maximum 211.3 minutes, median 5.1.
- Without `_wp0`: 0.753, 0.565, 0.395 at 1ΓÇô3 and 0.685, 0.462, 0.568 at 5ΓÇô10, every lower bound ΓëÑ 0.36.

**The new section-H lines are computed correctly** (`reproduce_numbers.py:401-409`):
- `H.run_minutes_max` takes the maximum over the `minutes` field of the `config.json` files.
- `H.runs_over_15_minutes` returns exactly the four suspended `_wp0` runs. The fifth suspended run, g4dM_wp16, was suspended for only 11 seconds (log lines 347-349), so it rightly does not appear.
- `H.all_S/M_runs_reached_gen46` uses `last_gen` over all 200 `_wp` runs, which are all delay S or M.
- `H.post.without_wp0.*` reuses `c1` and `c2` with `range(1, 20)`, so it uses the same pairing and exclusion rule as the main scores.

**Independent checks:**
- `_wp0` is the largest C2-b value at both delays (0.682 and 0.820), as `paper.md:664` says.
- The total is 22.6 CPU-hours.

## Task 3: consistency of the new text

These all agree with each other and with the schedule log:
- **Hash timing.** The scorer was hashed at 12:09:33 and the first run started at 12:09:57 (log line 7), 24 seconds apart.
- **Runs finished by 14:44.** The four named runs finished at log lines 11, 13, 16 and 21, all before 14:44. No other run finished before 15:47.
- **Earlier-commit runs.** The six runs started at log lines 7-15. No run started between 12:19:40 and 15:36:58, which fits the hold "12:20ΓÇô15:36" in `p1_controls.md:171`. The other 194 runs all start after the 14:44 commit of fcf7cef.
- **Suspensions.** The log has five: four `_wp0` runs (lines 17-33) and g4dM_wp16 (line 347). The paper, `p1_controls.md` and the README all say the same.
- **Wall times.** Netting out the suspended time leaves running times in line with each arm's median (for example, g4dMckn_wp0 ran about 2.9 minutes against a 3.2 median).
- **Commit contents.** The files listed as changed between the commits include none of the simulator's modules (sim2, j2live, expR, f1_crossing, r9_arena).
- **v2 count.** "188 of 200" at `paper.md:392` matches `paper_v2.md:380-381`.

## Task 4: new problems

1. **"15ΓÇô20% of an effect" is wrong for C1-c** (`paper.md:662`). The C1-c differences reach 0.092 on an effect of 0.297 at 5ΓÇô10 (31%), and ΓêÆ0.058 on 0.205 at 1ΓÇô3 (28%). Fix: say "up to about 30% for C1-c", or limit the claim to C1-a, C2-b and C1-b.
2. **"The predictions were registered 24 s before the first run started (scorer hashed)"** (`paper.md:56`) overstates. Only the scorer was hashed; the prediction text was not committed until 14:44. Fix: write "written" instead of "registered", or "registered (scorer only) 24 s before".
3. **The hash file's name is unexplained.** It is `cpu3_blocks_1220.sha256` (`p1_controls.md:163`), and its "1220" matches the heading time that the text says is wrong. Fix: add one clause explaining the name.
4. **A deviation is missing.** g0dS_wp0 was taken over mid-run by a restarted scheduler (log lines 3, 8, 11). Only the log header mentions this; neither ┬º10 nor the deviation list in the prereg file does. Its wall time (5.28 minutes) is normal, so this is cosmetic.
5. **Nits:**
   - The main-grid C1-c values at `paper.md:655-656` have no [F.C1c.*] tag.
   - At `prereg/README.md:31`, the log file name is put in parentheses after "recorded at the end of p1_controls.md", which reads as if the deviations are in the log.
   - The abstract's "none opened" (`paper.md:57`) is a notebook-only claim; the qualifier that it cannot be checked appears only in ┬º10.

I ran the script in place. The `numbers.json` it rewrote is byte-identical to the original, so nothing in the package changed.
