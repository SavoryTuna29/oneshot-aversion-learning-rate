# Red-team review: paper v2, ┬º9 addendum (150-generation runs)

## Verdict: **publishable after fixes**

The scoring itself holds up. I ran a copy of the frozen scorer against the shipped data, and it reproduces every pre-registered number exactly, as does `reproduce_numbers.py` section G. The primary miss is reported as a miss.

The problems are in the interpretation:
- The prose in ┬º9, the abstract bullet and ┬º5 claims a plateau ("levels off", "stalls") that the data don't show.
- Two of its findings are the same fact read two opposite ways.
- The explanation given for the jump in Figure 5 is wrong in a way that matters.
- The paper says it reads the result "as pre-registered", but it doesn't.

## MAJOR issues

**1. Growth of the gap and convergence of D are the same number, presented as opposite findings.** The arms in a tag share founders. So D(g) = log(1 + K┬╖n) ΓêÆ gap(g) holds almost exactly. Check at generation 150: log(1 + 4┬╖0.586) ΓêÆ 0.697 = 0.510, against D150 = 0.504 (S). At M: log(1 + 4┬╖0.677) ΓêÆ 0.511 = 0.80, against 0.796.
- That makes "the dampening persists and grows" (paper.md:523, "What it does show") and "D shrinks toward a common step" the same observation.
- The fixed-step account *predicts* a growing ╬▒ gap, toward about log(1 + 4┬╖0.53) Γëê 1.1 at S.
- So paper.md:523 is presented as evidence for the one-shot account, but it is exactly what the null predicts.
- The abstract (paper.md:40ΓÇô42) states "gap grows" and "converges only partly" as two separate results.
- The identity needs to be stated. paper.md:523 needs to be removed or reframed.

**2. "Levels off" and "stalls" claim a plateau from non-significant changes, and the uncosted arm doesn't support it.**
- **The gap at M:** it rose +0.068 over generations 46ΓåÆ100 and +0.047 over 100ΓåÆ150. Per generation that is 0.0013 vs 0.0009, so no visible slowing. The paper's own CI for the 100ΓåÆ150 change is [ΓêÆ0.09, +0.15] (paper.md:504).
- **The gap at S:** it does slow. But an OLS slope over generations 100ΓÇô150 (my own analysis) gives +0.066 per 50 generations [ΓêÆ0.00, +0.14], which is borderline.
- **D for the uncosted arm, regular log rows only (the shutdown row dropped):**
  - S: 0.489 (gen 100) ΓåÆ 0.456 ΓåÆ 0.444 ΓåÆ 0.441 (gen 146). The slope is ΓêÆ0.062 per 50 generations [ΓêÆ0.14, +0.008], so D is still drifting down.
  - M: 0.854 ΓåÆ 0.804 (gen 100) ΓåÆ 0.766 (gen 146). The decline is about the same before and after generation 100, so "falls mostly before generation ~100" (paper.md:506) is false at M.
- **Only the costed arm clearly flattens** after generation ~90.
- **The visible "stop" partly comes from the shutdown-row artefact** (issue 3). The 125ΓåÆ150 uptick in [G.post.D_at_genΓÇª] is 0.758ΓåÆ0.796 at M and 0.468ΓåÆ0.504 at S.
- **Affected text:** paper.md:41 ("then levels off"), :317 ("partial convergence that then stalls"), :503 and :518 ("then stop converging"). These must become "slows at S; no detectable change at M at n = 10".

**3. The Figure 5 / "single-row noise" explanation is wrong: the problem is a one-way bias in the last log row, not epoch-phase noise.**
- The run loop exits when mean generation reaches 150 and then writes one extra row at an arbitrary step (`repro/sim/j2live.py:332,350`). For example, `t_end` = 17489 in g4dM_lg0/config.json.
- Every regular row is written before the step at t % 200 == 0 (`j2live.py:333ΓÇô334`), so 50, 100 or 150 steps after a reset. Counts reset at t % 150 == 0 and decay 2% per step (`repro/sim/sim2.py:832ΓÇô835`).
- **Regular rows show no phase effect.** Over about 2,700 rows after generation 30, n by phase (0 / 50 / 100) was 0.530 / 0.527 / 0.530 in g4dS and 0.630 / 0.645 / 0.636 in g4dM.
- **Only the shutdown row can land just after a reset.** Final rows with phase Γëñ 13 had n raised by +0.06 to +0.27 over the preceding rows (examples: phase 1 +0.27, 2 +0.27, 4 +0.20, 6 +0.17, 10 +0.19). Rows with phase above about 40 showed roughly zero excess.
- **Effect on n:** mean n in the final row is 0.586 vs 0.53 for regular rows (g4dS), and 0.677 vs 0.64 (g4dM). The paper's [G.post.nov_at_gen46/150] "rise" in n is therefore mostly artefact.
- **This biases the frozen D150 upward.** That pushes LR-2 toward a miss and LR-3 toward a hit.
- **What needs to change:**
  - The caption (paper.md:483ΓÇô484) and bullet (paper.md:512ΓÇô513) describe this as phase dependence of "a single log row", which is false for regular rows.
  - The caption says only panel (c) jumps, but (d) also ticks up at generation 150 (0.76ΓåÆ0.80).
  - The text must name the real mechanism and say which way the bias runs.

**4. The window readout's "would have passed LR-2" depends on which readout is chosen** (paper.md:515). I tried other artefact-free readouts for uncosted M (|D46| ΓêÆ |D150|):

| Readout | Result |
|---|---|
| Last regular row (drops the shutdown row) | +0.085 [ΓêÆ0.012, +0.171] ΓÇö **fails** |
| Windows 46ΓÇô56 / 140ΓÇô150 (both trailing) | +0.075 [ΓêÆ0.013, +0.161] ΓÇö **fails** |
| Symmetric windows of various widths | pass, with lower bounds +0.006 to +0.036 |
| Paper's windows 41ΓÇô51 / 140ΓÇô150 | +0.086 [+0.008, +0.161] ΓÇö passes |

- The paper's window is also asymmetric: centred on generation 46, but one-sided at 150.
- Reporting the frozen miss is correct. But the sentence that the window "would have passed" invites the reader to discount it, while a simpler artefact-free readout still misses.
- Either report the alternatives or drop that sentence. The honest summary is: "D shrinks at M by about 0.06ΓÇô0.09 (about 10% of D46); whether that clears zero depends on the readout."

**5. The "Reading, as pre-registered" paragraph is not the pre-registered reading, and the deviation isn't disclosed.**
- prereg/p1_longrun.md:24ΓÇô25 says: "LR-2 miss ΓåÆ the difference is not shrinking: evidence against the null at this horizon. Mixed ΓåÆ reported as such." The LR-2-miss branch is stated explicitly. "Mixed" covers the cases the prereg doesn't list.
- paper.md:496ΓÇô498, under the heading "as pre-registered", instead says "not shown to shrinkΓÇª The result is mixed." The abstract (paper.md:42ΓÇô43) says "still not settled".
- The softer reading may well be scientifically better, since S hit and both costed tests hit. But it is a deviation from the registered decision rule. It has to be labelled as one, with the pre-registered conclusion ("evidence against the null at this horizon") quoted alongside.

**6. The abstract states "stays clearly above [the K = 0 rate]" as fact, but the paper admits elsewhere that D's zero point is arbitrary.**
- By the identity in issue 1, D150 = 0 if the effective n is 0.25 at S or 0.17 at M.
- paper.md:521ΓÇô522 concedes that n's summary (the mean over both cue types) is unvalidated.
- Yet paper.md:42 ("stays clearly above it"), paper.md:507ΓÇô508 ("1.6├ù and 2.2├ù") and the LR-3 interpretation present the sign and size of D as findings.
- The abstract needs the caveat, or the claim should be reduced to "D shrinks / doesn't".

## Minor issues

1. **"It is K = 0 that moves"** (paper.md:509) holds only for the uncosted arm.
   - In the costed arm, where convergence was actually detected (LR-4), K = 4 contributes as much as K = 0: ╬ölog ╬▒ = ΓêÆ0.095 vs +0.141 at S, and ΓêÆ0.16 vs +0.11 at M.
   - "The costed K = 4 arm keeps falling" (paper.md:510ΓÇô511) is false after generation ~90: ΓêÆ0.244 ΓåÆ ΓêÆ0.256 at S, ΓêÆ0.415 ΓåÆ ΓêÆ0.411 at M.
2. **Two bullets contradict each other:** paper.md:504 says ╬▒ at K = 0 doesn't change clearly over 100ΓÇô150, while paper.md:509 says it "keeps rising".
3. **"30ΓÇô67 minutes per run"** (paper.md:524) is the 5thΓÇô95th percentile (29.4ΓÇô66.6), presented as if it were the range. The actual range is 21.9ΓÇô71.7 minutes.
4. **Numbers with no direct source label:**
   - 1.6├ù and 2.2├ù (derived from D; arithmetic is fine).
   - "+0.521 and +0.389 in the main grid" (paper.md:502). These match [A.gap_K0-K4[S/M]] but aren't labelled.
   - "about an hour before any run finished" (paper.md:469). The shortest run was 21.9 minutes, so this depends on queue order, which no shipped scheduler log shows.
5. **The timing disclosure (paper.md:467ΓÇô470) can't be checked from the package.** No scheduler log or registration-time hash is shipped, and prereg/README.md says registration hashes "do not apply to these copies". The disclosure is plausible and internally consistent: the prereg says the scorer was written before any output was opened, not before the runs.
   - The prereg heading says "Registered before any run", but the hash was taken 34 seconds after the first run started. Only the file save came first. Reword the heading.
   - The scorer docstring cites `designs/p1_longrun_prereg.md` and reads `runs/j2live`. It isn't runnable from the package without editing; the README discloses this for the other scorers but not specifically for this one.
6. **LR-3 doesn't name an arm** (prereg:22; paper.md:370). Reading it as the uncosted arm (it sits between LR-2 and LR-4) is reasonable, and the costed arm also excludes 0 (paper.md:493ΓÇô494). The ambiguity doesn't change the outcome and is handled honestly. Still, the ┬º6.1 row should say "uncosted (costed also excludes 0)".
7. **Figure 5:**
   - The bands are ┬▒1.96 SE with n = 10. That should be a t-multiplier (2.26), so the bands are about 13% too narrow.
   - Panels (c, d) are clipped at 1.2. D starts at log 5 = 1.61 because n = 1 for founders, so the clipping hides that most of D's early fall is n settling ecologically, not evolution.
   - The generation-150 point in all panels comes from the shutdown row (issue 3).
   - The caption should say the bands are pointwise and unpaired in (a, b).
8. **`--diag 1` was registered, but no diag.csv is shipped** for the `_lg` runs. This is trivial but technically incomplete.
9. **┬º6.4 (paper.md:407ΓÇô408)** now says 188 of 200 third-class replication runs have finished but none has been scored. It is fine to defer them, but the paper should say when they will be scored, so the choice of what to report can't depend on looking at them.
10. **"Nine rowsΓÇª missed"** (paper.md:45) is consistent with v1's eight plus LR-2. That checks out.

## Task 1 tally (numbers vs `reproduce_numbers.py` output)

All ┬º9 table values, the costed D150 values, the generation-46 replication, the 100ΓÇô150 changes, the ╬▒ trajectories (+0.60ΓåÆ+0.74, +0.38ΓåÆ+0.49, +0.09ΓåÆ+0.04, ΓêÆ0.01ΓåÆΓêÆ0.02) and the window values match to rounding. So do the abstract's +0.70 and +0.51.

Mismatches:
- "30ΓÇô67 min" is a percentile range, not minΓÇômax.
- Three derived numbers have no source label (minor 4).

I wrote all the analysis scripts used above to `<local path>`; I didn't edit anything in the working copy. The main ones are `ph.py` (novelty by phase), `fin2.py` (shutdown row vs phase), `mv.py` (window readouts) and `dtraj.py` (D trajectory without the shutdown row).
