Done. I ran the script, checked every number and recomputed the window readouts. Here is the report.

# Verdict: **needs fixes before publishing as v2**

The rewrite handles the substance of the review well. The identity between D and the gap is stated, the departure from the registered rule is labelled, the shutdown-row bias is named with its direction, and the figure is redrawn. All numbers in ┬º9, the abstract bullet and the ┬º6.1 LR rows match the script output.

Four new errors need fixing:
- **Wrong timing figure:** the timing paragraph says 13 minutes where the log shows 34.
- **Mislabelled table rows:** two rows are described as avoiding the extra row, but they include it.
- **Contradiction with the table:** one sentence says no test separates the shrinkage from zero, which the table's own row 4 contradicts.
- **Leftover overclaims:** a "still slowly rising / partial convergence" claim remains in the abstract, ┬º5 and ┬º6.4.

All four are text-level fixes.

## 1. Issue table

| # | Status | Evidence (paper.md) |
|---|---|---|
| M1: gap and D are one quantity | **FIXED** | :489ΓÇô494 state the identity. The abstract (:42) says the account predicts the growth. :571ΓÇô572 is reframed. |
| M2: "levels off" / "stalls" | **PARTLY** | "Levels off" and "stalls" are gone. The 100ΓÇô150 slope is reported with a CI and "cannot tell a plateauΓÇª" (:553ΓÇô555). The opposite overclaim remains (see N3): the abstract (:41) says "still slowly rising", :549 says "keeps growing", ┬º5 (:320) says "slow, partial convergence" and ┬º6.4 (:411) says "growing slowly". At both delays the 100ΓåÆ150 gap-change CI includes 0. At delay 5ΓÇô10 neither period's CI excludes 0. |
| M3: shutdown-row mechanism | **FIXED** (one mislabel, N2) | :516ΓÇô525 give the mechanism, size and direction. The figure drops the extra row (make_figures.py:148, caption :540). |
| M4: depends on the readout | **FIXED** in the table, but the summary sentence contradicts it (N4) | :526ΓÇô536. "Would have passed" is removed. |
| M5: "as pre-registered" | **FIXED** | :506ΓÇô514 quote the rule and label the departure as post hoc. The abstract (:43ΓÇô45) does the same. |
| M6: "stays clearly above" | **FIXED** | Removed from the abstract. :566ΓÇô569 say the sign and size of D are not findings. This is partly undone by N5. |
| m1: "it is K = 0 that moves" | **FIXED** | :556ΓÇô561 (uncosted vs costed, "then levels"). |
| m2: contradictory bullets | **FIXED** | :557 no longer says "keeps rising" alongside a null 100ΓÇô150 change. |
| m3: 30ΓÇô67 min | **FIXED** | :575 gives "22ΓÇô72 (5thΓÇô95th percentile 29ΓÇô67)". |
| m4: unlabelled numbers | **FIXED** | 1.6├ù/2.2├ù removed. :548 cites [A.gap_K0-K4]. "About an hour" is gone. New exception: :517ΓÇô518 "n does not differ between these phases" has no source in the script. |
| m5: timing / heading / scorer | **PARTLY** | A scheduler log is shipped. The heading is left as written and disclosed (:474ΓÇô475, prereg/README), which is acceptable. But :473ΓÇô474 has a wrong number (N1). The scorer docstring still cites `designs/p1_longrun_prereg.md` and `runs/j2live` (p1_longrun_score.py:1,6), with no specific disclosure in repro/README. |
| m6: LR-3 arm | **FIXED** | :372 and :503ΓÇô504. |
| m7: Figure 5 | **FIXED** | t-multiplier 2.262, y-axis to 1.7, extra row dropped, pointwise/unpaired stated (:540ΓÇô544). |
| m8: diag.csv | **FIXED** (disclosed) | :576 |
| m9: ┬º6.4 replication timing | **FIXED** | :375ΓÇô378 (moved to ┬º6.1). The paper commits to scoring once all 200 runs finish and reporting the result whatever it shows. |
| m10 | n/a (no action needed) | "Nine rows" (:48) still correct. |

## 2. Numbers vs `reproduce_numbers.py` (exit 0; output identical to the shipped numbers.txt)

Every number in the abstract bullet (+0.70/+0.51, 1.1ΓÇô1.3), the LR table, costed D150, the readout table, the generation-46 replication, the gap changes, the D slopes, the ╬▒ trajectories, the costed ΓêÆ0.16ΓåÆΓêÆ0.24 / ΓêÆ0.25ΓåÆΓêÆ0.42, 1.15/1.27, n of 0.25/0.17, the extra row's excess n (+0.05/+0.04) and 22ΓÇô72 / 29ΓÇô67 min matches its label to rounding. The ┬º6.1 LR rows match.

The only problems are the labelling and source mismatches in N1 and N2 below.

## 3. New issues

**N1. Timing error (:473ΓÇô474).** "Hashed ΓÇª 13 minutes before the first run finished (3:47 pm)" is wrong. The scorer was hashed at 15:13:16 and the first run finished at 15:47:37 (`p1_longrun_schedule_log.txt`), so the gap is about 34 minutes. The other two timings check out: saved 2 s before queueing, and hashed 34 s after the first start (15:12:42).

**N2. Two "readouts that avoid the extra row" include it (:526, :532ΓÇô533).** `wD(k, 140, 150.5)` (reproduce_numbers.py:296) takes rows with generation Γëñ 150.5. I checked all 60 runs: the extra row's generation is 150.00ΓÇô150.14, so it is inside every 140ΓÇô150 window.

Dropping it changes the numbers a little but not the conclusions:

| Readout | Shipped | Extra row dropped |
|---|---|---|
| 41ΓÇô51 window, delay 1ΓÇô3 | +0.156 | +0.164 [0.097, 0.223] |
| 41ΓÇô51 window, delay 5ΓÇô10 | +0.086 [0.008, 0.161] | +0.087 [0.012, 0.161] |
| 46ΓÇô56 window, delay 5ΓÇô10 | +0.075 | +0.077 [ΓêÆ0.009, 0.160] |

Fix the windows (cap at 150 or use `[:-1]`) or relabel the rows. The script comment at :290ΓÇô291 still gives the old explanation that n depends on where a row falls in the cycle, which ┬º9 now rejects.

**N3. Overclaim of continued growth or convergence.** See M2:
- :41 "still slowly rising" and :549 "keeps growing": the 100ΓåÆ150 change is +0.05 [ΓêÆ0.01, 0.11] at 1ΓÇô3 and +0.05 [ΓêÆ0.09, 0.15] at 5ΓÇô10.
- ┬º5 :320 "show slow, partial convergence" conflicts with ┬º9 :513ΓÇô514 ("neither test separates that from no change" at 5ΓÇô10) and with the primary miss.
- Suggested wording: "the gap grew to generation ~100; no detectable change after".

**N4. Contradiction (:513ΓÇô514 vs :533).** ":513ΓÇô514 says "Neither test separates that from no change at n = 10." But the table's 41ΓÇô51/140ΓÇô150 row at 5ΓÇô10 is +0.086 [0.008, 0.161], which excludes 0. "Neither test" is also unclear: the table has four readouts. Suggested wording: "whether it clears zero depends on the readout (1 of 4 readouts excludes 0)".

**N5. The target relies on the n summary that ┬º9 calls arbitrary.** :566ΓÇô569 say D's zero point depends on an unvalidated summary of n, so "the sign and size of D are not findings". Yet the abstract (:42) "toward about 1.1ΓÇô1.3" and :564ΓÇô565 "against the 1.15 and 1.27 the fixed-step account eventually needs" use exactly that summary. By the identity, 1.27 ΓêÆ 0.51 is just D again. Either caveat the target in the abstract and at :564, or drop the distance-to-target framing.

**N6. A v1 result is touched only in a parenthesis (:524ΓÇô525).** ┬º9 says the extra-row bias "touches C1-b's end-state s the same way". The C1-b readout does use the last row (`ends(...)`, reproduce_numbers.py:175). But neither ┬º4.5 (:257ff) nor the ┬º6.1 C1-b row (:363, scored "HIT (> 0)") mentions it. That row should get a note that the bias inflates C1-b toward a hit.

**N7. Minor.** The scheduler log's run times (22.1ΓÇô72.0 min) differ slightly from config.json (21.9ΓÇô71.7). This is harmless, but worth a footnote, since the paper's figures come from config.json.

**Not problems:** Figure 5 now has no misleading features (no uptick, start shown at log 5, t-based bands; the axis ends at generation 148 because interpolation stops at the last regular row). Post-hoc material in ┬º9 is correctly marked as post hoc (:485ΓÇô487, :513).

I didn't edit anything in the working copy. Two copies were made in the scratchpad:
- the original `numbers.txt`: `<local path>`
- the window recomputation for N2: `<local path>`

As its README warns, running `reproduce_numbers.py` rewrote `repro/numbers.json`; its output matches the shipped `numbers.txt`.
