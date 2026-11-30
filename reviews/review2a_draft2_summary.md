# Red-team pass A (numbers, statistics, code) on oneshot_delay draft 2

## Verdict: publishable after fixes, not as-is

The fixes below are major and required. The main-grid result reproduces exactly: at delays 1ΓÇô3 and 5ΓÇô10, ╬▒'s rise is lower at K = 4 than at K = 0. The problems are in how the two controls are read, how the pre-registration is reported, and one wrong number at the long delay. If the cpu3 replication (item 5) finished and is still left out, the paper should not be published.

**What I checked:**
- **Reproduce script:** `reproduce_numbers.py` runs cleanly. Its output is byte-identical to the shipped `numbers.txt` and `numbers.json`.
- **Flags-off identity:** I re-ran `g4dM_wg1` for 400 steps on a different AMD machine. The log is bit-identical to the stored run, so turning the new flags off really leaves the simulator unchanged.
- **Hardware pairing:** no seed tag crosses a CPU class, control runs included.
- **Taste leak in C2 (not an issue):** when the toxin is paid at the bite, the agents' taste input turns negative at once. I patched that out and re-ran 4 seeds for 2,000 steps. The trajectories were identical, so it does not matter.
- **Evolving away the C1 cost (not an issue):** agents could in principle dodge the C1 cost by evolving newborn familiarity (f0) upward. They don't; f0 stays negative.

## MAJOR issues

1. **The C1 claim in the abstract contradicts the pre-registration's own rule.**
   - The abstract (l.26ΓÇô27) and ┬º5 (l.277) say the dampening is "not explained by the one-shot step being free" because the gap grows when the step is charged.
   - The pre-registration says the opposite (`prereg_p1_redteam_controls.md:20ΓÇô23`): the null also predicts that ╬▒ falls under costing, so this "cannot by itself refute the null". It calls C1-a a "sanity gate" (l.40).
   - The pre-registered label for a positive C1-b is "**free** amplification" (l.28, l.137). The paper quotes it as plain "amplification" (l.236).
   - A positive C1-b means ╬▒ fell *less* than full rescaling to a fixed step would require. That fits a partial-rescaling version of the free-multiplier account; it does not refute it.

2. **C1-b is close to a built-in identity, and its sign depends on an arbitrary choice.**
   - The novelty factor `nov` is roughly 0.5 by construction. With reliability 1, a toxic bite is always followed by illness, so the toxic cue never gets a "safe exposure" (`sim2.py:839`) and stays fully novel.
   - In the logs `nov` is flat for the whole run (S: mean 0.51, sd 0.009).
   - So C1-b is just the C1-a gap with its sign flipped plus log(1 + 4┬╖0.51) Γëê 1.11: ΓêÆ0.747 + 1.11 Γëê 0.37, against the reported 0.387.
   - The one-shot term acts only on illness steps (`sim2.py:829`). The graded term acts on every step (`sim2.py:790`), yet the cost (`sim2.py:1797ΓÇô1801`) is charged every step.
   - The sign flips with the choice of effective step: weighted by how often the one-shot actually fires, C1-b Γëê ΓêÆ0.75; using the step at illness time, it is even more positive.
   - The cost is about 3├ù the base price of ╬▒, so C1-a and C1-c ("╬▒ falls further") follow mechanically. "Charged the same plasticity cost" (l.27) is inaccurate.

3. **The long-delay steps per generation for C2 (95), the "39%" figure, Fig. 4b and the C2-a "miss" all come from extinct worlds.**
   - Steps per generation is computed as end time ├╖ 46 over all seeds (`reproduce_numbers.py:188`).
   - But 32/60 K = 0 long-delay worlds went extinct at generations 15ΓÇô39, so their end time is the extinction time.
   - Using the generation actually reached gives 127 vs 155 steps (an 18% difference), so **C2-a would pass**. Survivors only gives 114 (27%).

4. **The C2-a fallback analysis was switched after seeing the data, and the paper misdescribes the pre-registration.**
   - The paper says the pre-registration "did not fix the outcome" (l.261ΓÇô263).
   - The pre-registration fixes it as ╬ölog ╬▒ (l.63ΓÇô64), and the script collects it (`reproduce_numbers.py:196`) but never fits it.
   - I fitted it on the same 136 seeds: the long-delay coefficient is **ΓêÆ0.235 [ΓêÆ0.453, 0.004]**, a CI that includes 0.
   - So the pre-registered analysis shows no delay effect beyond generation time. The reported gap regression (ΓêÆ0.744) is a post-hoc choice.

5. **A frozen, pre-registered replication (cpu3, 200 runs) is neither reported nor shipped.**
   - The pre-registration (l.109ΓÇô126) froze it with predictions and committed to reporting a failure "as a failed replication".
   - paper.md never mentions cpu3 or the `_wp` tags, and there are no `_wp` runs in `repro/data`.

6. **The provenance claims overstate the pre-registration.**
   - Line 8 says every experiment was pre-registered "before any output was opened". The paper's own files contradict this:
     - WQ-7 was registered after the batched grid was seen.
     - C2-e (scored HIT at P 0.8) and the n_end < 50 exclusion rule were added after a smoke test showed the long-delay worlds collapsing (prereg l.80ΓÇô88).
     - The C2-a outcome was chosen after the miss.
   - Lines 116 and 251 need the qualifier "after a smoke test".
   - The P values for GK, GR, WQ, R12, R13, DS and SP have no source: only the C1/C2 pre-registration ships.

7. **The headline compares a parameter whose meaning changes with K.**
   - At K = 4 the same ╬▒ gives an illness step up to (1 + K)├ù larger.
   - By the paper's own C1-b, K = 4 learners end with a *larger* effective illness step than K = 0 learners.
   - "Dampens ΓÇª illness-avoidance rate" is true only of the parameter ╬▒ = ╬╖┬╖H, not of how fast illness is actually avoided. The title and abstract should say so.

## Number mismatches
- **l.31 and l.268, "44 of 60 worlds below 50 agents":** 44 counts seeds where *either* arm fell below 50. Per world it is 41/60 at K = 0, of which 32 went fully extinct, and 28/60 at K = 4 (13 extinct). "Nearly collapse" understates outright extinction.
- **l.248, l.259, Fig. 4b, ┬º6.1:** the 95 steps/gen and "39%" are wrong, as in item 3.
- **No source:** the 4.6├ù and 136 figures are derived and correct but not printed by the script. Also unsourced: the ┬º6.1 P values, ICC 0.55 / 2.4├ù, the "11-query search", and the run-time claims.
- **README:** it still says 7ΓÇô20 CPU-minutes (the paper says 1.8ΓÇô16), 720 runs, and "Figures 1ΓÇô3".
- Every other number in the paper matches the script output.

## Minor issues
- Within delay 5ΓÇô10, K = 4 runs take 11% more steps per generation than K = 0 (114.5 vs 103).
- The exclusion requires both arms to survive, which biases which long-delay seeds are kept; give the per-arm extinction counts.
- s_end uses the product of population means, not the mean of per-agent products.
- The regression uses K = 0's steps per generation only. Averaging K = 0 and K = 4 makes the delay 5ΓÇô10 CI include 0.
- C1-b at P 0.5 is badly calibrated: with CIs ┬▒0.02 wide almost anything excludes 0. Keep the pre-registration's "7/8 hits" tally out of the paper.
- The (1 + K) cost form was smoke-tested (`g4dMck1`), although the pre-registration says it "is not run".
- GK-1/5 were registered on batched counts but are scored on the 60-seed re-run.
- The prereg path cited in the paper is wrong, and `p1c_score.py` / `p1c_c2a_covariate.py` are not shipped.
- The pre-registration names hosts (amd-1, intel-1, amd-2); strip them before publishing it.
- l.161: at K = 0, delay 5ΓÇô10, ╬╖ does not fall.

**Draft-1 review:** most points are fixed. Still open: the blanket pre-registration claim on l.8, the unsourced ICC and run-time claims, and the stale README. D2 (the free-multiplier objection) is "addressed" by a control whose reading the pre-registration itself rules out.

The full write-up, with file:line evidence for every point, is in `paper_copy\REDTEAM_REVIEW_draft2_passA.md`.
