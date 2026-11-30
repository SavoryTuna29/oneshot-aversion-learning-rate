# Red-team review, pass A (numbers, statistics, code): oneshot_delay/paper.md, draft 2

Reviewer: independent Claude red-team agent, 2026-11-30. All runs and edits were on the working copy only.

## Verdict: publishable after fixes, not as-is. The fixes are major and mandatory.

The main-grid numbers reproduce exactly, and the short/medium-delay difference in Δlog α is real. The main problems:
- The C1 control cannot carry the claim that the abstract and §5 put on it.
- Two statements about the pre-registration are false or incomplete: the C2-a fallback outcome was switched, and a frozen cpu3 replication goes unreported.
- C2's steps-per-generation number at delay L is computed wrongly, and the C2-a "miss" rests on it.

If the cpu3 replication finished and is left out, the paper should **not** be published.

## What I ran and checked
- `python reproduce_numbers.py` ran cleanly (rc 0). Its output is byte-identical to the shipped `numbers.txt` and `numbers.json`. `make_figures.py` runs.
- **Flags-off identity:** I re-ran `g4dM_wg1` for 400 steps on an AMD machine (not one of theirs) using the shipped code. Rows t = 0/200/400 of `log.csv` are bit-identical to the stored run. With the flags off, the C1 path multiplies by `ck = 1.0` and the C2 path takes the old branch, so control runs and main-grid runs cannot differ for that reason.
- **Hardware classes:** `hardware_class.csv` has all 1,380 one-seed runs. No seed tag crosses a CPU class, controls included. There are 1,486 data folders, matching §8.
- **Possible C2 leak (checked, no effect):** in `cn`, the agent's `io_taste` input `tanh(10·rlast)` turns negative at the toxic bite. I patched the simulator so taste behaves as in the deferred world and re-ran 4 seeds (g0dMcn and g0dLcn, tags _wg1 and _wg2) for 2,000 steps. `rlast` really changed, yet the population and bite trajectories were identical. This is not an issue.
- **f0 escape from the C1 cost (checked, not an issue):** f0 stays negative, so it is clamped to 0, in ckn as in the main grid.

## Number check, line by line (paper.md against reproduce_numbers.py output)

Every bracketed or tabulated number in the abstract, §2–§4 and §6.1–6.3 matches the script, **except**:

| Line | Text | Problem |
|---|---|---|
| 31 | "44 of 60 long-delay worlds fall below 50 agents" | 44 counts **seed pairs** where *either* the K0 or the K4 world ended with < 50 agents (`reproduce_numbers.py:185`). Per world: K0 41/60 below 50, of which **32/60 went extinct (n = 0)**; K4 28/60 below 50, 13/60 extinct. "Nearly collapse" (l. 267) understates outright extinction. |
| 268 | "44 of 60 long-delay seeds fall below 50 agents" (sentence about K = 0) | At K = 0 it is 41/60, and 32 of those are extinct. |
| 248, 259, Fig. 4b | steps/gen at L with the cost at the bite = **95**; "39% fewer" | Wrong quantity. See MAJOR 3. |
| 29 | "about 4.6× shorter" | No label. It is derived (151.8/32.8 = 4.63) and correct, but the script does not print it. |
| 263 | "136 seeds" | No label (60 + 60 + 16). Correct. |
| 303–316 | P values of GK, GR, R12, SP, DS, R13, WQ, GKX | **No source.** Only the C1/C2 pre-registration ships, so none of these P values or prediction texts can be checked. |
| 344 | ICC ≈ 0.55, "2.4× too narrow" | No source (disclosed). |
| 383 | "11-query search" | No source. |
| README:57 | "7–20 CPU-minutes"; "full grid (720 runs)" | Contradicts paper l. 398 (1.8–16 min, median 7). The README was not updated for the 480 control runs, and README:25 still says "Figures 1–3" although there are 4. |

## MAJOR issues

1. **The C1 claim in the abstract and §5 contradicts the pre-registration's own decision rule.**
   - The abstract (l. 26–27) says: "The dampening is not explained by the one-shot step being free: when that step is charged … the gap grows." §5 (l. 277) says the same.
   - The pre-registration states the opposite (`prereg_p1_redteam_controls.md:20–23`): under the null, costing makes α "still fall with K, and more cleanly", so "'dampening of α survives costing' cannot by itself refute the null".
   - C1-a and C1-c are therefore *predicted by the null*. The prereg itself calls C1-a a "sanity gate" (l. 40).
   - The only discriminating test is C1-b. Its pre-registered label for a positive sign is "**free** amplification without a fixed optimum" (prereg l. 28 and gate table l. 137). The paper quotes it as plain "amplification" (l. 236), dropping "free".
   - What a positive C1-b actually shows: α falls *less* than full rescaling to a fixed effective step would require. A partial-rescaling or diminishing-returns version of the multiplier account fits that result. It does not refute the account.
   - **Fix:** delete "not explained by the one-shot step being free" from the abstract. Rewrite §5's first paragraph: C1 shows the dampening persists under a cost and is smaller than full rescaling predicts. It does not rule out the multiplier account.

2. **C1-b is close to an algebraic identity, and its sign depends on an arbitrary choice of effective step.**
   - The cost multiplier is `ck = 1 + K·mean_over_2_cue_types(1/(1+rwf))` (`sim2.py:1797–1801`). A safe exposure needs no illness after the bite (`sim2.py:839`). With reliability `st_r = 1` the toxic cue therefore never gains safe exposures and its novelty stays ≈ 1, while the good cue becomes familiar.
   - So `nov` ≈ 0.5 + small, by construction. In the logs `nov` is flat over the whole run: g4dSckn_wg0 mean 0.510, sd 0.009; g4dMckn_wg0 mean 0.611, sd 0.025.
   - C1-b is therefore (C1-a gap with its sign flipped) + log(1 + 4·n̄) ≈ −0.747 + 1.11 = 0.37 at S, against the reported 0.387. The "discriminating" test reduces to asking whether the K0 − K4ckn gap is smaller than a near-constant log 3.
   - The one-shot term acts only on illness steps (factor `y_`, `sim2.py:829`). The graded term acts on every step with a window, including y = 0 steps where it does safe-food learning (`sim2.py:790`). Yet the cost and s are both computed as if the multiplier applied all the time:
     - Weighted by how often the one-shot actually acts, the multiplier is ≈ 1, and C1-b ≈ −0.75 ("substitution").
     - Using the illness-time multiplier, where the window is dominated by the novel toxic cue, it is closer to 1 + K, and C1-b is even more positive.
   - Neither sign is robust. The fixed-optimal-step null is ill-posed when the two terms act on different events.
   - The cost itself is about 3.0× (S) and 3.6× (M) the base cost per unit α, charged every step. C1-a and C1-c ("α falls further") follow mechanically from tripling the price of α.
   - "charged the same plasticity cost" (l. 27) is inaccurate.
   - **Fix:** report C1 as "α still falls when the one-shot capacity is charged" and nothing more, or design a cost charged per realised one-shot update.

3. **The C2 steps/gen at delay L (95), the "39%" figure and the C2-a MISS all come from extinct worlds.**
   - Steps/gen is `t_end/46` over **all** 60 K0 seeds (`reproduce_numbers.py:188`). But 32/60 K0 L worlds went extinct at generation 15–39. Their `t_end` is the extinction time, not the time to generation 46.
   - Correct values:
     - Generation reached at the last row with agents alive: **127** steps/gen at L against 155 at S, an 18% difference, so **C2-a would PASS** (< 25%).
     - Survivors only (n ≥ 50): 114, a 27% difference, a narrow miss.
   - The table entry (l. 248), the text (l. 259), Fig. 4b and §6.1's "MISS (39%)" are all wrong as stated.
   - The covariate fallback was triggered by this artefact. The prereg defined spg = t_end/46, but that definition silently assumes every run reaches generation 46.
   - **Fix:** recompute. Report the C2-a verdict under the corrected spg, with the literal pre-registered value as a footnote, and state the extinction counts.

4. **The C2-a fallback outcome was switched after seeing the data, and the paper misdescribes the pre-registration.**
   - Paper l. 261–263: "The pre-registration … did not fix the outcome; we chose the K0 − K4 gap."
   - The prereg (l. 63–64) **does** fix the outcome: "per-seed regression of **Δlog α** on delay class + log steps/gen".
   - The script collects the pre-registered outcome (`a0`, the K0 Δlog α, `reproduce_numbers.py:196`) but never fits it.
   - I fitted it on the same 136 seeds with the same stratified bootstrap. K0 Δlog α ~ delay + log spg(K0) gives:
     - delayM −0.02 [−0.10, 0.06];
     - **delayL −0.235 [−0.453, 0.004]**, a CI that includes 0;
     - log spg 0.08 [−0.35, 0.49].
   - So the pre-registered analysis shows **no delay effect beyond generation time**. The reported gap regression (delayL −0.744 [−1.146, −0.302]) is the one that "survives".
   - The prereg's own gate table (l. 145) admits "outcome choice made after the miss", which contradicts the paper's claim that the outcome was unfixed.
   - In any regression of this design, log spg varies only 0.04–0.08 (sd of log) within a delay class, so its coefficient comes almost entirely from extrapolation.
   - **Fix:** report the pre-registered outcome as primary, label the gap regression as post hoc, and drop "consistent with a delay effect beyond generation time" (l. 266). Better still, drop the delay-shape inference altogether, since §5 already makes no long-delay claim.

5. **A frozen, pre-registered replication (cpu3, 200 runs) is neither reported nor shipped.**
   - The prereg addendum (l. 109–126) froze a 20-seed replication on a third hardware class (`_wp0`–`_wp19`, 10 arms, 200 jobs). It made predictions for C1-a (P 0.75) and C2-b (P 0.65) and committed: "A failed replication is reported as a failed replication, with n."
   - paper.md never mentions cpu3 or `_wp`, and `repro/data` holds no `_wp` runs.
   - The paper's l. 8 statement "Every experiment was pre-registered … red-teamed" implies a complete record. Leaving out a registered experiment is selective reporting.
   - **Fix:** report the cpu3 result, whatever it is, beside the main result. If the runs did not finish, say so and give the count.

6. **The provenance claims overstate the pre-registration.**
   - Line 8: "Every experiment was pre-registered, with predictions and probabilities written before any output was opened." The paper's own text and files contradict this:
     - WQ-7 was registered after the batched grid was seen (l. 113–114).
     - C2-e (P 0.8, scored HIT, l. 324) **and the n_end < 50 exclusion rule** were added after the C2 smoke test showed the L worlds collapsing (prereg l. 80–88: "g0dLcn 90 … original 1614").
     - The C2-a outcome was chosen after the miss (MAJOR 4).
     - The cpu3 C1-b P was "not set" (prereg l. 123–124).
   - Line 116 ("before any control run was opened") and l. 251 ("excluded (pre-registered)") need the qualifier "after a 1,000-step smoke test of tag _wg1".
   - In §6.1, C2-e must be marked as registered after its outcome was largely visible. It is not a calibrated hit.
   - Most pre-registrations (GK, GR, WQ, R12, R13, DS, SP) are not shipped, so these claims cannot be checked (see the number table).

7. **The headline compares a parameter whose meaning changes with K.**
   - Δlog α is not commensurable across K. At K = 4, the same α produces an illness step up to (1 + K) times larger.
   - By the paper's own effective-step metric (C1-b), K = 4 learners end with a *larger* illness-avoidance step than K = 0 learners, even when costed. In the uncosted grid the gap would be about +0.6 at S, taking n̄ ≈ 0.51 from the ckn runs.
   - The title says "dampens the evolved rise of a learned illness-avoidance rate". That is true only of the parameter α = η·H, not of the rate at which illness is actually avoided. Much of the dampening is the expected compensation for a multiplier that is built in.
   - **Fix:** retitle and reword: "…dampens the evolved rise of the graded learner's rate parameter…". State in the abstract that effective illness-step size is not dampened (C1-b > 0).

## Minor issues

1. **K is confounded with generation time inside delay M** in the main grid: steps/gen 103 (K0) against 114.5 (K4), +11%. With the cost at the bite it is 131 against 139. The direction probably works against dampening, but having argued that generation time matters, the paper should report it.
2. **The C2-b exclusion** requires both arms to survive. At L this selects seeds that survived in the K0 arm, the arm with more extinction. The paper treats L as descriptive, which is acceptable, but give the per-arm extinction counts (32 and 13).
3. **s_end** uses the product of population means, mean(η·H)·(1 + K·mean nov), not the mean of per-agent products. Disclose it. This matters little given MAJOR 2.
4. **The covariate regression** uses K0's log spg only, although the outcome is a K0 − K4 difference. Using the mean of K0 and K4 gives delayM −0.137 [−0.287, 0.025], whose CI then includes 0.
5. **C1-b at P 0.5:** with n = 60 and CIs ±0.02 wide, almost any non-zero quantity excludes 0. The P is badly calibrated and the "hit" carries little information. The prereg tally "7/8 against 5.2 expected" (prereg l. 149) counts C2-c, C2-d (descriptive) and C2-e (post-smoke) as hits. Do not import it into the paper.
6. **ck1 was smoke-tested** (`g4dMck1`, prereg l. 82) although the prereg says the (1 + K) form "is not run". Either it was dropped after the smoke test, which should be stated, or it was run and is unreported.
7. **GK-1/GK-5** were registered against batched counts (≥ 8/10, ≥ 4/5) but are scored "HIT (re-run 60/60)" on a different design (l. 305).
8. **Paths:** the paper cites `prereg/p1_redteam_controls.md` (l. 116, 217), but the file ships as `prereg_p1_redteam_controls.md` outside `repro/`. The prereg also cites `p1c_score.py` and `p1c_c2a_covariate.py`, which do not ship. Reproduction depends on `reproduce_numbers.py` matching them, and that cannot be checked.
[line removed for publication: machine scheduling, an unrelated project, or an account name]
10. **README:** stale, as listed in the number table. It should also say to run the scripts on a copy, as paper l. 398 does.
11. **Line 161:** "η falls increasingly with K: from +0.008" — at K0, delay M, η does not fall (CI [−0.01, 0.026]).

## Status of the draft-1 review (REDTEAM_REVIEW.md)
- **Fixed:**
  - "every seed" is now 60/60 K0 > K4;
  - "vanishes" is gone;
  - the miss count (8) matches §6.1;
  - the WQ labels are corrected;
  - the replication caveat is in §3;
  - "looked like half" is sourced;
  - 2.24 is derived;
  - §4.3 is retitled "whole gain";
  - the 67% figure is restricted to the evolvable-K arm;
  - Paenke is cited as "an instance of";
  - the BadScientist authors are added;
  - the title is restricted to S/M;
  - D1 is reframed.
- **Not fixed or only partly fixed:**
  - l. 8 still claims blanket pre-registration (MAJOR 6);
  - ICC/2.4× and the runtime/"two days" claims are still unsourced;
  - the README is stale;
  - D2 was "addressed" by a control whose interpretation the prereg itself rules out (MAJOR 1–2).
