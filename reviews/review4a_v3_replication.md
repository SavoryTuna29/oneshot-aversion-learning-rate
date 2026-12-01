# Red-team review of v3 (the ┬º10 addendum)

## Verdict: **publishable after fixes**

All the numbers check out. I ran the frozen scorer myself on the shipped data and it gives exactly what section H gives. The 200 runs are present, complete, on one CPU class, and use the stated seeds. The problems are in how the addendum reads its results, what can be verified about when it was registered, and one undisclosed deviation. None of them changes a HIT, but the abstract and "What this means" claim more than the design supports.

---

## Task 1: Number check

I ran `python reproduce_numbers.py`. Its output is byte-identical to the shipped `repro/numbers.txt`.

| Paper (┬º10 / abstract / 6.1) | Source | Match |
|---|---|---|
| C1-a +0.751 [0.730, 0.771] / +0.689 [0.642, 0.739] | H.C1a | Γ£ô |
| C2-b +0.571 [0.543, 0.598] / +0.480 [0.427, 0.538] | H.C2b | Γ£ô |
| C1-b +0.396 [0.362, 0.435] / +0.565 [0.516, 0.611] | H.C1b | Γ£ô |
| Main grid: C1-a 0.747/0.660, C2-b 0.559/0.474, C1-b 0.387/0.608 (with CIs) | F.* | Γ£ô |
| Uncosted +0.546 [0.508, 0.581] / +0.392 [0.341, 0.438]; main 0.521 / 0.389 | H.post, A.gap_K0-K4 | Γ£ô |
| 20/20 seeds in all three contrasts at both delays | H.post.seeds_* | Γ£ô |
| Largest difference ΓêÆ0.043 [ΓêÆ0.100, 0.012] (C1-b, M) | H.post.rep-main.C1b[M] | Γ£ô (it is the largest of the 10) |
| C2 n_used 20/20 at both delays | H.C2.n_used/n | Γ£ô |
| Steps per generation 157 / 130 | H.C2.steps_per_genΓÇª | Γ£ô |
| Abstract +0.75/+0.69, +0.57/+0.48 | H | Γ£ô |
| 6.1 rep rows: P 0.75 / 0.65, HIT, HIT, "matches" | prereg lines 121ΓÇô124, H | Γ£ô |
| 1,746 runs (1,006 + 480 + 60 + 200) | `ls data` = 1746 | Γ£ô |

**Numbers with no cited source:**
- "main grid's uncosted contrast (60/60)" at `paper.md:630ΓÇô631`. It is A.gap_K0-K4_pos, but no tag is cited.
- The three new 6.1 rows (`paper.md:382ΓÇô384`) carry no source tags, unlike R13-2b.

## Task 2: Scorer equivalence and scoring

- **H matches the frozen scorer.** I patched only the data path and output path of `p1c_score_rep3.py` and ran it on `repro/data`. Every C1 and C2 S/M value is identical to H.
- **Code differences between the two:**
  - H reads world 0 only; the scorer reads all rows. Every run has one world, so this makes no difference.
  - H's `dlog` turns non-positive ratios into NaN and drops them; the scorer has no guard. No NaNs occur.
- **The scoring follows the pre-registration** (`p1_controls.md:119ΓÇô124`):
  - Arms are K0 vs K4ckn for C1-a and cn K0 vs cn K4 for C2-b, at S and M.
  - The test is the lower CI bound > 0.
  - The exclusion rule is n_end < 50 in either arm. Nothing was excluded; the minimum population over every log row is 169 (M) and 900 (S).
  - C1-b is scored as a sign match, as registered.
- **One side effect of dropping delay L:** the frozen scorer still prints `C2-c_gapL_lt_gapS False` and NaN for C2-a and C2-e. The paper rightly ignores these, but the scorer README should say so.

---

## MAJOR issues

**1. The abstract presents a post-hoc "no detectable difference" as "the same results".**
- `paper.md:50ΓÇô52` says the replication "gives the same results" and that "Every replication-minus-main difference has a CI that includes 0".
- That comparison is post hoc (`paper.md:626`, `reproduce_numbers.py:346`), but the abstract does not say so.
- No equivalence margin was set, and 10 differences are tested. "Every CI includes 0" is absence of evidence, not equivalence.
- The CIs still allow sizeable differences:
  - C2-b at M: [ΓêÆ0.063, 0.079], about 17% of a 0.47 effect.
  - C1-b at M: down to ΓêÆ0.100, about 16% of 0.61.
  - C1-a at M: up to +0.086.
- The unpaired bootstrap is the right tool here: the seed sets are disjoint (I checked, no overlap). The problem is how it is read.
- **Fix:** write "the pre-registered predictions hit at both delays; post-hoc replication-minus-main differences are small (|╬ö| Γëñ 0.043) but differences of up to Γëê0.1 are not excluded". Drop "the same results".

**2. "Does not depend on the seeds or CPU classes" (`paper.md:639ΓÇô640`) claims more than one machine and 20 seeds can show.**
- The test adds one CPU class, one machine, and 20 seeds. That shows the result *reproduces* on one more class with new seeds; "does not depend" is a universal claim.
- The simulator is deterministic, so a different CPU class only changes floating-point reduction order (`repro/README.md`, Determinism). That is effectively more random seeds, not an independent hardware test.
- The main grid already spanned intel and amd with matching values (A.class_intel/amd), so the new hardware evidence adds little.
- The caveat "same code, so robustness to seeds and hardware, not to the model" appears only in the Design paragraph (`paper.md:612ΓÇô613`). It is missing from the abstract bullet and from "What this means".
- **Fix:** "is reproduced with 20 new seeds on one additional CPU class (same code: not a test of the model or its implementation)". Put this in both places.

**3. Nothing about the registration timing can be checked from the package, and what can be checked contradicts the heading.**
- **The heading says "FROZEN before any _wp run" (`p1_controls.md:109`), at "~12:20".** The schedule log shows four replication runs started before 12:20 (`p1_replication_schedule_log.txt:6,8,9,11`; first at 12:09:57). The 12:09:32 time comes only from the notebook (log header line 4; `paper.md:603ΓÇô604`).
- **The "estimate" explanation is weak.** Calling "~12:20" an estimate is implausible for a heading written at the time. "~12:20" also coincides with the launch of the C1 arms (12:17:53 and 12:19:40, log lines 13ΓÇô14).
- **Which 4 runs had finished matters.** The prediction text was first committed at 14:44, when 4 runs had finished. Those 4 were g0dS_wp0, g0dM_wp0, g4dS_wp0 and g4dM_wp0 (log lines 10, 12, 15, 16). They are:
  - the K0 partner arm of C1-a and C1-b at both delays, and
  - the complete uncosted main contrast for one seed.

  The paper says only "4 of the 200 runs had finished" (`paper.md:603`). It names neither which runs nor whether they were opened.
- **The scorer hash cannot be checked.** It is not published, and the shipped scorer differs from the hashed file (docstring and output name), so the claim that only those changed cannot be verified.
- **6.1 still says it plainly.** `paper.md:382ΓÇô389` and the abstract still say "pre-registered" and "frozen" without qualification.
- The practical effect is small: the predictions were near-certain given the main result. But this is the second addendum in a row registered at or after run start (┬º9: hash taken 34 s after start).
- **Fix:**
  - Name the 4 runs and state whether they were inspected.
  - Qualify "pre-registered" in 6.1 and the abstract.
  - Publish the hash of the hashed scorer, or the notebook commit ID.

**4. A code-commit change and anomalous runs are not in the pre-registration, and the paper's claims about them cannot be verified.**
- **The commit change is not recorded in the pre-registration.** The only commit deviation there is the 09:40 one (`p1_controls.md:100ΓÇô105`), before the replication. The second commit, which split tag _wp0, appears nowhere in the pre-registration file.
- **There is no evidence that the code is identical.**
  - The paper asserts the two commits' "simulator code is identical" (`paper.md:607ΓÇô608`).
  - Unlike the 09:40 deviation, no bit-identity check is reported.
  - `config.json` records neither commit nor thread count.
- **"Six runs (the arms of tag `_wp0`)" is wrong as written.** _wp0 has 10 arms. From start times, the six are g{0,4}d{S,M}_wp0 and g4d{S,M}ckn_wp0. The cn arms started after the 2h43m gap (log line 17 onward).
- **The "1 thread" setting cannot be verified.**
  - The 07:13 deviation says every start line logs `threads=` (`p1_controls.md:93`), but the extract has stripped it.
  - Thread-invariance was verified only on amd-1, amd-2 and intel-1 (`p1_controls.md:94ΓÇô96`), never on cpu3.
  - Within-class determinism was checked only on two AMD machines (`repro/README.md`).
- **The wp0 runs are anomalous, and none of this is disclosed.**
  - Wall times from `config.json`, against arm medians:

    | Run | Wall time | Arm median |
    |---|---|---|
    | g4dSckn_wp0 | 209.8 min | 6.3 min |
    | g4dMckn_wp0 | 211.3 min | 3.2 min |
    | g4dS_wp0 | 38.3 min | 6.7 min |
    | g0dScn_wp0 | 19.2 min | 5.4 min |

  - No run started on cpu3 between 12:20 and 15:36 (log lines 15ΓÇô17).
  - `H.run_minutes_p5/p50/p95` = [1.8, 5.1, 7.1] hides all of this.
  - wp0 is also the most extreme seed for C2-b at both delays: S 0.682 (the maximum of 20), M 0.820 (z = 3.5 against the other 19).
- I checked that this does not change any verdict: without wp0, C2-b at M is 0.462 (sd 0.103, n = 19), still clearly above 0. The paper should still:
  - add the commit deviation to the pre-registration file with a bit-identity check,
  - name the six runs,
  - explain the stall and slow runs, and
  - report the result without wp0.

---

## Minor issues

1. **C1-b caveat missing from its row.** The `C1-b rep.` row (`paper.md:384`) omits the shutdown-row bias caveat that the main C1-b row carries (`paper.md:371`). ┬º10 states it, but the row should too.
2. **Main contrast in the abstract.** The abstract says the "main contrast" replicated but gives only costed numbers. The uncosted contrast had no registered replication prediction; its numbers are post hoc.
3. **Steps-per-generation definition.** Section 10 uses the frozen t_end/46 measure, which ┬º4.5 and the v2 correction call wrong in general. It is harmless here because every S/M replication run reached generation 46 (I checked), but say so, or add a `reached46` row to H.
4. **Bootstrap details.** The percentile bootstrap at n = 20 is slightly narrow (by about ΓêÜ(19/20)), and 10 post-hoc differences are tested at once. Mention both if the "Size" bullet stays.
5. **What cpu3 is.** Nothing in the package says what cpu3 is beyond a label (`hardware_class.csv`), and it was a single machine. Say "one machine of a third CPU class" in the abstract too.
6. **Scorer file.** `p1c_score_rep3.py:1` still names `p1c_score.py` and a `designs/` path. This is cosmetic, but it adds to the provenance doubt in issue 3.
7. **CPU hours.** The pre-registration estimates about 30 CPU-h; the actual total is 22.6 CPU-h, of which 8 are the four slow wp0 runs. This is trivial, but report the maximum wall time next to p95.
8. **C1-c.** The replication's C1-c values (H.C1c 0.205 / 0.297) are computed but appear only as differences. Either report them or drop C1-c from the difference list.

## Task 6: Data (no problems found)

- 200/200 runs are complete. Each has one world, all reached generation 46, none hit the 20,000-step cap, and there are no NaNs.
- All 200 are labelled `cpu3` in `hardware_class.csv`, so every arm of a tag ran on the same class.
- Seeds equal crc32(`j2live|1.4|_wpk`) mod 2┬│┬╣ for every run, with 20 distinct seeds, disjoint from the `_wg` seeds.
- Configs are identical within each arm and identical to the matching `_wg0` arm, apart from seed and timing fields.
- The only anomalies are the wp0 wall times and the wp0 extremes on C2-b (issue 4).

Scripts I used, in the scratchpad:
- `<local path>`
- `<local path>`
- `<local path>`
