# Pre-registrations

These are the design and prediction files cited in the paper, copied from the research
notebook. Each file's predictions were written before the runs they score were opened; addenda and deviations are
dated inside each file. They are lightly redacted for publication: machine names are replaced by CPU-class labels
(amd-1, amd-2, intel-1, cpu3), and lines about job-scheduler operation or unrelated projects are replaced by a
marker. Nothing about designs, predictions, probabilities or outcomes was changed. Because of the redaction, the
SHA-256 hashes recorded at registration time do not apply to these copies.

| File | Prediction IDs |
|---|---|
| grid_GK_SP_GKX.md | GK-1..5, SP-1/2, GKX-1/2 |
| gradient_assay_GR.md | GR-1..5 |
| double_split_DS.md | DS-1..4 |
| followups_R13.md | R13-* |
| batch_effect.md | batch-effect test |
| replication_WQ.md | WQ-5..7 (one-seed-per-world replication) |
| p1_controls.md | C1-a..c, C2-a..e, replication on cpu3 |
| R12-Q1_panel_forecast.md | R12-Q1 |
| p1_longrun.md | LR-1..4 (150-generation runs; addendum v2) |

p1_longrun.md's heading says "Registered before any run"; in fact the file was saved two seconds before the
runs were queued and its hash (with the scorer's) was taken 34 seconds after the first run started, before
any run had finished (paper section 9; `p1_longrun_schedule_log.txt`).

p1_controls.md's replication addendum (third CPU class; paper section 10) gives "~12:20" in its heading; in fact
it was written at 12:09:32 and its scorer hashed at 12:09:33, 24 seconds before the first replication run started.
Only the scorer was hashed (SHA-256 a1e2dc98cc67c04bdad9ff68bfd7d2d20060124c83d5129a3b82c72bb08a4a0d, of the file
before its machine name was replaced for publication). The prediction text was first committed at 14:44, when 4 of
the 200 runs had finished (g0dS_wp0, g0dM_wp0, g4dS_wp0, g4dM_wp0), and is unchanged since; no replication output
was opened before scoring (research notebook; not checkable here). Deviations are recorded at the end of
p1_controls.md; start and finish times are in `p1_replication_schedule_log.txt`.
