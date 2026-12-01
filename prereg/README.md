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
