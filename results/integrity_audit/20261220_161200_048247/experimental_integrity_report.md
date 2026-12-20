# PDEBench experimental integrity audit

Scope covers the named sampling, gate, penalty and evaluation runs. This audit cannot establish whether prior results influenced research decisions. The test set was inspected in earlier experiments.

Exact duplicates use full trajectory hashes. Small initial concentration gaps alone do not imply leakage. Training statistics are compared with saved values, not model internals.

- **PASS** spatiotemporal_sampling training — 8000 IDs, 0 repeats, 0 missing, 0 unexpected
- **PASS** spatiotemporal_sampling tuning — 64 IDs, 0 repeats, 0 missing, 0 unexpected
- **PASS** spatiotemporal_sampling protocol — split seed 42 and five expected training seeds
- **PASS** hard_ic_transform training — 8000 IDs, 0 repeats, 0 missing, 0 unexpected
- **PASS** hard_ic_transform tuning — 64 IDs, 0 repeats, 0 missing, 0 unexpected
- **PASS** hard_ic_transform protocol — split seed 42 and five expected training seeds
- **PASS** rational_alpha training — 8000 IDs, 0 repeats, 0 missing, 0 unexpected
- **PASS** rational_alpha tuning — 64 IDs, 0 repeats, 0 missing, 0 unexpected
- **PASS** rational_alpha protocol — split seed 42 and five expected training seeds
- **PASS** rational_alpha_fine training — 8000 IDs, 0 repeats, 0 missing, 0 unexpected
- **PASS** rational_alpha_fine tuning — 64 IDs, 0 repeats, 0 missing, 0 unexpected
- **PASS** rational_alpha_fine protocol — split seed 42 and five expected training seeds
- **PASS** nonnegativity training — 8000 IDs, 0 repeats, 0 missing, 0 unexpected
- **PASS** nonnegativity tuning — 64 IDs, 0 repeats, 0 missing, 0 unexpected
- **PASS** nonnegativity protocol — split seed 42 and five expected training seeds
- **PASS** rational_holdout — 936 IDs, 0 repeats, 0 missing, 0 unexpected
- **PASS** projection — 936 IDs, 0 repeats, 0 missing, 0 unexpected
- **PASS** temporal_sampling train — 8000 IDs, 0 repeats, 0 missing, 0 unexpected
- **PASS** temporal_sampling test — 1000 IDs, 0 repeats, 0 missing, 0 unexpected
- **PASS** temporal_sampling validation — 1000 IDs, 0 repeats, 0 missing, 0 unexpected
- **WARN** Earlier temporal validation reuse — 62 of the first 64 temporal validation IDs occur in projection evaluation. This is validation reuse, not evidence of training contamination.
- **PASS** sampling_intensity_sweep train — 8000 IDs, 0 repeats, 0 missing, 0 unexpected
- **PASS** sampling_intensity_sweep test — 1000 IDs, 0 repeats, 0 missing, 0 unexpected
- **PASS** sampling_intensity_sweep validation — 64 IDs, 0 repeats, 0 missing, 0 unexpected
- **SKIP** Partial audit — HDF5, normalization and checkpoint bytes skipped
