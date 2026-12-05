# Dependencies not included in this repository

This file lists every external input the included scripts read that is **not** shipped
in this repository, and what you must provide to run each script. Paths are resolved
from `DS006018_DATA_DIR` (the BIDS tree) and `DS006018_INSPECTION_ROOT` (the working
directory).

## From the OpenNeuro dataset (ds006018) — not redistributed

| File | Used by | Why needed |
|---|---|---|
| `sub-XXX/eeg/sub-XXX_task-flanker_eeg.vhdr/.eeg/.vmrk/.json` | v5/v6 pipeline, pilot | Raw BrainVision EEG (the signal itself) |
| `sub-XXX/eeg/sub-XXX_task-flanker_events.tsv` / `events.json` | validator, pilot | Stimulus/response event codes and levels |
| `participants.tsv` | validator, education mapping, v7 scripts, regenerate_final_summary | Parental-education labels (`Highest_Adult_Edu_Grouped`) and participant metadata |
| `participants.json` | education mapping | Education-level descriptions |

Obtain ds006018 from https://openneuro.org/datasets/ds006018 (CC0).

## Generated intermediate tables (produced by the pipeline; not shipped)

| File | Used by | Produced by |
|---|---|---|
| `flanker_validation/trial_level_all_stimuli.csv` | pilot, education, v5/v6, compile_status, regenerate | `flanker_validation/validate_flanker_structure.py` |
| `flanker_validation/participant_summary.csv` | v5/v6 | `validate_flanker_structure.py` |
| `flanker_validation/unexpected_events.csv` | education | `validate_flanker_structure.py` |
| `pilot_sub016/morlet_calibration_factors_sub016.csv` | v5/v6 | `pilot_sub016/preprocess_sub016_v2.py` |
| `methodology_lock_v3/lock_v3_results_sub016.csv` | v5/v6 | `methodology_lock_v3/lock_verify_v3_sub016.py` (**NOT included — see below**) |
| `methodology_lock_v3/participant_status_v3.csv` | `regenerate_final_summary.py` (for `conditional_included`) | `methodology_lock_v3/participant_education_v3.py` (included) |
| `methodology_lock_v2/participant_review_v2.csv` | `participant_education_v3.py` | `methodology_lock_v2/participant_review_v2.py` (**NOT included — superseded**) |
| `channel_qc_review_v4/channel_qc_manual_review_summary_all32_v4.csv` | `compile_status_v6.py` | `channel_qc_review_v4/review_channel_qc.py` (**NOT included**) |
| `pipeline_v5|v6/runs/<sub>/trial_table_<sub>.csv`, `results_<sub>.csv`, `summary_<sub>.json`, `boundary_checks_<sub>.csv`, `qc_flags_<sub>.csv`, `frontal_residual_check_*.csv` / `residual_artifact_check_*.csv` | v7 scripts, compile_status, strategy_c verification, regenerate checks | `process_participant_v5.py` / `process_participant_v6.py` (included) |
| `participant_status_v6/participant_status_v6.csv` | v7 scripts, regenerate | `pipeline_v6/compile_status_v6.py` (included) |
| `final_participant_summary_v6/final_summary_v6.json` | v7 scripts | **no generator originally**; regenerable via `regenerate_final_summary.py` (included) |
| `primary_analysis_65_v7/{participant_D,group_summary,anova}*` | (figures, if added later) | `primary_analysis_65_v7/run_primary_analysis_65.py` (included) |

## Scripts referenced but intentionally NOT included (and why)

- **`methodology_lock_v3/lock_verify_v3_sub016.py`** — writes
  `lock_v3_results_sub016.csv`, which the v5/v6 pipelines read at runtime for a pilot
  regression cross-check. It is a verification tool; add it if you want the pipelines to
  run end-to-end without a pre-existing lock file. **This is a required dependency for a
  full from-raw run.**
- **`channel_qc_review_v4/review_channel_qc.py`** — produces the channel-QC summary that
  `compile_status_v6.py` reads. It imports the superseded `process_participant_v3.py`;
  add both if you need to regenerate the channel-QC summary from raw data.
- **`methodology_lock_v2/participant_review_v2.py`** — produces
  `participant_review_v2.csv` consumed by `participant_education_v3.py`. Superseded; add
  only if you need to regenerate that intermediate.
- **Figure-generation scripts** (`paper_figures_v1/v3`, `figure2_electrode_locations`)
  and the third-party task-description text they read — deliberately excluded from this
  initial upload. They can be added later (the figure scripts were also made portable).

## Python packages

See `requirements.txt` (MNE-Python 1.7.1, NumPy 2.0.2, pandas 2.3.3, SciPy 1.13.1,
matplotlib 3.9.4). `process_participant_v6` is a local module in this repository, not a
PyPI package.
