# ds006018 Flanker — frontal theta and parental education (analysis code)

This repository contains the **source code and documentation** for a single-project
re-analysis of the Flanker task from the OpenNeuro **ds006018** dataset. It is an
initial upload focused on the **main analysis workflow**; figure-generation scripts
and all data are deliberately not included in this version (see "What is not
included" below).

## Research question

Is frontal midline theta power during conflict processing (the congruency
difference between incongruent and congruent correct trials) associated with
parental education — a proxy for childhood socioeconomic context — in adults?

Outcome: a participant-level **D score**,
`D = 10 · log10(mean incongruent theta power / mean congruent theta power)`, in dB,
computed from calibrated total theta power (4–8 Hz, Morlet, 200–400 ms, electrodes
Fz + FC1 + FC2).

Primary inferential test: one-way ANOVA of D across three parental-education
categories, with a pre-specified Welch ANOVA fallback and η²/ω² reported.

## Dataset

- **Source:** OpenNeuro dataset **ds006018**, "Cognitive Electrophysiology in
  Socioeconomic Context in Adulthood: An EEG dataset" (Isbell, Peters, Richardson,
  De León et al.), BIDS 1.9.0, license CC0.
- **Task used here:** `flanker` (BrainVision `.vhdr/.eeg/.vmrk` + `events.tsv`).
- **Participants in the final analysis:** 65 eligible participants (primary set),
  64 in the sensitivity set (one participant — the conditionally-included case —
  removed).
- The raw data are **not** included in this repository; obtain them from OpenNeuro
  (see `DATA_AVAILABILITY.md`). The pipeline reads the BIDS tree read-only.

## Analysis workflow

The scripts below are the locked analysis chain, in order:

1. **Dataset structure validation** — `flanker_validation/validate_flanker_structure.py`
   Reads `events.tsv` / `.vmrk` and writes `trial_level_all_stimuli.csv`,
   `participant_summary.csv`, `unexpected_events.csv`.
2. **Pilot + Morlet calibration** — `pilot_sub016/preprocess_sub016_v2.py`
   Pilot processing for one participant; writes `morlet_calibration_factors_sub016.csv`
   (the per-bin amplitude-calibration factors used for calibrated power).
3. **Participant processing v5** — `pipeline_v5/process_participant_v5.py`
   Locked preprocessing for one participant (bipolar EOG before mastoid re-reference,
   0.1–40 Hz, epoching with corrected onsets, Strategy C artifact rejection, Morlet
   theta power, per-participant D). Used for 33 of the 65 participants.
4. **Participant processing v6** — `pipeline_v6/process_participant_v6.py`
   Same locked pipeline with the v6 correction (removes a residual-artifact stop that
   was not part of the approved methodology; adds a frontal residual verification and
   an independent brute-force rule check). Used for 32 of the 65 participants.
   **Both v5 and v6 are required** to reproduce the exact final trial tables.
5. **Status compilation** — `pipeline_v6/compile_status_v6.py`
   Builds `participant_status_v6/participant_status_v6.csv` (per-participant
   eligibility and counts) from the per-participant run outputs.
6. **Education mapping / decisions** — `methodology_lock_v3/participant_education_v3.py`
   Maps the three parental-education labels to analysis groups and documents
   inclusion decisions (data-driven; no participant IDs in source).
7. **Eligibility snapshot** — `regenerate_final_summary.py`
   Rebuilds `final_summary_v6.json` from `participant_status_v6.csv` +
   `participants.tsv`, and compares against the original (field-by-field).
8. **Primary analysis (n = 65)** — `primary_analysis_65_v7/run_primary_analysis_65.py`
   One-way ANOVA of D on education + pre-specified Welch ANOVA + η²/ω².
9. **Sensitivity analysis (n = 64)** — `sensitivity_excl_sub073_v7/run_sensitivity_excl_sub073.py`
   Same analysis with the conditionally-included participant removed.

Optional verification: `strategy_c_verification_v6/verify_strategy_c_independent.py`
independently brute-force re-checks the Strategy C artifact rules against the stored
trial tables.

The locked methodology (settings, thresholds, decisions) is in
`methodology_lock_v3/METHODOLOGY_LOCK_v3.md`.

## Repository structure

```
github_upload_ready/
├── README.md
├── AI_ASSISTANCE.md
├── DATA_AVAILABILITY.md
├── DEPENDENCIES_NOT_INCLUDED.md
├── requirements.txt
├── regenerate_final_summary.py            # rebuilds/validates the eligibility snapshot
├── flanker_validation/
│   └── validate_flanker_structure.py      # dataset structure validation
├── pilot_sub016/
│   └── preprocess_sub016_v2.py            # pilot + Morlet calibration
├── pipeline_v5/
│   └── process_participant_v5.py          # participant processing (v5)
├── pipeline_v6/
│   ├── process_participant_v6.py          # participant processing (v6)
│   └── compile_status_v6.py               # status compilation
├── methodology_lock_v3/
│   ├── METHODOLOGY_LOCK_v3.md             # locked methods
│   └── participant_education_v3.py        # education mapping / decisions
├── primary_analysis_65_v7/
│   └── run_primary_analysis_65.py         # primary group ANOVA (n = 65)
├── sensitivity_excl_sub073_v7/
│   └── run_sensitivity_excl_sub073.py     # sensitivity group ANOVA (n = 64)
└── strategy_c_verification_v6/
    └── verify_strategy_c_independent.py   # independent Strategy C verification
```

## Software

See `requirements.txt` — Python 3.9 with MNE-Python 1.7.1, NumPy 2.0.2,
pandas 2.3.3, SciPy 1.13.1, and matplotlib 3.9.4 (used by the pilot script).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Configuring data paths

The scripts read all paths from environment variables, so no code edits are needed:

- `DS006018_DATA_DIR` — path to the downloaded ds006018 BIDS tree
  (default `./ds006018-download`).
- `DS006018_INSPECTION_ROOT` — the working/results directory that holds the run
  outputs and where outputs are written (default: current working directory).

Example:

```bash
export DS006018_DATA_DIR=/path/to/ds006018-download
export DS006018_INSPECTION_ROOT=/path/to/working_dir
```

## What is not included (and is required to run end-to-end)

This initial upload is **source code + documentation only**. To actually run the
pipeline you must supply, outside this repository:

- the **ds006018 raw data** (from OpenNeuro) and its `participants.tsv` /
  `participants.json`;
- the **generated intermediate tables** (validator CSVs, calibration factors, the
  per-participant `runs/` outputs, the status table, and the eligibility snapshot),
  which the staged scripts create in order.

A smaller number of helper scripts that generate consumed intermediates are **not**
part of this upload (see `DEPENDENCIES_NOT_INCLUDED.md`, which lists every external
input and the script that produces it). Reproducing the group statistics therefore
requires either regenerating those intermediates from raw data or supplying them.

## Reproducibility note

`final_participant_summary_v6/final_summary_v6.json` (an eligibility snapshot) is
consumed by both group scripts. It is regenerable from `participant_status_v6.csv`
+ `participants.tsv` with `regenerate_final_summary.py`, which also compares the
result against the original field by field. See that script's header for the
provenance of every field.
