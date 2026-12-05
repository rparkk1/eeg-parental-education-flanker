# Methodology lock v3: Flanker frontal theta and parental education (OpenNeuro ds006018)

**Version:** v3. Supersedes v2 and v1. Earlier versions (`methodology_lock_v1/`, `methodology_lock_v2/`) and all pilot and audit outputs are unchanged.
**Status:** Locked for the pilot and the procedure. Only the pilot participant has been processed. No group-level statistic has been calculated.
**Pending approval:** Processing of any further participant. See section 10.
**Scope:** Methods only. The research paper has not been written or revised.

---

## 1. Research question

To what extent is parental educational attainment, as an indicator of childhood socioeconomic status, associated with frontal theta power during the Flanker task in young adults?

The pilot participant is a methodological pilot and cannot answer this question.

---

## 2. Verified dataset facts

| Fact | Source | Status |
|---|---|---|
| 127 participants; Flanker EEG for 73 (pseudonymous BIDS identifiers) | `participants.tsv`; validator | Verified |
| BrainVision, 500 Hz, 31 channels: 26 scalp, HEL/HER/VER (EOG), LM/RM (mastoids); recorded referenced to Cz | README; `.vhdr` | Verified |
| Stimulus codes 11, 12 = compatible flankers; 21, 22 = incompatible flankers. Response code = hand, flanker type, target direction | `task-flanker_events.json` | Verified |
| Stimulus event codes are shifted by 20 ms for stimulus-locked analysis (StimTrak measurement). Response events are not shifted | README | Verified |
| Practice = first 10 stimuli | Not documented. Inferred from 410 codes = 10 + 400 | **Inference** |
| Parental education variable = `Highest_Adult_Edu_Grouped` | `participants.json` (description) and `participants.tsv` (values) | Verified |
| One participant with an incomplete recording (fewer stimulus codes than the full task; included conditionally) | Validator; `EEG_Issues` | Verified |

---

## 3. Locked preprocessing and analysis settings

| Step | Setting |
|---|---|
| Reference | Average of LM and RM |
| EOG construction | VEOG = VER − Fp2; HEOG = HER − HEL, built **before** re-referencing (verified unchanged by re-referencing) |
| Filter | FIR, 0.1–40 Hz, zero-phase, on EEG and EOG channels |
| Stimulus correction | +10 samples (20 ms) on stimulus codes only; response events not shifted. RT = response − corrected stimulus onset |
| Epochs | −1.0 to +1.0 s around corrected stimulus onset; **no baseline** |
| Trial selection | Experimental trials only (first 10 stimuli excluded as inferred practice); correct; paired response; corrected RT 200–1000 ms |
| Primary electrodes | Fz, FC1, FC2 |
| Exploratory electrodes | F3, F4. Not used in any screen or rejection |
| Time–frequency | Morlet wavelets, n_cycles = 4, zero_mean = True; **total power** (no evoked subtraction) |
| Frequencies | 4–8 Hz in 0.5 Hz steps (9 bins) |
| Power units | Calibrated µV² (MNE power divided by the measured per-bin scale factor); validated with synthetic sinusoids |
| Primary window | 200–400 ms |
| Sensitivity window | 200–500 ms |
| ICA, interpolation, baseline correction | Not used |
| Artifact screen interval | −0.3 to +1.0 s |

---

## 4. Trial 405 and the filter-edge zone

### 4.1 Filter-edge zone (verified from the data)

The filter is FIR zero-phase, 16,501 samples long. Its output near each end of a recording depends on the padding method. Comparing the default padding (`reflect_limited`) with `edge` padding identified the affected samples directly.

- Zone: the last 8,250 samples (16.5 s) of the recording.
- Boundary: sample 439,440 = **878.88 s** (recording 447,690 samples = 895.38 s).
- Verified: no interior sample depends on the padding method. The start zone is 16.5 s and contains no stimulus (first stimulus at 45.60 s).

### 4.2 Window-specific rule (applied to every participant)

A stimulus is excluded from an analysis if that analysis's window end (stimulus + window end) is at or after the boundary.

| Analysis | Window end | Excluded stimuli (pilot participant) |
|---|---|---|
| Primary 200–400 ms | stimulus + 400 ms | **406, 407, 408, 409, 410** |
| Sensitivity 200–500 ms | stimulus + 500 ms | **405, 406, 407, 408, 409, 410** |

### 4.3 Trial 405

- Stimulus onset 878.42 s. Primary window end 878.82 s, **62 ms before the boundary**: retained in the primary analysis.
- Sensitivity window end 878.92 s, **38 ms inside the zone**: excluded from the sensitivity analysis.
- Information only: the 4 Hz Morlet kernel tail (1% of peak amplitude) reaches the zone. The primary power estimate for trial 405 therefore uses some padding-affected samples in its tail. Its effect is quantified below.
- The artifact screen for trial 405 extends to +1.0 s, so part of the screen (0.54 s) lies in the zone. Re-running the screen truncated at the boundary gives the same rejection decision (no change, verified).

Quantified effect of trial 405 on the primary result: excluding it from the 200–400 ms analysis changes D from 0.435 to 0.443 dB (+0.008 dB). This is shown for transparency only and is not used for any decision.

---

## 5. Artifact strategy and sensitivity analysis

Thresholds are unchanged from earlier versions.

**Strategy C (primary).** A trial is rejected if any of these occurs on Fz, FC1, or FC2, or on VEOG:
- Frontal amplitude: absolute value > 200 µV.
- Frontal peak-to-peak: range > 150 µV in 500 ms windows, 100 ms steps.
- VEOG peak-to-peak: range > 150 µV in 200 ms windows, 50 ms steps.

**Strategy A (required sensitivity).** Frontal rules only.

No HEOG rejection in either strategy. The 150 µV VEOG threshold is an adapted screening choice, not a validated Flanker threshold. Excluding the VEOG rule changes D substantially (section 8), so the choice of rule matters more than the exact threshold.

### 5.1 Rejection counts (pilot participant)

| Analysis | Candidates (cong / inc) | Rejected (cong / inc) | Rejection % (cong / inc) | Analysed (cong / inc) |
|---|---|---|---|---|
| Primary: C, 200–400 ms, edge set S1 | 197 / 169 | 19 / 43 | **9.6 / 25.4** | **178 / 126** |
| Sensitivity: C, 200–500 ms, edge set S3 | 197 / 168 | 19 / 43 | **9.6 / 25.6** | **178 / 125** |
| Required: A, 200–400 ms, S1 | 197 / 169 | 0 / 0 | 0.0 / 0.0 | 197 / 169 |
| Required: A, 200–500 ms, S3 | 197 / 168 | 0 / 0 | 0.0 / 0.0 | 197 / 168 |

Frontal rules rejected no trials. All rejections come from the VEOG rule (62 of 371 candidates, before the edge rule).

---

## 6. Electrode pooling and power calculation

Averaging order (all averages are equal-weight arithmetic means in linear µV²):

1. For each candidate trial, average calibrated power over the 9 theta bins and over the window samples (200–400 ms primary; 200–500 ms sensitivity), separately for Fz, FC1, and FC2.
2. Average the three primary electrodes equally to give one value per trial.
3. Average the trial values within each condition.
4. D = 10 × log10(mean incongruent / mean congruent).

Verified: computing the mean over all cells at once gives the same D as the per-trial route (0.435 dB primary; 0.661 dB sensitivity).

**Trial rejection:** a trial is rejected if any one of Fz, FC1, or FC2 triggers a frontal rule.
**F3 and F4:** exploratory only. They do not affect rejection or inclusion.

**Calibration:** each bin's MNE power is divided by its scale factor (measured with a 10 µV synthetic sinusoid at each frequency). Synthetic sinusoids are recovered with ratio 1.0000 across 9 frequencies, 2 amplitudes, and 2 phases. This is a self-consistency check using the same MNE function, not an external reference.

---

## 7. QC flags and minimum trial threshold

### 7.1 QC flags (descriptive only)

| Flag | Rule | Action | Pilot primary | Pilot sensitivity |
|---|---|---|---|---|
| Condition rejection warning | Rejection > 25 % in either condition | QC warning. **No automatic exclusion** | Incongruent 25.4 %: **warning** | Incongruent 25.6 %: **warning** |
| Condition difference review flag | Incongruent minus congruent rejection ≥ 10 percentage points | Descriptive review flag. **No automatic exclusion** | +15.8 points: **flag** | +16.0 points: **flag** |

Both flags are project-specific QC heuristics, not validated literature thresholds. Actual rejection percentages are always reported separately for each condition.

### 7.2 Minimum usable-trial threshold

**Rule:** at least **30 artifact-clean, correct trials per condition** in the primary analysis, after artifact rejection and after the primary edge rule. A participant must meet the threshold in both conditions.

- This is a **project-specific feasibility/QC threshold, not a universally validated EEG standard.**
- It is applied to the primary analysis only. It is not set or changed using the sensitivity analysis or theta values.
- Pilot participant: 178 congruent and 126 incongruent trials. **Threshold met.**

---

## 8. Final pilot-participant results (verified)

| Analysis | Analysed (cong / inc) | D (dB) | 95 % CI (dB) | Mean calibrated power, cong / inc (µV²) |
|---|---|---|---|---|
| **Primary: C, 200–400 ms** | **178 / 126** | **0.435** | −0.28 to 1.17 | 26.37 / 29.15 |
| **Sensitivity: C, 200–500 ms** | **178 / 125** | **0.661** | −0.06 to 1.35 | 25.42 / 29.60 |
| Required sensitivity: A, 200–400 ms | 197 / 169 | 0.059 | −0.70 to 0.75 | 28.13 / 28.52 |
| Required sensitivity: A, 200–500 ms | 197 / 168 | 0.211 | −0.52 to 0.91 | 28.20 / 29.60 |

CIs are trial-level bootstrap intervals within this participant. They describe trial sampling only, not group inference.

Reference rows (not used for decisions): C without any edge exclusion gives 0.408 dB (200–400 ms) and 0.616 dB (200–500 ms). Versions without the edge rule are shown only to document the effect of the rule.

Descriptive per-electrode values (primary window, Strategy C, primary edge set): Fz 0.358; FC1 0.419; FC2 0.537 dB. Exploratory F3 0.574; F4 0.056 dB.

**Reading:** The pilot-participant values are a methodological check of the procedure. D changes between versions mainly because of the artifact and edge rules, and the 95 % intervals include zero in every analysis.

---

## 9. Participant inclusion and exclusion rules

### 9.1 Categories

- **Confirmed exclusion:** excluded from the primary analysis under the locked rules, without further verification.
- **Conditional:** provisionally included. A named check must be completed before the final decision.
- **Included conditionally:** included if the post-artifact threshold is met. A sensitivity analysis excluding the participant is required.
- **QC flag, retained:** reviewed; not excluded.

Data-integrity problems and behavioural performance are distinguished. Theta values and artifact results are never used to make inclusion decisions.

### 9.2 Decisions

> **Note on participant-specific evidence.** This is the public copy of the locked
> methodology. Individual participant-level behavioural rows are intentionally omitted
> from this table to avoid publishing participant-level detail. The full reviewed set
> of **73** participants is accounted for as: **2** confirmed exclusions, **1**
> conditional (pending EEG marker check), **1** included conditionally, **6** QC-flagged
> but retained, **25** other category-C (QC-flagged, retained), and **38** with no flag
> (= 73). The first four groups (10 participants) carried individual behavioural notes
> in the private record and are not reproduced here; their outcomes are reflected in
> the aggregate counts in section 9.3. All methodological settings, thresholds,
> eligibility criteria and decisions are unchanged.

| Participant | Status | Evidence (behavioural, from validator outputs) | Decision basis |
|---|---|---|---|
| Other category C participants (25) | QC flag, retained | Behavioural review flags (see `participant_review_v2.csv`) | Not excluded automatically |
| Others (38) | No flag | — | — |

### 9.3 Counts

- Flanker participants reviewed: **73**.
- Confirmed exclusions: **2** (one for coding; one for the trial threshold).
- Excluded for the threshold reason (pre-artifact, confirmed): **1**.
- Remaining after confirmed exclusions: **71**, including the conditional case and the included-conditionally case.
- Post-artifact threshold results for every other participant: **pending**. They require EEG processing, which has not been done.

Pre-artifact counts are upper bounds. Only the pilot participant has a post-artifact count so far (178 / 126 after artifact and edge rules).

---

## 10. Parental education mapping

### 10.1 Source labels

`Highest_Adult_Edu_Grouped` is the highest education level among the parents or legal guardians the participant lived with at age 10. The `participants.tsv` file contains **three** labels, with no missing values across the 127 rows. The `participants.json` description lists **six** levels (less than high school diploma; high school diploma; some college, no degree; associate degree; bachelor's degree; professional or graduate degree). The six levels cannot be recovered from the TSV, so they are not inferred here.

### 10.2 Mapping table

| Source label in `participants.tsv` | Analysis group (categorical) | Code |
|---|---|---|
| High School or Less | High school or less | 1 |
| Some College or Associate Degree | Some college or associate degree | 2 |
| Bachelor's Degree or Higher | Bachelor's degree or higher | 3 |

The mapping is one-to-one. No source label is split or merged. Parental education is treated as a categorical predictor, not a numerical 1–3 score.

**Consequence:** the data do not distinguish "some college, no degree" from "associate degree", or "bachelor's" from "professional or graduate". The three-category analysis matches the data. Please confirm that the TSV's three labels are the intended coding.

---

## 11. Group-level statistical plan (not run)

This plan is locked but has not been applied. No group-level statistic has been calculated. Group sizes will be known only after the inclusion decisions in section 9 are finalised.

- **Outcome:** participant-level D (section 8 definition), computed with the locked pipeline.
- **Predictor:** parental education, three categories (section 10). Categorical, not ordinal.
- **Primary model:** one-way ANOVA of D on the three categories. No covariates.
- **Direction:** no direction is assumed; the test is two-sided with alpha = 0.05.
- **Reporting:**
  - Group sample sizes after all inclusion rules.
  - Mean, SD, and 95 % CI for D in each group.
  - Overall comparison: F, degrees of freedom, p.
  - Effect size: η² (or ω²) with 95 % CI.
- **Descriptive secondary outcomes:** mean calibrated power for congruent and incongruent trials, reported separately for each group. Not tested.
- **Diagnostics, specified in advance:**
  - If the largest group is more than twice the smallest, report the group sizes as unbalanced.
  - If Levene's test gives p < 0.05, the equal-variance assumption is questionable.
  - In either case, report Welch's one-way ANOVA alongside the primary ANOVA as a sensitivity analysis, and state explicitly that the primary model was not changed.
  - Kruskal–Wallis may be reported as a further sensitivity check. It is not a replacement for the primary analysis.
- **Missing parental education:** excluded from the primary analysis; the number is reported.
- **Sensitivity analyses, if needed later:**
  - Excluding the participant included conditionally.
  - Excluding the conditional participant if the marker check fails.
  - Strategy A in place of Strategy C.
  - Age as a secondary adjustment. This is considered only if justified by the sample and data. It is not part of the primary analysis.
- **Not part of the primary model:** gender, subjective childhood SES, and any other covariate.

---

## 12. Limitations and assumptions

1. **Pilot only.** The pilot participant cannot answer the research question.
2. **Post-artifact threshold pending.** For all participants other than the pilot participant, the threshold can be checked only after EEG processing. Pre-artifact counts overestimate the trials that will remain.
3. **Coding note for a confirmed exclusion.** The incongruent pattern is consistent with flanker-driven responding, but behavioural data cannot distinguish that from an incongruent-only coding fault. No recoding was applied, and none is proposed here.
4. **Coding-based exclusion.** It rests on the reversed-mapping evidence. A block-wise response recoding could be proposed as a new analysis rule, but it is not applied here.
5. **Trial 405.** Its primary estimate uses wavelet-tail samples that reach the padding-affected zone. The effect is quantified (+0.008 dB), and the artifact screen was checked. The residual uncertainty is documented but not eliminated.
6. **Practice block.** The first 10 stimuli are excluded based on an inference from the event count (section 2).
7. **Artifact rule.** D depends on whether the VEOG rule is applied (Strategy A: 0.06 dB; Strategy C: 0.44 dB). The VEOG threshold is adapted, not validated for Flanker data.
8. **QC flags and threshold.** The 25 %, 10-point, and 30-trial values are project heuristics, not validated standards.
9. **Calibration.** The synthetic-signal check confirms internal consistency and linearity. It does not verify against an external reference.
10. **Total power.** Includes phase-locked (stimulus-evoked) activity. It is not induced theta and must be described that way.
11. **Education coding.** The TSV has three labels. The six-level description in the JSON cannot be checked against the data. "Bachelor's or higher" combines levels that the JSON lists separately.
12. **Parental education variable.** It is the highest level among the parents or guardians the participant lived with at age 10, not a single parent's level.
13. **Bootstrap intervals.** Trial-level, within one participant, descriptive only.
14. **Mapping assumption.** The validator's usable-count definitions are verified to match the EEG candidate definitions for the pilot participant only. For other participants this is an assumption.
15. **Reader warnings.** The BrainVision reader warns about five channels with no montage position. This is harmless because channel types are set explicitly.

---

## 13. Verification (pilot participant)

Script: `lock_verify_v3_sub016.py`. Output: `lock_v3_checks_sub016.csv`.

**Result: 47 checks passed, 0 failed.**

- Events, trial selection, and identity with the pilot, v1, and v2 candidate flags: 12 checks.
- Reference, EOG, filter, and filter-edge boundary: 11 checks.
- Morlet support, screen coverage, and calibration: 7 checks.
- Window-specific edge sets (S1 = 406–410; S3 = 405–410; trial 405 kept in primary and excluded from sensitivity): 5 checks.
- Screens and trial 405 screen check: 3 checks.
- Power, averaging order, threshold, trial counts, and exclusion consistency: 9 checks.

### 13.1 Final pilot-participant numbers

- Primary trial counts: **178 congruent / 126 incongruent**. D = **0.435 dB**.
- Sensitivity trial counts: **178 congruent / 125 incongruent**. D = **0.661 dB**.
- Required sensitivity (Strategy A): primary **197 / 169**, D = **0.059 dB**; sensitivity **197 / 168**, D = **0.211 dB**.

---

## 14. Files

| File | Content |
|---|---|
| `METHODOLOGY_LOCK_v3.md` | This document |
| `lock_verify_v3_sub016.py` | Pilot-participant verification and locked analysis (filename retained; it matches the script name) |
| `lock_v3_checks_sub016.csv` | 47 checks, all passed |
| `lock_v3_results_sub016.csv` | Primary, sensitivity, reference, and descriptive results |
| `lock_v3_rejection_counts_sub016.csv` | Rejection counts and QC flags by analysis set |
| `lock_v3_trial_table_sub016.csv` | All 410 stimuli: flags, edge sets, reasons, per-trial power |
| `lock_v3_filter_edge_check_sub016.csv` | Filter-edge boundary values |
| `lock_v3_screen_zone_check_sub016.csv` | Trial 405 screen check (full vs truncated at boundary) |
| `lock_v3_run_log_sub016.txt`, `lock_v3_console_stdout.txt` | Run logs |
| `participant_education_v3.py` | Participant decisions and education mapping (validator summaries only) |
| `participant_status_v3.csv` | Status and reason for all 73 Flanker participants |
| `threshold_summary_v3.csv` | Threshold counts and confirmed exclusions |
| `education_mapping_v3.csv` | Source labels and analysis groups |
| `flagged_participant_evidence_v3.csv` | Behavioural evidence for flagged participants |
| `participant_rules_v3.txt` | Participant inclusion rules |

A first run of the pilot script stopped on a bug in the screen-truncation check. Its partial edge-check file was removed before the final run. No earlier version was touched.

---

## 15. Approval requested

Please confirm or change each item before any other participant is processed:

1. **The coding-based confirmed exclusion:** confirm exclusion for reversed response mapping.
2. **The threshold-based confirmed exclusion:** confirm exclusion for the trial threshold, with a coding review recorded.
3. **The conditional participant:** approve processing only for an EEG marker-alignment check, or accept inclusion on the behavioural evidence.
4. **The included-conditionally participant:** include it with a sensitivity analysis excluding it.
5. **Threshold:** 30 artifact-clean correct trials per condition, applied after artifact and edge rules, as a project-specific feasibility/QC rule.
6. **Education:** confirm the three TSV labels as the analysis coding (section 10).
7. **Group-level plan:** confirm the one-way ANOVA, the diagnostic thresholds (group ratio above 2; Levene p < 0.05), and the Welch sensitivity analysis.

I will not process any other participant until you approve.
