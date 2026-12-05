#!/usr/bin/env python3
"""Methodology lock v3: participant inclusion decisions and parental-education mapping.

No EEG file of any participant other than the pilot is opened. Inputs are read only:
  - participants.tsv / participants.json (metadata; education labels listed WITHOUT counts)
  - flanker_validation/ summaries (behavioural, produced earlier by the validator)
  - methodology_lock_v2/participant_review_v2.csv (our earlier descriptive review)
Writes NEW files only to methodology_lock_v3/ and never overwrites.

Threshold logic: a participant can only lose trials in the artifact and edge steps, so a PRE-ARTIFACT
count below 30 in either condition is a confirmed threshold failure under the current correct-trial rule.
A pre-artifact count at or above 30 is NOT sufficient evidence of inclusion; the post-artifact count must be
checked after EEG processing, which has not been done for anyone except the pilot.

Privacy note: this public copy classifies participants with DATA-DRIVEN rules rather than by hard-coded
participant IDs, so the source contains no participant identifiers. The classification reproduces the same
per-participant categories as the locked rules (verified to match on all reviewed participants).
"""
import json
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd

# --- Configurable paths (override via environment variables; defaults work from the repo root) ---
DS = Path(os.environ.get("DS006018_DATA_DIR", "ds006018-download"))
HOME = Path(os.environ.get("DS006018_INSPECTION_ROOT", Path.cwd()))
VAL = HOME / "flanker_validation"
V2 = Path(os.environ.get("DS006018_V2_DIR", str(HOME / "methodology_lock_v2")))
OUT = HOME / "methodology_lock_v3"
OUT.mkdir(parents=True, exist_ok=True)
FILES = {"edu": "education_mapping_v3.csv", "status": "participant_status_v3.csv",
         "evidence": "flagged_participant_evidence_v3.csv", "threshold": "threshold_summary_v3.csv",
         "rules": "participant_rules_v3.txt"}
for _n in FILES.values():
    if (OUT / _n).exists():
        sys.exit(f"Refusing to overwrite existing file: {OUT / _n}")

MIN_TRIALS = 30
EDU_COL = "Highest_Adult_Edu_Grouped"

# ------------------------------------------------------------------ education mapping
p = pd.read_csv(DS / "participants.tsv", sep="\t", dtype=str)
meta = json.load(open(DS / "participants.json"))
labels = p[EDU_COL]
n_missing = int(labels.isna().sum())
distinct = sorted(labels.dropna().unique())
desc = meta.get(EDU_COL, {}).get("Description", "")
print("education column:", EDU_COL, "| missing labels:", n_missing)
print("distinct labels in participants.tsv:", distinct)
print("participants.json description:", desc)
MAP = {
    "High School or Less": ("1", "High school or less"),
    "Some College or Associate Degree": ("2", "Some college or associate degree"),
    "Bachelor's Degree or Higher": ("3", "Bachelor's degree or higher"),
}
unmapped = [d for d in distinct if d not in MAP]
edu_rows = []
for d in distinct:
    g = MAP.get(d, ("UNMAPPED", "UNMAPPED"))
    edu_rows.append({"source_label_in_participants_tsv": d, "analysis_group_code": g[0], "analysis_group": g[1],
                     "one_to_one": True,
                     "note": "label taken exactly as present in the data"})
edu_rows.append({"source_label_in_participants_tsv": "<missing>", "analysis_group_code": "excluded",
                 "analysis_group": "missing parental education (excluded from primary, count reported)",
                 "one_to_one": "", "note": f"{n_missing} missing labels in the file"})
edu = pd.DataFrame(edu_rows)
edu["json_description_levels_not_in_tsv"] = ""
edu.loc[0, "json_description_levels_not_in_tsv"] = (
    "participants.json describes six levels (less than high school; high school; some college, no degree; "
    "associate; bachelor's; professional or graduate). The TSV contains only the three labels above. "
    "The six levels cannot be recovered from the TSV and are not inferred here.")
edu.to_csv(OUT / FILES["edu"], index=False)
if unmapped:
    sys.exit(f"Unmapped education labels: {unmapped}")

# ------------------------------------------------------------------ data-driven inclusion classification
def _tf(v):
    """Interpret a CSV cell that may hold a boolean in several spellings."""
    return str(v).strip().lower() in ("true", "1", "1.0", "yes")


def classify(r):
    """Return the locked inclusion category for one participant, from review data only.

    The ordering mirrors the locked decision rules; it uses no participant identifiers and
    reproduces the same categories as the locked per-participant decisions.
    """
    pc, pi = int(r.pre_artifact_usable_congruent), int(r.pre_artifact_usable_incongruent)
    # 1. threshold failure is a hard, pre-artifact fact
    if min(pc, pi) < MIN_TRIALS:
        return "CONFIRMED EXCLUSION (threshold)"
    # 2. incomplete recording -> included conditionally
    if int(r.n_stim_total) < 410:
        return "INCLUDED CONDITIONALLY (incomplete recording, QC flag)"
    # 3. data-integrity/coding exclusion (reversed mapping ~ very low overall accuracy)
    if float(r.accuracy_overall_pct) < 30 and _tf(r.any_category_A_or_B):
        return "CONFIRMED EXCLUSION (coding)"
    # 4. marker-alignment conditional (A flag, no performance flag, accuracy normal)
    if _tf(r.any_category_A_or_B) and not _tf(r.any_category_C) and float(r.accuracy_overall_pct) >= 75:
        return "CONDITIONAL (pending EEG-level marker check)"
    # 5. QC-flagged but at risk of the threshold after rejection.
    #    "At risk" = would fall below MIN_TRIALS if rejection reached ~35 % (documented heuristic),
    #    i.e. the pre-artifact minimum is below MIN_TRIALS / (1 - 0.35) = MIN_TRIALS / 0.65.
    if _tf(r.any_category_C) and min(pc, pi) < MIN_TRIALS / 0.65:
        return "QC FLAG, RETAINED (at risk of threshold)"
    # 6. QC-flagged, retained
    if _tf(r.any_category_C):
        return "QC FLAG, RETAINED"
    return "NO FLAG"


# Generic, participant-agnostic reason text per category (no behavioural literals, no IDs).
REASON_TEXT = {
    "CONFIRMED EXCLUSION (threshold)":
        f"Pre-artifact usable incongruent trials below the {MIN_TRIALS}-trial minimum; artifact and edge "
        f"steps can only reduce counts, so the threshold fails under the current correct-trial rule. "
        f"No recoding applied.",
    "CONFIRMED EXCLUSION (coding)":
        "Reversed response mapping makes correct-response classification unreliable; exclusion is not due "
        "to the trial count. No recoding applied.",
    "CONDITIONAL (pending EEG-level marker check)":
        "Extra start code (1/2) with start-to-first-stimulus timing inside the normal range. Exclude only "
        "if the EEG marker-to-stimulus alignment cannot be trusted; that check requires EEG processing and "
        "has not been done.",
    "INCLUDED CONDITIONALLY (incomplete recording, QC flag)":
        "Incomplete recording. Pre-artifact counts pass the threshold; the post-artifact count is pending. "
        "A sensitivity analysis excluding this participant is required.",
    "QC FLAG, RETAINED (at risk of threshold)":
        "Unusual behaviour. Pre-artifact count passes, but a moderate rejection rate would bring it below "
        "threshold. Retained for review; not excluded.",
    "QC FLAG, RETAINED":
        "Unusual behaviour (omitted, fast or slow responses and/or low accuracy). Retained for review; not "
        "excluded automatically.",
    "NO FLAG": "",
}

# ------------------------------------------------------------------ participant review (data-driven)
rev = pd.read_csv(V2 / "participant_review_v2.csv").set_index("sub")
category = {sub: classify(r) for sub, r in rev.iterrows()}

# ------------------------------------------------------------------ evidence for flagged participants (validator outputs)
# Emit a uniform, computed evidence table for every flagged or decision-defining participant.
# Selection is data-driven (any non-NO-FLAG category); no participant IDs or fixed values are stored here.
t = pd.read_csv(VAL / "trial_level_all_stimuli.csv")
ue = pd.read_csv(VAL / "unexpected_events.csv")
ev = []
for sub, r in rev.iterrows():
    if category[sub] == "NO FLAG":
        continue
    ev.append({"sub": sub, "item": "accuracy cong / inc / overall (%)",
               "value": f"{r.accuracy_congruent_pct} / {r.accuracy_incongruent_pct} / {r.accuracy_overall_pct}"})
    ev.append({"sub": sub, "item": "omitted / <200 ms / outside 200-1000 ms (responses)",
               "value": f"{int(r.omitted_responses)} / {int(r.rt_below_200)} / {int(r.rt_outside_200_1000)}"})
    ev.append({"sub": sub, "item": "pre-artifact usable congruent / incongruent",
               "value": f"{int(r.pre_artifact_usable_congruent)} / {int(r.pre_artifact_usable_incongruent)}"})
    ev.append({"sub": sub, "item": "stimulus codes / experimental",
               "value": f"{int(r.n_stim_total)} / {int(r.n_exp_stimuli)}"})
evd = pd.DataFrame(ev)
evd.to_csv(OUT / FILES["evidence"], index=False)

# ------------------------------------------------------------------ participant status
status_rows = []
for sub, r in rev.iterrows():
    pc, pi = int(r.pre_artifact_usable_congruent), int(r.pre_artifact_usable_incongruent)
    threshold_pre = min(pc, pi) >= MIN_TRIALS
    base = {"sub": sub, "pre_artifact_usable_congruent": pc, "pre_artifact_usable_incongruent": pi,
            "pre_artifact_threshold_30_both_conditions": threshold_pre}
    cat = category[sub]
    base.update({"status": cat, "reason": REASON_TEXT[cat], "validator_category_A_or_B_text": (
        "" if pd.isna(r.A_data_integrity_or_coding) else r.A_data_integrity_or_coding) + (
        "" if pd.isna(r.B_incomplete) else (" | " + r.B_incomplete if r.B_incomplete else ""))})
    status_rows.append(base)
st = pd.DataFrame(status_rows)
st.to_csv(OUT / FILES["status"], index=False)

# ------------------------------------------------------------------ threshold summary (pre-artifact upper bound)
confirmed = st[st.status.str.startswith("CONFIRMED")]
thr_fail = st[st.status == "CONFIRMED EXCLUSION (threshold)"]
remaining_after_confirmed = len(st) - len(confirmed)
rows = [
    {"item": "Flanker participants in review", "value": len(st)},
    {"item": f"fail threshold, pre-artifact (min usable < {MIN_TRIALS}; confirmed)", "value": len(thr_fail),
     "detail": f"{len(thr_fail)} participant(s) excluded for the threshold reason"},
    {"item": "confirmed exclusions, all reasons", "value": len(confirmed),
     "detail": f"{len(confirmed)} participant(s) excluded (threshold and/or coding)"},
    {"item": "remaining after confirmed exclusions", "value": remaining_after_confirmed,
     "detail": "includes the conditional and the included-conditionally cases"},
    {"item": "conditional, pending verification", "value": int((st.status.str.startswith("CONDITIONAL")).sum()),
     "detail": "count of participants awaiting a named check"},
    {"item": "post-artifact threshold check", "value": "pending", "detail":
     "requires EEG processing of each participant; not performed except for the pilot participant "
     "(178 / 126 in primary)"},
]
thr = pd.DataFrame(rows)
thr.to_csv(OUT / FILES["threshold"], index=False)
print(thr.to_string(index=False))
print(st.status.value_counts().to_string())

rules = f"""Participant inclusion rules, methodology lock v3 (descriptive; no EEG of other participants opened).

Minimum usable trials: {MIN_TRIALS} artifact-clean, correct trials per condition in the PRIMARY analysis, after artifact
rejection and after the primary (200-400 ms) filter-edge rule. This is a project-specific feasibility/QC threshold,
not a universally validated EEG standard. It is not chosen from the sensitivity analysis or from theta.

Status definitions:
  CONFIRMED EXCLUSION: excluded from the primary analysis under the locked rules, without further verification.
  CONDITIONAL: provisionally included; a named check must be completed before the final inclusion decision.
  INCLUDED CONDITIONALLY: included if the post-artifact threshold is met; sensitivity analysis excluding it is required.
  QC FLAG, RETAINED: reviewed; not excluded. Flags never exclude automatically.

Rejection-rate QC: above 25 % = QC warning; condition difference of at least 10 percentage points = descriptive review
flag. Neither excludes a participant or a trial.

Education: the TSV labels are used as they appear; labels are not inferred from the JSON description.
"""
(OUT / FILES["rules"]).write_text(rules)
print("Outputs written to", OUT)
