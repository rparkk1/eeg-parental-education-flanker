#!/usr/bin/env python3
"""Compile the v5 participant-level status table for all 73 Flanker participants. Reads run outputs only.

Writes NEW files to ~/ds006018_inspection/participant_status_v5/. No group-level statistic, no education
variable. Eligibility = primary threshold (30 correct artifact-clean trials per condition) after response/RT,
artifact (Strategy C) and boundary exclusions. Channel-QC items are warnings, not exclusions.
"""
import json
import sys
import os
from pathlib import Path

import pandas as pd

H = Path(os.environ.get("DS006018_INSPECTION_ROOT", Path.cwd()))
OUT = H / "participant_status_v6"
OUT.mkdir(parents=True, exist_ok=True)
NAMES = ["participant_status_v6.csv", "boundary_checks_v6.csv", "channel_qc_warnings_v6.csv",
         "frontal_residual_v6.csv"]
for n in NAMES:
    if (OUT / n).exists():
        sys.exit(f"refusing to overwrite {OUT / n}")

PROMINENT = ["sub-064", "sub-037", "sub-030", "sub-045"]
ALL = [f"sub-{i:03d}" for i in range(1, 74)]
EXCL = {"sub-001": "EXCLUDED (confirmed): response mapping reversed; correct-response classification unreliable",
        "sub-012": "EXCLUDED (confirmed): 3 correct incongruent trials before artifact screening (below 30); not processed"}
HELD = {"sub-063": "HELD OUT: awaiting separate authorization for EEG-level marker-alignment check; not processed"}

review = pd.read_csv(H / "channel_qc_review_v4" / "channel_qc_manual_review_summary_all32_v4.csv").set_index("sub")
val = pd.read_csv(H / "flanker_validation" / "trial_level_all_stimuli.csv")

rows, bnd_rows, cq_rows, res_rows = [], [], [], []
for sub in ALL:
    r = {"sub": sub}
    if sub in EXCL or sub in HELD:
        r.update(v5_status="NOT PROCESSED", eligibility=EXCL.get(sub) or HELD.get(sub))
        rows.append(r)
        continue
    d6 = H / "pipeline_v6" / "runs" / sub
    d = d6 if (d6 / f"summary_{sub}.json").exists() else H / "pipeline_v5" / "runs" / sub
    r["run_source"] = "v6 rerun" if d == d6 else "v5 (completed; unaffected by v6 change)"
    sj = d / f"summary_{sub}.json"
    if not sj.exists():
        r.update(v5_status="NOT RUN", eligibility="ERROR: no run output")
        rows.append(r)
        continue
    s = json.load(open(sj))
    r["v5_status"] = s["status"]
    r["stop_reason"] = s.get("stop_reason", "")
    r["checks_failed"] = s.get("checks_failed")
    dn = s.get("definition_note", {})
    cand = dn.get("candidates_corrected_RT_cong_inc") or [None, None]
    r["candidates_cong"], r["candidates_inc"] = cand
    if s["status"].startswith("COMPLETED"):
        met = bool(s.get("primary_threshold_met"))
        r["eligibility"] = ("ELIGIBLE: primary threshold met after response/RT, artifact and boundary exclusions" if met
                            else "NOT ELIGIBLE: primary threshold not met after response/RT, artifact and boundary exclusions")
    elif s["status"] == "STOPPED_RESIDUAL_ARTIFACT":
        r["eligibility"] = "PENDING: residual abnormal signal in a retained trial (stop; report and review)"
    else:
        r["eligibility"] = f"PENDING: {s['status']} ({s.get('stop_reason', '')})"

    p = s.get("primary", {})
    r["primary_cong"], r["primary_inc"] = p.get("congruent"), p.get("incongruent")
    sc = s.get("sensitivity_C_500", {})
    r["sens_C500_cong"], r["sens_C500_inc"] = sc.get("congruent"), sc.get("incongruent")
    sa = s.get("required_sensitivity_A_400", {})
    r["sensA400_cong"], r["sensA400_inc"] = sa.get("congruent"), sa.get("incongruent")
    sa5 = s.get("supplementary_A_500", {})
    r["supA500_cong"], r["supA500_inc"] = sa5.get("congruent"), sa5.get("incongruent")

    bc = s.get("boundary_checks", {})
    r["start_excluded_primary"] = bc.get("start", {}).get("primary_window_begins_before_boundary", [])
    r["end_excluded_primary"] = bc.get("end", {}).get("primary_window_ends_at_or_after_boundary", [])
    r["start_boundary_s"] = bc.get("start", {}).get("boundary_s")
    r["end_boundary_s"] = bc.get("end", {}).get("boundary_s")
    r["start_excluded_primary"] = ",".join(map(str, r["start_excluded_primary"]))
    r["end_excluded_primary"] = ",".join(map(str, r["end_excluded_primary"]))
    r["frontal_residual_rows"] = s.get("frontal_residual_check", {}).get("rows", s.get("residual_artifact_check", {}).get("residual_rows"))
    r["rule_implementation_mismatches"] = len(s.get("rule_implementation_check", {}).get("mismatches", [])) if s.get("rule_implementation_check") else ""
    info = s.get("information_only_EOG_mastoid_over200_in_retained_screens", {})
    r["info_only_VEOG_over200_retained"] = info.get("VEOG", "")
    r["info_only_HEOG_over200_retained"] = info.get("HEOG", "")
    r["info_only_LM_RM_over200_retained"] = (f"{info.get('LM', '')}/{info.get('RM', '')}" if info else "")
    r["screen_zone_decision_changes"] = s.get("screen_zone_check", {}).get("decision_changes")

    qf = d / f"qc_flags_{sub}.csv"
    if qf.exists():
        q = pd.read_csv(qf).iloc[0]
        r["rejected_pct_cong_primary"] = q.rejected_pct_cong
        r["rejected_pct_inc_primary"] = q.rejected_pct_inc
        r["QC_warning_rejection_over25_inc"] = bool(q.QC_warning_over_25pct_inc)
        r["QC_warning_rejection_over25_cong"] = bool(q.QC_warning_over_25pct_cong)
        r["QC_review_flag_diff_ge10"] = bool(q.review_flag_diff_ge_10pts)
        r["diff_points_inc_minus_cong"] = q.diff_points_inc_minus_cong

    cqw = s.get("channel_qc", {})
    flagged = cqw.get("flagged_primary_or_mastoid", [])
    r["channel_QC_warning"] = bool(cqw.get("warning", False))
    r["channel_QC_flagged"] = "; ".join(flagged)
    r["channel_QC_classification"] = (review.loc[sub, "classification"] if sub in review.index else "")
    r["PROMINENT_QC_REVIEW"] = sub in PROMINENT
    if sub in review.index:
        cq_rows.append({"sub": sub, "flagged": r["channel_QC_flagged"],
                        "classification": review.loc[sub, "classification"],
                        "pm_max_abs_filtered_uV": review.loc[sub, "pm_max_abs_filtered_uV"],
                        "Fz_filt_std_uV": review.loc[sub, "Fz_filt_std_uV"],
                        "frac_samples_over200": review.loc[sub, "frac_samples_over200_flagged"],
                        "prominent": sub in PROMINENT})
    rc = d / f"frontal_residual_check_{sub}.csv"
    if rc.exists() and len(pd.read_csv(rc)):
        res_rows.append({"sub": sub, **pd.read_csv(rc).groupby("stim_no").channel.apply(lambda x: ",".join(sorted(set(x)))).reset_index().to_dict("list")})
    bcf = pd.read_csv(d / f"boundary_checks_{sub}.csv") if (d / f"boundary_checks_{sub}.csv").exists() else None
    if bcf is not None:
        for _, b in bcf.iterrows():
            bnd_rows.append({"sub": sub, "boundary": b.boundary, "analysis_window": b.analysis_window,
                             "excluded_stimuli": b.excluded_stimuli})
    rows.append(r)

df = pd.DataFrame(rows).sort_values("sub").reset_index(drop=True)
df.to_csv(OUT / "participant_status_v6.csv", index=False)
pd.DataFrame(bnd_rows).to_csv(OUT / "boundary_checks_v6.csv", index=False)
pd.DataFrame(cq_rows).to_csv(OUT / "channel_qc_warnings_v6.csv", index=False)
pd.DataFrame(res_rows).to_csv(OUT / "frontal_residual_v6.csv", index=False)
print(df["eligibility"].str.split(":").str[0].value_counts().to_string())
print(df.v5_status.value_counts().to_string())
