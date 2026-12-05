#!/usr/bin/env python3
"""Regenerate `final_summary_v6.json` from documented source inputs, and compare
against the original file to prove the reconstruction is exact.

Background
----------
A read-only investigation established that no script in the project wrote
`final_participant_summary_v6/final_summary_v6.json`. Its contents were
nevertheless shown to be an exact transformation of two inputs:

  1. participant_status_v6/participant_status_v6.csv   (per-participant status)
  2. ds006018 participants.tsv                          (education labels)

This script reconstructs every field that is derivable from those inputs, states
for each field exactly where it comes from, and then compares the reconstruction
to the original JSON. It writes ONLY to a new output location and never touches
the original file.

Field-by-field provenance
-------------------------
  eligible (int)                          count of status rows whose `eligibility`
                                          starts with "ELIGIBLE"
  eligible_ids (list)                     those subs, sorted
  not_eligible (list)                     rows whose `eligibility` starts with
                                          "NOT ELIGIBLE"
  excluded_confirmed (list)              rows whose `eligibility` starts with "EXCLUDED"
  held_out (list)                        rows whose `eligibility` starts with "HELD OUT"
  pending (list)                         rows whose `eligibility` starts with "PENDING"
                                          (empty when no participant is pending)
  parental_education_counts_eligible     count, over `eligible_ids`, of the three
    (dict)                                `Highest_Adult_Edu_Grouped` categories mapped
                                          to the published category labels
  parental_education_missing_among_eligible (int)
                                          number of eligible participants with no
                                          education label in participants.tsv
  eligible_channel_QC_warning (int)      count of eligible with channel_QC_warning True
  eligible_prominent (list)              eligible with PROMINENT_QC_REVIEW True, sorted

Two fields are NOT derivable from those two inputs and are handled explicitly:

  conditional_included (list)
      The v6 status file has no "conditional" marker (sub-073 is simply ELIGIBLE
      there). The conditional designation comes from the earlier v3 status file
      (`methodology_lock_v3/participant_status_v3.csv`, status contains
      "INCLUDED CONDITIONALLY") and the methodology text. This script reconstructs
      it from the v3 status file IF that file is available; otherwise it reports
      the field as NOT DERIVABLE HERE and does not invent it.

  sensitivity_pending_not_run (str)
      A free-text editorial note. There is no source that generates this string.
      It is NOT reconstructed (the script refuses to invent it) and is reported as
      an annotation to be supplied by hand.

Usage
-----
  DS006018_INSPECTION_ROOT=/path/to/inspection \
  DS006018_DATA_DIR=/path/to/ds006018-download \
  python regenerate_final_summary.py \
      --status   /path/participant_status_v6.csv \
      --participants /path/participants.tsv \
      --v3-status /path/participant_status_v3.csv          # optional
      --original /path/final_summary_v6.json               # optional, for comparison
      --out-dir  /path/new/output/dir

Defaults resolve from environment variables and the current directory so the
script runs from the repository root without editing.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

# Category labels exactly as they appear in the original JSON.
CAT_HIGH_SCHOOL = "High school or less"
CAT_SOME_COLLEGE = "Some college or associate degree"
CAT_BACHELOR = "Bachelor's degree or higher"

# Mapping from participants.tsv values to the published category labels.
EDU_MAP = {
    "High School or Less": CAT_HIGH_SCHOOL,
    "Some College or Associate Degree": CAT_SOME_COLLEGE,
    "Bachelor's Degree or Higher": CAT_BACHELOR,
}

CATEGORY_ORDER = [CAT_HIGH_SCHOOL, CAT_SOME_COLLEGE, CAT_BACHELOR]


def _truthy(value) -> bool:
    return str(value).strip().lower() == "true"


def _load_status(path: Path) -> dict:
    with open(path, newline="") as fh:
        return {row["sub"]: row for row in csv.DictReader(fh)}


def _load_education(path: Path) -> dict:
    with open(path, newline="") as fh:
        rows = csv.DictReader(fh, delimiter="\t")
        return {
            row["participant_id"]: EDU_MAP.get(row.get("Highest_Adult_Edu_Grouped"))
            for row in rows
        }


def _classify(status: dict):
    def starts(value, prefix):
        return (value or "").upper().startswith(prefix)

    eligible = sorted(s for s, r in status.items() if starts(r.get("eligibility"), "ELIGIBLE"))
    not_eligible = sorted(s for s, r in status.items() if starts(r.get("eligibility"), "NOT ELIGIBLE"))
    excluded = sorted(s for s, r in status.items() if starts(r.get("eligibility"), "EXCLUDED"))
    held = sorted(s for s, r in status.items() if starts(r.get("eligibility"), "HELD OUT"))
    pending = sorted(s for s, r in status.items() if starts(r.get("eligibility"), "PENDING"))
    return eligible, not_eligible, excluded, held, pending


def _conditional_from_v3(v3_path):
    """Return subs whose v3 status contains 'INCLUDED CONDITIONALLY' (or None)."""
    if not v3_path or not Path(v3_path).exists():
        return None
    with open(v3_path, newline="") as fh:
        return sorted(
            row["sub"]
            for row in csv.DictReader(fh)
            if "INCLUDED CONDITIONALLY" in (row.get("status") or "").upper()
        )


def build_summary(status_path: Path, participants_path: Path, v3_path=None) -> dict:
    status = _load_status(status_path)
    education = _load_education(participants_path)

    eligible, not_eligible, excluded, held, pending = _classify(status)

    counts = Counter(education.get(s) for s in eligible)
    edu_counts = {cat: int(counts.get(cat, 0)) for cat in CATEGORY_ORDER}
    missing_edu = sum(1 for s in eligible if education.get(s) is None)

    qc_warning = sum(1 for s in eligible if _truthy(status[s].get("channel_QC_warning")))
    prominent = sorted(s for s in eligible if _truthy(status[s].get("PROMINENT_QC_REVIEW")))

    summary = {
        "eligible": len(eligible),
        "eligible_ids": eligible,
        "not_eligible": not_eligible,
        "excluded_confirmed": excluded,
        "held_out": held,
        "pending": pending,
        "conditional_included": _conditional_from_v3(v3_path),
        "sensitivity_pending_not_run": None,
        "parental_education_counts_eligible": edu_counts,
        "parental_education_missing_among_eligible": int(missing_edu),
        "eligible_channel_QC_warning": int(qc_warning),
        "eligible_prominent": prominent,
    }
    return summary


# Fields the investigation proved reconstructable from status + participants.
DERIVABLE = [
    "eligible",
    "eligible_ids",
    "not_eligible",
    "excluded_confirmed",
    "held_out",
    "pending",
    "parental_education_counts_eligible",
    "parental_education_missing_among_eligible",
    "eligible_channel_QC_warning",
    "eligible_prominent",
]
# Fields that need another source or are annotations.
CONDITIONAL = "conditional_included"
ANNOTATION = "sensitivity_pending_not_run"


def compare(regenerated: dict, original: dict) -> dict:
    """Compare regenerated vs original. Return a structured report."""
    report = {"derivable": {}, "conditional": {}, "annotation": {}, "all_derivable_match": True}
    for key in DERIVABLE:
        a, b = regenerated.get(key), original.get(key)
        match = a == b
        report["derivable"][key] = match
        if not match:
            report["all_derivable_match"] = False

    cond = regenerated.get(CONDITIONAL)
    if cond is None:
        report["conditional"][CONDITIONAL] = "not_derivable_here"
    else:
        report["conditional"][CONDITIONAL] = (cond == original.get(CONDITIONAL))

    report["annotation"][ANNOTATION] = "not_reconstructed_by_design"
    return report


def main(argv=None) -> int:
    root = Path(os.environ.get("DS006018_INSPECTION_ROOT", Path.cwd()))
    data = Path(os.environ.get("DS006018_DATA_DIR", "ds006018-download"))

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--status", default=str(root / "participant_status_v6" / "participant_status_v6.csv"))
    ap.add_argument("--participants", default=str(data / "participants.tsv"))
    ap.add_argument("--v3-status", default=str(root / "methodology_lock_v3" / "participant_status_v3.csv"))
    ap.add_argument("--original", default=str(root / "final_participant_summary_v6" / "final_summary_v6.json"))
    ap.add_argument("--out-dir", default=str(root / "regenerated_final_summary"))
    args = ap.parse_args(argv)

    status_path = Path(args.status)
    participants_path = Path(args.participants)
    v3_path = Path(args.v3_status) if args.v3_status else None
    original_path = Path(args.original) if args.original else None

    if not status_path.exists():
        sys.exit(f"ERROR: status file not found: {status_path}")
    if not participants_path.exists():
        sys.exit(f"ERROR: participants.tsv not found: {participants_path}\n"
                 f"       Provide --participants or set DS006018_DATA_DIR.")

    regenerated = build_summary(status_path, participants_path, v3_path)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Write regenerated JSON with a clearly-marked placeholder for the annotation
    # so a missing editorial string is never mistaken for a reconstructed one.
    write_obj = dict(regenerated)
    write_obj[ANNOTATION] = "ANNOTATION_NOT_RECONSTRUCTED: supply by hand (see report)"
    (out_dir / "final_summary_v6.regenerated.json").write_text(json.dumps(write_obj, indent=2) + "\n")

    lines = ["Regeneration report for final_summary_v6.json", "=" * 48, ""]
    lines.append(f"status input      : {status_path}")
    lines.append(f"participants input: {participants_path}")
    lines.append(f"v3 status input   : {v3_path if v3_path and v3_path.exists() else 'NOT FOUND'}")
    lines.append(f"original for cmp  : {original_path if original_path and original_path.exists() else 'NOT PROVIDED'}")
    lines.append("")

    exit_code = 0
    if original_path and original_path.exists():
        original = json.loads(original_path.read_text())
        report = compare(regenerated, original)
        lines.append("Field-by-field comparison (regenerated vs original):")
        lines.append("")
        lines.append(f"{'field':52s} result")
        lines.append("-" * 72)
        for key in DERIVABLE:
            lines.append(f"{key:52s} {'MATCH' if report['derivable'][key] else 'MISMATCH'}")
        cond_res = report["conditional"][CONDITIONAL]
        cond_str = cond_res if isinstance(cond_res, str) else ("MATCH" if cond_res else "MISMATCH")
        lines.append(f"{CONDITIONAL:52s} {cond_str}")
        lines.append(f"{ANNOTATION:52s} {report['annotation'][ANNOTATION]}")
        lines.append("")
        if report["all_derivable_match"] and cond_res in (True, "not_derivable_here"):
            lines.append("RESULT: All 10 fields derivable from status+participants MATCH exactly.")
            if cond_res is True:
                lines.append("        conditional_included also MATCHES (recovered from v3 status).")
            else:
                lines.append("        conditional_included NOT compared (v3 status unavailable).")
            lines.append(f"        Not reconstructed by design: {ANNOTATION} (free-text annotation).")
        else:
            lines.append("RESULT: MISMATCH detected - investigate before use.")
            exit_code = 1
    else:
        lines.append("No original provided; comparison skipped. Regenerated fields written to:")
        lines.append(f"  {out_dir / 'final_summary_v6.regenerated.json'}")
        lines.append("NOTE: 'conditional_included' is only reproduced if --v3-status exists;")
        lines.append(f"      '{ANNOTATION}' is never reconstructed (annotation).")

    (out_dir / "regeneration_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWrote: {out_dir / 'final_summary_v6.regenerated.json'}")
    print(f"Wrote: {out_dir / 'regeneration_report.txt'}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
