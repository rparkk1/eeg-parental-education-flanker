#!/usr/bin/env python3
"""Read-only trial-structure validation of the ds006018 Flanker task, all participants (v2).

Reads ONLY:  sub-*/eeg/sub-*_task-flanker_events.tsv
             sub-*/eeg/sub-*_task-flanker_eeg.vmrk
No .eeg or .vhdr file is opened, no EEG is processed, and no dataset file is written.
Outputs are new files under ~/ds006018_inspection/flanker_validation/.

Rules (ERP CORE Flankers ERN-LRP .sce / BDF_ERN.txt, confirmed in earlier steps):
  stimulus codes  11 compatible/target L, 12 compatible/target R,
                  21 incompatible/target L, 22 incompatible/target R
  response codes  hand*100 + flanker*10 + target (hand 1=left, 2=right)
                  response suffix (last 2 digits) must equal the stimulus code
  correct         hand digit == target digit
  the response must be the event IMMEDIATELY after its stimulus (ERP CORE binlister)
  RT window       200-1000 ms, raw stimulus-code onset to response onset
  task-start marker: a single 1 or 2 before the first stimulus (duplicates < 50 ms collapsed)
"""
import csv
import math
import re
import statistics
from collections import Counter
import os
from pathlib import Path

# --- Configurable paths (override via environment variables; defaults work from the repo root) ---
DS = Path(os.environ.get("DS006018_DATA_DIR", "ds006018-download"))
_ROOT = Path(os.environ.get("DS006018_INSPECTION_ROOT", Path.cwd()))
OUT = _ROOT / "flanker_validation"
OUT.mkdir(parents=True, exist_ok=True)

STIM = ("11", "12", "21", "22")
CONG = ("11", "12")
N_PRACTICE = 10
N_EXP = 400
N_PER_CODE = 100
BLOCK_SIZE = 40
N_BLOCKS = 10
BREAK_GAP = 5.0
SCREEN_LAG = 2.0
DUP_WINDOW = 0.05
RT_MIN_MS, RT_MAX_MS = 200.0, 1000.0
SHIFT_MS = 20.0                       # sensitivity only: stimulus-code shift if applied later
REF_N_STIM = 410
REF_BREAKS = [10 + 40 * k for k in range(10)]
OK_STATUSES = ("correct_in_window", "incorrect_in_window", "correct_rt_out", "incorrect_rt_out")


def norm(raw):
    v = raw.strip()
    if v == "boundary":
        return "boundary"
    return re.sub(r"^S\s*", "", v).replace(" ", "")


def kind(code):
    if code == "boundary":
        return "boundary"
    if code in ("1", "2"):
        return "start"
    if code in STIM:
        return "stim"
    if len(code) == 3 and set(code) <= set("12"):
        return "resp"
    return "other"


def read_events(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    ev = []
    for r in rows:
        code = norm(r["value"])
        ev.append({"t": float(r["onset"]), "s": int(float(r["sample"])),
                   "code": code, "kind": kind(code)})
    return ev


def read_vmrk_samples(path):
    out = []
    with open(path, encoding="latin-1") as f:
        for line in f:
            m = re.match(r"^Mk(\d+)=([^,]*),([^,]*),(-?\d+),", line)
            if m:
                out.append(int(m.group(4)) - 1)
    return out


def analyse(sub_dir):
    sub = sub_dir.name
    eeg = sub_dir / "eeg"
    E = read_events(eeg / f"{sub}_task-flanker_events.tsv")
    vm = read_vmrk_samples(eeg / f"{sub}_task-flanker_eeg.vmrk")
    unexpected, screen, trials = [], [], []

    def add_unexp(typ, i, detail, phase=""):
        if 0 <= i < len(E):
            t, code = round(E[i]["t"], 3), E[i]["code"]
        else:
            t, code = "", ""
        unexpected.append({"sub": sub, "type": typ, "phase": phase, "event_index": i,
                           "time_s": t, "code": code, "detail": detail})

    sorted_ok = all(E[k]["s"] <= E[k + 1]["s"] for k in range(len(E) - 1))
    vmrk_ok = len(vm) == len(E) and all(vm[k] == E[k]["s"] for k in range(len(E)))
    if not vmrk_ok:
        add_unexp("vmrk_mismatch", -1, f"tsv events={len(E)} vmrk markers={len(vm)}")
    if not sorted_ok:
        add_unexp("tsv_not_sorted", -1, "")

    stim_ix = [k for k, e in enumerate(E) if e["kind"] == "stim"]
    resp_all = [k for k, e in enumerate(E) if e["kind"] == "resp"]
    start_raw = [k for k, e in enumerate(E) if e["kind"] == "start"]
    bnd_ix = [k for k, e in enumerate(E) if e["kind"] == "boundary"]
    oth_ix = [k for k, e in enumerate(E) if e["kind"] == "other"]
    for k in oth_ix:
        add_unexp("other_code", k, "code outside the documented set")

    # task-start marker: collapse duplicates (<50 ms), require exactly one, before first stimulus
    eff = []
    dup = 0
    for k in start_raw:
        if eff and (E[k]["t"] - E[eff[-1]]["t"]) < DUP_WINDOW:
            dup += 1
        else:
            eff.append(k)
    start_codes = "/".join(sorted(set(E[k]["code"] for k in start_raw))) if start_raw else "none"
    start_ok = len(eff) == 1 and bool(stim_ix) and eff[0] < stim_ix[0]
    lead = round(E[stim_ix[0]]["t"] - E[eff[0]]["t"], 3) if (eff and stim_ix) else ""
    if not start_ok:
        add_unexp("start_marker_anomaly", eff[0] if eff else -1,
                  f"effective start markers={len(eff)}, codes={start_codes}")
    bnd_ok = len(bnd_ix) == 1 and bnd_ix[0] == 0
    if not bnd_ok:
        add_unexp("boundary_anomaly", bnd_ix[0] if bnd_ix else -1, f"boundary count={len(bnd_ix)}")

    # stimulus gaps -> break positions
    gaps = [(n + 1, E[stim_ix[n + 1]]["t"] - E[stim_ix[n]]["t"]) for n in range(len(stim_ix) - 1)]
    break_after = [n for n, d in gaps if d > BREAK_GAP]
    break_match = break_after == REF_BREAKS

    # trial level: every stimulus with the event immediately after it
    paired = set()
    for n, i in enumerate(stim_ix, start=1):
        phase = "practice" if n <= N_PRACTICE else "experimental"
        st = E[i]
        code = st["code"]
        cond = "congruent" if code in CONG else "incongruent"
        row = {"sub": sub, "phase": phase, "stim_no": n, "event_index": i,
               "stim_code": code, "condition": cond, "stim_time_s": round(st["t"], 3),
               "next_event": "", "resp_code": "", "hand": "", "rt_ms": "",
               "correct": "", "status": ""}
        if i + 1 >= len(E):
            row["next_event"] = "end_of_file"
            row["status"] = "missing_response"
            add_unexp("missing_response", i, "no event after stimulus", phase)
        else:
            nxt = E[i + 1]
            row["next_event"] = nxt["kind"] if nxt["kind"] != "resp" else "response"
            if nxt["kind"] != "resp":
                row["status"] = "missing_response"
                add_unexp("missing_response", i, f"next event is {nxt['kind']} ({nxt['code']})", phase)
            else:
                paired.add(i + 1)
                rc = nxt["code"]
                rt_ms = (nxt["t"] - st["t"]) * 1000.0
                row["resp_code"] = rc
                row["hand"] = "left" if rc[0] == "1" else "right"
                row["rt_ms"] = round(rt_ms, 1)
                if rc[1:] != code:
                    row["status"] = "suffix_mismatch"
                    add_unexp("suffix_mismatch", i + 1, f"response {rc} vs stimulus {code}", phase)
                else:
                    correct = rc[0] == rc[2]
                    row["correct"] = 1 if correct else 0
                    if RT_MIN_MS <= rt_ms <= RT_MAX_MS:
                        row["status"] = "correct_in_window" if correct else "incorrect_in_window"
                    else:
                        row["status"] = "correct_rt_out" if correct else "incorrect_rt_out"
                        add_unexp("rt_outside_200_1000", i + 1, f"RT {rt_ms:.1f} ms, response {rc}", phase)
        trials.append(row)

    # unpaired responses: break/rest/feedback/pre-task screen presses vs trial extras
    n_pretask = n_break = 0
    for k in resp_all:
        if k in paired:
            continue
        prev = [s for s in stim_ix if s < k]
        after = [s for s in stim_ix if s > k]
        t = E[k]["t"]
        if not prev:
            cls, lag = "pretask_screen", ""
            n_pretask += 1
        else:
            p = prev[-1]
            lag = round(t - E[p]["t"], 3)
            if lag > SCREEN_LAG:
                if not after or (E[after[0]]["t"] - E[p]["t"]) > BREAK_GAP:
                    cls = "screen_break"
                    n_break += 1
                else:
                    cls = "unexpected_late"
            else:
                cls = "extra_within_trial"
        if cls in ("pretask_screen", "screen_break"):
            screen.append({"sub": sub, "event_index": k, "time_s": round(t, 3),
                           "code": E[k]["code"], "class": cls, "lag_from_last_stim_s": lag})
        else:
            add_unexp(cls, k, f"unpaired response, lag {lag} s after last stimulus")

    # summaries
    exp_rows = [r for r in trials if r["phase"] == "experimental"]
    prac_rows = [r for r in trials if r["phase"] == "practice"]
    exp_codes = [r["stim_code"] for r in exp_rows]
    n_exp = len(exp_rows)
    code_counts = {c: exp_codes.count(c) for c in STIM}
    exact100 = n_exp == N_EXP and all(code_counts[c] == N_PER_CODE for c in STIM)
    blocks_ok = 0
    for b in range(N_BLOCKS):
        blk = exp_codes[b * BLOCK_SIZE:(b + 1) * BLOCK_SIZE]
        c = Counter(blk)
        if len(blk) == BLOCK_SIZE and all(c[x] == 10 for x in STIM):
            blocks_ok += 1

    ok_rows = [r for r in exp_rows if r["status"] in OK_STATUSES]
    usable = [r for r in exp_rows if r["status"] == "correct_in_window"]
    ucode = Counter(r["stim_code"] for r in usable)
    usable_cong = ucode["11"] + ucode["12"]
    usable_incong = ucode["21"] + ucode["22"]

    # sensitivity: if the 20 ms stimulus shift were applied, RT would fall by 20 ms
    shifted_ok = [r for r in ok_rows if r["correct"] == 1 and
                  RT_MIN_MS <= float(r["rt_ms"]) - SHIFT_MS <= RT_MAX_MS]
    sh_cong = sum(1 for r in shifted_ok if r["condition"] == "congruent")
    sh_incong = sum(1 for r in shifted_ok if r["condition"] == "incongruent")

    def n_(cond, corr):
        return sum(1 for r in ok_rows if r["condition"] == cond and r["correct"] == corr)

    cC, cI, iC, iI = n_("congruent", 1), n_("congruent", 0), n_("incongruent", 1), n_("incongruent", 0)
    acc = (100.0 * (cC + iC) / len(ok_rows)) if ok_rows else float("nan")
    acc_c = (100.0 * cC / (cC + cI)) if (cC + cI) else float("nan")
    acc_i = (100.0 * iC / (iC + iI)) if (iC + iI) else float("nan")
    rts = [float(r["rt_ms"]) for r in ok_rows]
    borderline = sum(1 for x in rts if 180.0 <= x < 200.0 or 1000.0 < x <= 1020.0)

    ref_ok = {
        "n_stim_410": len(stim_ix) == REF_N_STIM,
        "exp_100_each": exact100,
        "blocks_10_each": blocks_ok == N_BLOCKS,
        "break_pattern": break_match,
        "start_marker_once_before_task": start_ok,
        "boundary_once_at_start": bnd_ok,
        "no_other_codes": len(oth_ix) == 0,
        "vmrk_matches_tsv": vmrk_ok,
    }
    structure_fail = [k for k, v in ref_ok.items() if not v]

    n_extra = sum(1 for u in unexpected if u["type"] == "extra_within_trial")
    n_late = sum(1 for u in unexpected if u["type"] == "unexpected_late")
    n_missing = sum(1 for r in exp_rows if r["status"] == "missing_response")
    n_suffix = sum(1 for r in exp_rows if r["status"] == "suffix_mismatch")
    n_rtout = sum(1 for r in exp_rows if r["status"].endswith("_rt_out"))

    flags = []
    flags += [f"structure:{x}" for x in structure_fail]
    if n_exp < N_EXP:
        flags.append(f"incomplete_experimental_trials={n_exp}")
    if n_missing:
        flags.append(f"missing_responses={n_missing}")
    if n_rtout:
        flags.append(f"rt_outside_window={n_rtout}")
    if n_suffix:
        flags.append(f"suffix_mismatch={n_suffix}")
    if n_extra:
        flags.append(f"extra_within_trial_responses={n_extra}")
    if n_late:
        flags.append(f"unexpected_late_responses={n_late}")
    if ok_rows and acc < 75.0:
        flags.append("accuracy_below_75pct(ERP_CORE_rule)")
    if ok_rows and acc < 50.0:
        flags.append("overall_accuracy_below_50(check_response_mapping)")
    if (not math.isnan(acc_i)) and (not math.isnan(acc_c)) and acc_i < 70.0 and acc_c >= 90.0:
        flags.append("incongruent_accuracy_low_vs_congruent(review)")
    if usable_cong < 50:
        flags.append("usable_congruent_below_50(ERP_CORE_rule)")
    if usable_incong < 50:
        flags.append("usable_incongruent_below_50(ERP_CORE_rule)")

    summary = {
        "sub": sub,
        "start_marker_codes": start_codes,
        "start_marker_duplicates": dup,
        "start_to_first_stim_s": lead,
        "n_stim_total": len(stim_ix),
        "n_exp_stim": n_exp,
        "exp_n11": code_counts["11"], "exp_n12": code_counts["12"],
        "exp_n21": code_counts["21"], "exp_n22": code_counts["22"],
        "exp_exactly_100_each": exact100,
        "blocks_with_10_each_of_10": blocks_ok,
        "break_after_stimuli": " ".join(str(x) for x in break_after),
        "structure_matches_sub016": not structure_fail,
        "exp_paired_responses": n_exp - n_missing,
        "exp_missing": n_missing,
        "exp_suffix_mismatch": n_suffix,
        "exp_rt_outside_200_1000": n_rtout,
        "exp_rt_lt200": sum(1 for x in rts if x < 200.0),
        "exp_rt_gt1000": sum(1 for x in rts if x > 1000.0),
        "exp_rt_borderline_180_200_or_1000_1020": borderline,
        "exp_correct_congruent_all": cC,
        "exp_incorrect_congruent_all": cI,
        "exp_correct_incongruent_all": iC,
        "exp_incorrect_incongruent_all": iI,
        "usable_correct_11": ucode["11"], "usable_correct_12": ucode["12"],
        "usable_correct_21": ucode["21"], "usable_correct_22": ucode["22"],
        "usable_correct_congruent": usable_cong,
        "usable_correct_incongruent": usable_incong,
        "usable_correct_total": usable_cong + usable_incong,
        "sensitivity_usable_congruent_if_20ms_shift": sh_cong,
        "sensitivity_usable_incongruent_if_20ms_shift": sh_incong,
        "exp_accuracy_pct": round(acc, 1) if ok_rows else "",
        "exp_accuracy_congruent_pct": round(acc_c, 1) if not math.isnan(acc_c) else "",
        "exp_accuracy_incongruent_pct": round(acc_i, 1) if not math.isnan(acc_i) else "",
        "practice_responses_paired": sum(1 for r in prac_rows if r["status"] and r["status"] != "missing_response"),
        "screen_pretask_excluded": n_pretask,
        "screen_break_excluded": n_break,
        "extra_within_trial_responses": n_extra,
        "unexpected_late_responses": n_late,
        "flags": "; ".join(flags),
    }
    return summary, trials, unexpected, screen


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    flanker_events = sorted(DS.glob("sub-*/eeg/sub-*_task-flanker_events.tsv"))
    sub_dirs = [p.parent.parent for p in flanker_events]
    with open(DS / "participants.tsv", newline="") as f:
        part = list(csv.DictReader(f, delimiter="\t"))
    listed = sorted(r["participant_id"] for r in part if r["FlankerEEG"].strip() == "1")
    found = sorted(d.name for d in sub_dirs)
    print(f"participants.tsv FlankerEEG=1: {len(listed)} | Flanker events files found: {len(found)}")
    print("set difference (should be empty):", sorted(set(listed) ^ set(found)))

    summaries, all_trials, all_unexp, all_screen = [], [], [], []
    for d in sub_dirs:
        s, t, u, sc = analyse(d)
        summaries.append(s)
        all_trials += t
        all_unexp += u
        all_screen += sc

    write_csv(OUT / "participant_summary.csv", summaries)
    write_csv(OUT / "trial_level_all_stimuli.csv", all_trials)
    write_csv(OUT / "unexpected_events.csv", all_unexp)
    write_csv(OUT / "screen_responses_excluded.csv", all_screen)

    ref_breaks = " ".join(map(str, REF_BREAKS))
    print("\nsub        stim  exp100 blk10 brk  start paired miss rtOUT  cC  cI  iC  iI  uC  uI  uTOT  acc%  accC accI  sh-uTOT")
    for s in summaries:
        print(f"{s['sub']:10s} {s['n_stim_total']:4d}  {str(s['exp_exactly_100_each'])[0]:>5s} "
              f"{s['blocks_with_10_each_of_10']:5d} {str(s['break_after_stimuli'] == ref_breaks)[0]:>4s} "
              f"{s['start_marker_codes']:>5s} {s['exp_paired_responses']:6d} {s['exp_missing']:4d} "
              f"{s['exp_rt_outside_200_1000']:5d} "
              f"{s['exp_correct_congruent_all']:3d} {s['exp_incorrect_congruent_all']:3d} "
              f"{s['exp_correct_incongruent_all']:3d} {s['exp_incorrect_incongruent_all']:3d}  "
              f"{s['usable_correct_congruent']:3d} {s['usable_correct_incongruent']:3d} "
              f"{s['usable_correct_total']:5d} {str(s['exp_accuracy_pct']):>5s} "
              f"{str(s['exp_accuracy_congruent_pct']):>5s} {str(s['exp_accuracy_incongruent_pct']):>5s} "
              f"{s['sensitivity_usable_congruent_if_20ms_shift'] + s['sensitivity_usable_incongruent_if_20ms_shift']:6d}")

    def stats(key):
        vals = []
        for s in summaries:
            v = s[key]
            if isinstance(v, bool) or v == "" or v is None:
                continue
            if isinstance(v, float) and math.isnan(v):
                continue
            vals.append(float(v))
        if not vals:
            return "n/a"
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        return (f"mean {statistics.mean(vals):.2f} (SD {sd:.2f}), median {statistics.median(vals):.2f}, "
                f"range {min(vals):.2f} to {max(vals):.2f}")

    print("\n=== aggregates (73 participants) ===")
    for key in ["n_stim_total", "n_exp_stim", "exp_missing", "exp_rt_outside_200_1000", "exp_rt_lt200", "exp_rt_gt1000",
                "usable_correct_congruent", "usable_correct_incongruent", "usable_correct_total",
                "exp_accuracy_pct", "exp_accuracy_congruent_pct", "exp_accuracy_incongruent_pct",
                "sensitivity_usable_congruent_if_20ms_shift", "sensitivity_usable_incongruent_if_20ms_shift",
                "extra_within_trial_responses", "screen_pretask_excluded", "screen_break_excluded",
                "exp_rt_borderline_180_200_or_1000_1020"]:
        print(f"{key:44s} {stats(key)}")
    print("start-marker codes:", dict(Counter(s["start_marker_codes"] for s in summaries)),
          "| with duplicates:", sum(1 for s in summaries if s["start_marker_duplicates"]))
    print("structure matches sub-016 template:", sum(1 for s in summaries if s["structure_matches_sub016"]), "of", len(summaries))
    print("exp exactly 100 each:", sum(1 for s in summaries if s["exp_exactly_100_each"]))
    print("blocks with 10 each (all 10):", sum(1 for s in summaries if s["blocks_with_10_each_of_10"] == 10))
    print("break pattern 10,50,...,370:", sum(1 for s in summaries if s["break_after_stimuli"] == ref_breaks))

    flag_counter = Counter()
    for s in summaries:
        for fl in [x.strip() for x in s["flags"].split(";") if x.strip()]:
            flag_counter[fl.split("=")[0].split("(")[0]] += 1
    print("\n=== flag counts (participants) ===")
    for k, v in sorted(flag_counter.items(), key=lambda kv: -kv[1]):
        print(f"{v:3d}  {k}")
    print("\n=== participants with any flag (review, not excluded) ===")
    for s in summaries:
        if s["flags"]:
            print(s["sub"], "|", s["flags"])
    print("\nOutputs written to:", OUT)


if __name__ == "__main__":
    main()
