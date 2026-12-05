#!/usr/bin/env python3
"""ds006018 Flanker: locked pipeline v6, one participant per run.
v6 = v5 with the corrections authorised after the v5 review:
  (1) the absolute-amplitude residual stop on VEOG, HEOG and mastoid channels is REMOVED (not an approved criterion).
      Those samples are reported as information only.
  (2) frontal residual verification: any retained trial with |x| > 200 uV on Fz, FC1 or FC2 inside the full screening
      interval is an implementation inconsistency and stops the participant (not silently accepted).
  (3) independent brute-force check of the locked frontal amplitude, frontal peak-to-peak (500 ms / 100 ms) and
      VEOG peak-to-peak (200 ms / 50 ms) rules against the vectorised implementation for every candidate.
v5 = v4 with the following approved changes (decisions of the v4 review):
  (a) channel-QC flags are review WARNINGS (logged, not a stop); Strategy C is applied unchanged;
  (c) boundaries are window-based and recorded separately: start = analysis window begins before the usable
      start; end = analysis window ends at or after the usable end (approved v3 end rule);
      no full-wavelet-support exclusion is applied (information only).
v4 = v3 methodology + approved implementation corrections and start-zone rule:
  (1) corrected RT computed in integer samples: raw sample difference minus 10 samples, inclusive 100-500 samples;
  (2) start-of-recording boundary measured per recording; full wavelet support rule for the start zone;
  (3) eligibility recorded separately from technical checks; (4) screen-zone check reported, not applied.

Implements METHODOLOGY_LOCK_v3.md. Reads the original dataset read-only.
Writes only to ~/ds006018_inspection/pipeline_v3/runs/<sub>/ and refuses to overwrite.
Processing is restricted to AUTHORIZED. Add a participant only after explicit user authorisation.

Stop-and-report conditions (the pipeline never silently changes a rule):
  - stimulus or candidate counts disagree with the validator (corrected-RT columns)
  - padding-dependent output inside the recording interior, or a stimulus in the start zone
  - channel QC flags a primary (Fz, FC1, FC2) or mastoid (LM, RM) channel; nothing is interpolated
  - epoch count differs from stimulus count; non-finite or negative power
A stopped run writes its checks, log and summary, and no D value.

Usage: python process_participant_v3.py sub-016
"""
import argparse
import csv
import datetime
import json
import re
import sys
import traceback
import os
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from mne.filter import filter_data
from mne.time_frequency import tfr_array_morlet
from numpy.lib.stride_tricks import sliding_window_view

mne.set_log_level("ERROR")

AUTHORIZED = ["sub-003", "sub-004", "sub-005", "sub-006", "sub-010", "sub-011", "sub-013", "sub-014", "sub-016", "sub-018", "sub-019", "sub-020", "sub-022", "sub-023", "sub-027", "sub-028", "sub-034", "sub-035", "sub-037", "sub-038", "sub-039", "sub-040", "sub-043", "sub-045", "sub-049", "sub-052", "sub-056", "sub-057", "sub-060", "sub-061", "sub-064", "sub-068", "sub-069", "sub-071"]  # v6 rerun: 33 pending + sub-016 regression only
PROMINENT_QC = ["sub-064", "sub-037", "sub-030", "sub-045"]  # prominent channel-QC warnings for later sensitivity review

# --- Configurable paths (override via environment variables; defaults work from the repo root) ---
DS = Path(os.environ.get("DS006018_DATA_DIR", "ds006018-download"))
HOME = Path(os.environ.get("DS006018_INSPECTION_ROOT", Path.cwd()))
VAL = HOME / "flanker_validation"
RUNS = HOME / "pipeline_v6" / "runs"
LOCK_V3_RESULTS = HOME / "methodology_lock_v3" / "lock_v3_results_sub016.csv"
PILOT_CAL = HOME / "pilot_sub016" / "morlet_calibration_factors_sub016.csv"

SF = 500.0
SHIFT = 10                                   # 20 ms; README: shift stimulus event codes, not responses
PRIMARY = ["Fz", "FC1", "FC2"]
EXPLORATORY = ["F3", "F4"]
TFR_CH = PRIMARY + EXPLORATORY
REF = ["LM", "RM"]
FREQS = np.arange(4.0, 8.25, 0.5)
NC = 4.0
EPOCH = (-1.0, 1.0)
WIN_P = (0.200, 0.400)
WIN_S = (0.200, 0.500)
SCREEN = (-0.3, 1.0)
N_PRACTICE = 10
RT_MIN, RT_MAX = 200.0, 1000.0
RT_MIN_S, RT_MAX_S = 100, 500          # same window in integer samples at 500 Hz (inclusive)
CONG = ("11", "12")
INC = ("21", "22")
STIM = CONG + INC
CAL_AMP = 10e-6
SEED = 20261117
N_BOOT = 2000
QC_RATE = 0.25
QC_DIFF = 0.10
MIN_TRIALS = 30
FRONT_AMP = 200.0
FRONT_P2P, FRONT_P2P_WIN, FRONT_P2P_STEP = 150.0, 0.5, 0.1
VEOG_P2P, VEOG_WIN, VEOG_STEP = 150.0, 0.2, 0.05
TOL_V = 1e-12
# channel QC: rules carried over from the pilot pipeline (v2); used as stop-and-report only
SCALP = ["Fp1", "Fz", "F3", "F7", "FC5", "FC1", "C3", "T7", "CP5", "CP1", "Pz", "P3", "P7", "O1",
         "Oz", "O2", "P4", "P8", "CP6", "CP2", "C4", "FC6", "FC2", "F4", "F8", "Fp2"]
FLAT_STD_UV, FLAT_FRAC = 0.5, 0.05
NOISY_P2P_UV, NOISY_FRAC = 150.0, 0.10
LARGE_UV, LARGE_FRAC = 200.0, 0.01
STD_RATIO = 3.0


class Stop(Exception):
    def __init__(self, status, msg):
        super().__init__(msg)
        self.status = status


class Log:
    def __init__(self):
        self.lines, self.checks = [], []

    def say(self, msg=""):
        print(msg, flush=True)
        self.lines.append(str(msg))

    def check(self, name, expected, observed, ok):
        self.checks.append({"check": name, "expected": str(expected), "observed": str(observed), "pass": bool(ok)})
        self.say(f"[{'PASS' if ok else 'FAIL'}] {name}: expected {expected}; observed {observed}")


def norm(raw):
    v = raw.strip()
    if v == "boundary":
        return v
    return re.sub(r"^S\s*", "", v).replace(" ", "")


def build_trials(sub):
    path = DS / sub / "eeg" / f"{sub}_task-flanker_events.tsv"
    with open(path) as fh:
        ev = [{"onset": float(r["onset"]), "sample": int(float(r["sample"])), "code": norm(r["value"])}
              for r in csv.DictReader(fh, delimiter="\t")]
    rows = []
    stim_idx = [i for i, e in enumerate(ev) if e["code"] in STIM]
    for n, i in enumerate(stim_idx, start=1):
        st = ev[i]
        nxt = ev[i + 1] if i + 1 < len(ev) else None
        phase = "practice" if n <= N_PRACTICE else "experimental"
        cond = "congruent" if st["code"] in CONG else "incongruent"
        rec = dict(stim_no=n, phase=phase, condition=cond, stim_code=st["code"], stim_sample_tsv=st["sample"],
                   stim_sample_corrected=st["sample"] + SHIFT, resp_code="", rt_raw_ms=np.nan,
                   rt_corrected_ms=np.nan, rt_raw_samples=np.nan, rt_corrected_samples=np.nan,
                   pair_ok=False, correct=np.nan)
        if nxt is not None and len(nxt["code"]) == 3 and set(nxt["code"]) <= set("12"):
            rc = nxt["code"]
            rt_raw_s = nxt["sample"] - st["sample"]          # integer samples (exact at 500 Hz)
            rt_corr_s = rt_raw_s - SHIFT                     # 10-sample stimulus-onset correction
            rec.update(resp_code=rc, rt_raw_samples=rt_raw_s, rt_corrected_samples=rt_corr_s,
                       rt_raw_ms=rt_raw_s * 1000.0 / SF, rt_corrected_ms=rt_corr_s * 1000.0 / SF,
                       pair_ok=bool(rc[1:] == st["code"]), correct=float(rc[0] == rc[2]))
        rec["candidate"] = bool(phase == "experimental" and rec["pair_ok"] and rec["correct"] == 1.0
                                and RT_MIN_S <= rec["rt_corrected_samples"] <= RT_MAX_S)
        rows.append(rec)
    starts = [(round(e["onset"], 3), e["code"]) for e in ev if e["code"] in ("1", "2")]
    return pd.DataFrame(rows), {"n_events": len(ev), "start_markers_observed": starts}


def load_raw(sub):
    vhdr = DS / sub / "eeg" / f"{sub}_task-flanker_eeg.vhdr"
    raw = mne.io.read_raw_brainvision(str(vhdr), preload=True, verbose="WARNING")
    raw.set_channel_types({"HEL": "eog", "HER": "eog", "VER": "eog", "LM": "eeg", "RM": "eeg"})
    raw = mne.add_reference_channels(raw, ref_channels=["Cz"])
    raw = mne.set_bipolar_reference(raw, anode=["VER"], cathode=["Fp2"], ch_name=["VEOG"], drop_refs=False)
    raw = mne.set_bipolar_reference(raw, anode=["HER"], cathode=["HEL"], ch_name=["HEOG"], drop_refs=False)
    raw.set_channel_types({"VEOG": "eog", "HEOG": "eog"})
    raw.set_eeg_reference(REF, ch_type="eeg", verbose=False)
    return raw


def edge_check(x, N, L, out, sub):
    """Filter-edge zone from a padding comparison (lock v3, section 4.1)."""
    h = mne.filter.create_filter(None, SF, 0.1, 40.0, method="fir", phase="zero", fir_design="firwin", verbose=False)
    HALF = len(h) // 2
    y_r = filter_data(x[None, :], SF, 0.1, 40.0, method="fir", phase="zero", fir_design="firwin",
                      pad="reflect_limited", verbose=False)[0]
    y_e = filter_data(x[None, :], SF, 0.1, 40.0, method="fir", phase="zero", fir_design="firwin",
                      pad="edge", verbose=False)[0]
    nz = np.where(np.abs(y_r - y_e) > TOL_V)[0]
    BOUND = N - HALF
    interior = int(((nz >= HALF) & (nz < N - HALF)).sum())
    first_end = int(nz[nz >= HALF].min()) if (nz >= HALF).any() else -1
    start_max = int(nz[nz < HALF].max()) if (nz < HALF).any() else -1
    START_BOUND = start_max + 1 if start_max >= 0 else 0      # measured start-zone boundary, this recording
    rows = [{"item": "filter length (samples)", "value": len(h)},
            {"item": "zone size = half length (samples)", "value": HALF},
            {"item": "zone size (s)", "value": HALF / SF},
            {"item": "recording length (samples)", "value": N},
            {"item": "recording length (s)", "value": round(N / SF, 3)},
            {"item": "end-zone boundary sample (N - half)", "value": BOUND},
            {"item": "end-zone boundary (s)", "value": round(BOUND / SF, 3)},
            {"item": "first padding-dependent end sample", "value": first_end},
            {"item": "padding-dependent interior samples (must be 0)", "value": interior},
            {"item": "largest padding-dependent start-zone sample", "value": start_max},
            {"item": "measured start-zone boundary = largest + 1 (sample)", "value": START_BOUND}]
    pd.DataFrame(rows).to_csv(out / f"edge_check_{sub}.csv", index=False)
    L.check("padding-dependent output confined to start and end zones", "0 interior samples", interior, interior == 0)
    if interior != 0:
        raise Stop("STOPPED_FILTER_EDGE", "padding-dependent output inside the recording interior")
    ok_end = first_end != -1 and 0 <= first_end - BOUND <= 10
    L.check("first padding-dependent end sample at the boundary (within 10 samples)", f"{BOUND}..{BOUND + 10}",
            first_end, ok_end)
    return BOUND, HALF, START_BOUND


def qc_table(raw, L):
    names = [c for c in raw.ch_names if c in SCALP + REF + ["VEOG", "HEOG", "Cz"]]
    rows = []
    for c in names:
        x = raw.get_data(picks=[c])[0] * 1e6
        n_seg = len(x) // int(SF)
        seg = x[: n_seg * int(SF)].reshape(n_seg, int(SF))
        rows.append({
            "channel": c,
            "role": ("primary" if c in PRIMARY else "exploratory" if c in EXPLORATORY else
                     "mastoid" if c in REF else "eog" if c in ("VEOG", "HEOG") else "other"),
            "std_uV": float(x.std()),
            "flat_frac_1s": float((seg.std(1) < FLAT_STD_UV).mean()),
            "noisy_frac_1s_p2p_gt150": float(((seg.max(1) - seg.min(1)) > NOISY_P2P_UV).mean()),
            "large_frac_abs_gt200": float((np.abs(x) > LARGE_UV).mean())})
    qc = pd.DataFrame(rows)
    med = qc[qc.channel.isin(SCALP)].std_uV.median()
    qc["std_ratio_to_scalp_median"] = qc.std_uV / med
    flags = []
    for _, r in qc.iterrows():
        f = []
        if r.flat_frac_1s > FLAT_FRAC:
            f.append("flat")
        if r.noisy_frac_1s_p2p_gt150 > NOISY_FRAC:
            f.append("noisy")
        if r.large_frac_abs_gt200 > LARGE_FRAC:
            f.append("large_amplitude")
        if r.channel in SCALP and r.std_ratio_to_scalp_median > STD_RATIO:
            f.append("high_std")
        flags.append(";".join(f))
    qc["flags"] = flags
    blocking = qc[qc.role.isin(["primary", "mastoid"]) & (qc["flags"] != "")]
    if blocking.empty:
        L.say("CHANNEL-QC: no primary or mastoid channel flagged")
    else:
        L.say("CHANNEL-QC WARNING (review; not a stop): " + ", ".join(f"{a}:{b}" for a, b in zip(blocking["channel"], blocking["flags"])))
    return qc, blocking


def cal_factors(freqs):
    t = np.arange(0, 4, 1 / SF)
    out = []
    for f in freqs:
        x = (CAL_AMP * np.sin(2 * np.pi * f * t))[None, None, :]
        P = tfr_array_morlet(x, SF, [f], n_cycles=NC, zero_mean=True, output="power")[0, 0, 0]
        out.append(P[int(1.5 * SF): int(2.5 * SF)].mean() / CAL_AMP ** 2)
    return np.array(out)


def kernel_halfwidths(f):
    from mne.time_frequency.tfr import morlet
    w = morlet(SF, [f], n_cycles=NC, zero_mean=True)[0]
    t = (np.arange(len(w)) - (len(w) - 1) / 2) / SF
    a = np.abs(w)
    pk = a.max()
    return float(np.abs(t[a >= 0.01 * pk]).max()), float(np.abs(t[a ** 2 >= 0.01 * pk ** 2]).max())


def screen_flags(front, veog):
    w_f, s_f = int(round(FRONT_P2P_WIN * SF)), int(round(FRONT_P2P_STEP * SF))
    w_v, s_v = int(round(VEOG_WIN * SF)), int(round(VEOG_STEP * SF))
    amp_ch = (np.abs(front) > FRONT_AMP).any(axis=2)
    Wf = sliding_window_view(front, w_f, axis=-1)[..., ::s_f, :]
    p2p_ch = ((Wf.max(-1) - Wf.min(-1)) > FRONT_P2P).any(axis=2)
    Wv = sliding_window_view(veog, w_v, axis=-1)[..., ::s_v, :]
    fv = ((Wv.max(-1) - Wv.min(-1)) > VEOG_P2P).any(axis=-1)
    return amp_ch, p2p_ch, fv


def per_trial(Pc, chans, tw):
    ci = [TFR_CH.index(c) for c in chans]
    return Pc[:, ci][:, :, :, tw].mean(axis=(1, 2, 3))


def D_from(vc, vi):
    return 10.0 * np.log10(vi.mean() / vc.mean())


def run(sub, out, L, S):
    ps = pd.read_csv(VAL / "participant_summary.csv").set_index("sub").loc[sub]

    # ---- 1. events and candidates
    meta, info = build_trials(sub)
    S["start_markers_observed"] = info["start_markers_observed"]
    S["start_marker_note"] = "start markers are not used by the locked pipeline; stimulus-locking uses stimulus codes"
    n_stim = len(meta)
    L.check("stimulus codes equal validator n_stim_total", int(ps.n_stim_total), n_stim,
            n_stim == int(ps.n_stim_total))
    if n_stim != int(ps.n_stim_total):
        raise Stop("STOPPED_VALIDATOR_MISMATCH", "stimulus count differs from validator")
    cong = (meta.condition == "congruent").values
    cand = meta.candidate.values.astype(bool)
    nc_c, nc_i = int((cand & cong).sum()), int((cand & ~cong).sum())
    v_c = int(ps.sensitivity_usable_congruent_if_20ms_shift)
    v_i = int(ps.sensitivity_usable_incongruent_if_20ms_shift)
    L.check("candidate counts equal validator corrected-RT counts (congruent / incongruent)", f"{v_c} / {v_i}",
            f"{nc_c} / {nc_i}", (nc_c, nc_i) == (v_c, v_i))
    if (nc_c, nc_i) != (v_c, v_i):
        raise Stop("STOPPED_VALIDATOR_MISMATCH", "candidate counts differ from validator corrected-RT counts")
    vt = pd.read_csv(VAL / "trial_level_all_stimuli.csv")
    vsub = vt[(vt["sub"] == sub) & (vt.phase == "experimental") & (vt.correct == 1) & vt.rt_ms.notna()]
    vset = {int(k) for k, r in zip(vsub.stim_no, vsub.rt_ms) if RT_MIN <= float(r) - 20.0 <= RT_MAX}
    pset = {int(k) for k in meta.stim_no[cand]}
    L.check("candidate stimulus set equals validator corrected-RT set (inclusive 200-1000 ms)",
            f"{len(vset)} stimuli", f"{len(pset)} stimuli; differing {sorted(vset ^ pset)}", vset == pset)
    if vset != pset:
        raise Stop("STOPPED_VALIDATOR_MISMATCH", "candidate stimulus set differs from the validator")
    raw_ok = ((meta.phase == "experimental") & meta.pair_ok.astype(bool) & (meta.correct == 1.0)
              & meta.rt_raw_samples.between(RT_MIN_S, RT_MAX_S))
    S["definition_note"] = {
        "locked_rule": "RT 200-1000 ms on the corrected stimulus onset (lock v3)",
        "candidates_corrected_RT_cong_inc": [nc_c, nc_i],
        "candidates_raw_RT_cong_inc": [int((raw_ok & cong).sum()), int((raw_ok & ~cong).sum())],
        "validator_primary_usable_cong_inc": [int(ps.usable_correct_congruent), int(ps.usable_correct_incongruent)]}
    L.say(f"Definition note: corrected-RT candidates {nc_c}/{nc_i}; raw-RT candidates "
          f"{S['definition_note']['candidates_raw_RT_cong_inc']}")

    idx_c = np.where(cand)[0]
    cong_c = cong[idx_c]
    inc_c = ~cong_c

    # ---- 2. load, reference, EOG, filter
    raw = load_raw(sub)
    L.check("sampling rate 500 Hz", 500.0, raw.info["sfreq"], raw.info["sfreq"] == SF)
    x_fz = raw.get_data(picks=["Fz"])[0].copy()
    mr = raw.get_data(picks=REF).mean(axis=0)
    L.check("mean(LM, RM) after re-referencing = 0", "< 1e-12 V", f"{np.max(np.abs(mr)):.1e} V",
            np.max(np.abs(mr)) < 1e-12)
    BOUND, HALF, START_BOUND = edge_check(x_fz, raw.n_times, L, out, sub)
    S["edge_boundary_end_s"] = round(BOUND / SF, 3)
    S["edge_boundary_start_s"] = round(START_BOUND / SF, 3)
    L.check("measured start-zone boundary within the filter half-length", f"<= {HALF} samples",
            START_BOUND, START_BOUND <= HALF)

    raw.filter(l_freq=0.1, h_freq=40.0, picks=["eeg", "eog"], method="fir", phase="zero",
               fir_design="firwin", verbose=False)
    y_def = filter_data(x_fz[None, :], SF, 0.1, 40.0, method="fir", phase="zero", fir_design="firwin",
                        verbose=False)[0]
    dfz = float(np.max(np.abs(y_def - raw.get_data(picks=["Fz"])[0])))
    L.check("filter_data reproduces raw.filter output (Fz)", "< 1e-12 V", f"{dfz:.1e} V", dfz < 1e-12)

    # ---- 3. channel QC (stop-and-report; nothing interpolated)
    qc, blocking = qc_table(raw, L)
    qc.to_csv(out / f"channel_qc_{sub}.csv", index=False)
    S["channel_qc"] = {"warning": bool(not blocking.empty),
                       "flagged_primary_or_mastoid": [f"{a}:{b}" for a, b in zip(blocking["channel"], blocking["flags"])],
                       "prominent_review": sub in PROMINENT_QC,
                       "action": "review warning only; Strategy C applied unchanged; no interpolation; no rescaling"}

    # ---- 4. epochs
    events = np.column_stack([meta.stim_sample_corrected.values, np.zeros(n_stim, dtype=int),
                              meta.stim_code.astype(int).values]).astype(int)
    epochs = mne.Epochs(raw, events, event_id={"11": 11, "12": 12, "21": 21, "22": 22}, tmin=EPOCH[0],
                        tmax=EPOCH[1], baseline=None, metadata=meta, preload=True, reject_by_annotation=False,
                        verbose=False)
    L.check("epoch count equals stimulus count", n_stim, len(epochs), len(epochs) == n_stim)
    if len(epochs) != n_stim:
        raise Stop("STOPPED_EPOCHS", "MNE dropped stimulus epochs")
    L.check("epoch time-zero = corrected stimulus sample", "all stimuli",
            "all" if np.array_equal(epochs.events[:, 0], meta.stim_sample_corrected.values) else "mismatch",
            np.array_equal(epochs.events[:, 0], meta.stim_sample_corrected.values))
    t_ep = epochs.times
    sm = (t_ep >= SCREEN[0] - 1e-9) & (t_ep <= SCREEN[1] + 1e-9)
    ch_uv = {c: epochs.get_data(picks=[c])[:, 0] * 1e6 for c in PRIMARY + ["VEOG", "HEOG"] + REF + EXPLORATORY}

    # ---- 5. kernel support and calibration
    hw4_amp, _ = kernel_halfwidths(4.0)
    sup_s = (WIN_S[0] - hw4_amp, WIN_S[1] + hw4_amp)
    sup_p = (WIN_P[0] - hw4_amp, WIN_P[1] + hw4_amp)
    cov_ok = (SCREEN[0] <= sup_p[0] and sup_p[1] <= SCREEN[1] and SCREEN[0] <= sup_s[0] and sup_s[1] <= SCREEN[1])
    L.check("screen covers Morlet amplitude support of both windows (4 Hz)", f"within {SCREEN}",
            f"primary [{sup_p[0]:+.3f}, {sup_p[1]:+.3f}]; sensitivity [{sup_s[0]:+.3f}, {sup_s[1]:+.3f}]", cov_ok)
    cal = cal_factors(FREQS)
    if PILOT_CAL.exists():
        cal_saved = pd.read_csv(PILOT_CAL)["mne_power_per_unit_amplitude_sq"].values
        rel = float(np.max(np.abs(cal - cal_saved) / cal_saved))
        L.check("calibration factors reproduce the saved pilot file", "< 1e-6", f"{rel:.1e}", rel < 1e-6)
    ratios = []
    tt_s = np.arange(0, 4, 1 / SF)
    for f_i, f in enumerate(FREQS):
        for A in [5e-6, 20e-6]:
            for phi in [0.0, np.pi / 3]:
                x = (A * np.sin(2 * np.pi * f * tt_s + phi))[None, None, :]
                P = tfr_array_morlet(x, SF, [f], n_cycles=NC, zero_mean=True, output="power")[0, 0, 0]
                ratios.append((P[int(1.5 * SF): int(2.5 * SF)].mean() / cal[f_i] * 1e12) / (A * A * 1e12))
    ratios = np.array(ratios)
    L.check("calibrated synthetic sinusoids = amplitude^2 (ratio 1 +/- 0.01)", "1 +/- 0.01",
            f"min {ratios.min():.4f}, max {ratios.max():.4f}", bool(np.all(np.abs(ratios - 1) < 0.01)))

    # ---- 6. window-specific edge sets
    s_all = meta.stim_sample_corrected.values
    endP = s_all + int(round(WIN_P[1] * SF))
    endS = s_all + int(round(WIN_S[1] * SF))
    hw4_s = int(np.ceil(hw4_amp * SF))                     # information only
    # START boundary (v5): exclude if the analysis window begins before the usable recording start
    S0P = ((s_all + int(round(WIN_P[0] * SF))) < START_BOUND) & cand
    S0S = ((s_all + int(round(WIN_S[0] * SF))) < START_BOUND) & cand
    # END boundary (approved v3 rule): exclude if the analysis window ends at or after the usable recording end
    S1_end = (endP >= BOUND) & cand
    S3_end = (endS >= BOUND) & cand
    # information only, not applied
    S0_full_info = ((s_all + int(round(WIN_P[0] * SF)) - hw4_s) < START_BOUND) & cand
    END_tail = ((endP + hw4_s) >= BOUND) & cand
    EXC_P = S0P | S1_end
    EXC_S = S0S | S3_end
    excl_S1 = EXC_P[idx_c]
    excl_S3 = EXC_S[idx_c]
    none_excl = np.zeros(len(idx_c), bool)
    lst = lambda m: meta.loc[m, "stim_no"].tolist()
    S["boundary_checks"] = {
        "start": {"boundary_s": round(START_BOUND / SF, 3),
                  "primary_window_begins_before_boundary": lst(S0P),
                  "sensitivity_window_begins_before_boundary": lst(S0S)},
        "end": {"boundary_s": round(BOUND / SF, 3),
                "primary_window_ends_at_or_after_boundary": lst(S1_end),
                "sensitivity_window_ends_at_or_after_boundary": lst(S3_end)},
        "information_only": {"end_wavelet_tail_reaches_zone": lst(END_tail),
                             "start_full_wavelet_support_reaches_zone": lst(S0_full_info)}}
    pd.DataFrame([
        {"boundary": "start", "analysis_window": "primary 200-400 ms", "excluded_stimuli": lst(S0P)},
        {"boundary": "start", "analysis_window": "sensitivity 200-500 ms", "excluded_stimuli": lst(S0S)},
        {"boundary": "end", "analysis_window": "primary 200-400 ms", "excluded_stimuli": lst(S1_end)},
        {"boundary": "end", "analysis_window": "sensitivity 200-500 ms", "excluded_stimuli": lst(S3_end)}]
    ).to_csv(out / f"boundary_checks_{sub}.csv", index=False)
    S["edge_excluded_primary_stimuli"] = lst(EXC_P)
    S["edge_excluded_sensitivity_stimuli"] = lst(EXC_S)
    L.say(f"Start boundary {START_BOUND / SF:.3f} s: primary window begins before it for {lst(S0P)}; sensitivity for {lst(S0S)}")
    L.say(f"End boundary {BOUND / SF:.3f} s: primary window ends at or after it for {lst(S1_end)}; sensitivity for {lst(S3_end)}")
    L.say(f"Primary exclusions (start or end): {lst(EXC_P)}; sensitivity exclusions: {lst(EXC_S)}")
    L.say(f"Information only (not applied): end wavelet tail reaches zone for {lst(END_tail)}")

    # ---- 7. artifact screens (candidates, -0.3..+1.0 s, primary electrodes only)
    front = np.stack([ch_uv[c][idx_c][:, sm] for c in PRIMARY], axis=1)
    veog = ch_uv["VEOG"][idx_c][:, sm]
    amp_ch, p2p_ch, flag_v = screen_flags(front, veog)
    flag_fa = amp_ch.any(axis=1)
    flag_fp = p2p_ch.any(axis=1)
    rej_C = flag_fa | flag_fp | flag_v
    rej_A = flag_fa | flag_fp
    L.say(f"Screen rejections among candidates: frontal amp {int(flag_fa.sum())}, frontal p2p {int(flag_fp.sum())}, "
          f"VEOG {int(flag_v.sum())}; Strategy C {int(rej_C.sum())}")

    # frontal residual verification (v6): no retained trial may contain |x| > 200 uV on Fz, FC1 or FC2 inside the full
    # screening interval. A hit means Strategy C's amplitude rule did not reject a trial it should have: an implementation
    # inconsistency. The participant stops and is reported; nothing is silently accepted.
    retained_any = (~rej_C) & ((~excl_S1) | (~excl_S3))
    fr_rows = []
    for ch in PRIMARY:
        seg = ch_uv[ch][idx_c][:, sm]
        hit = (np.abs(seg) > FRONT_AMP).any(axis=1) & retained_any
        for j in np.where(hit)[0]:
            fr_rows.append({"stim_no": int(meta.stim_no.values[idx_c[j]]), "channel": ch,
                            "max_abs_uV": round(float(np.abs(seg[j]).max()), 1)})
    fr_df = pd.DataFrame(fr_rows, columns=["stim_no", "channel", "max_abs_uV"])
    fr_df.to_csv(out / f"frontal_residual_check_{sub}.csv", index=False)
    S["frontal_residual_check"] = {"retained_trials_checked": int(retained_any.sum()), "rows": int(len(fr_df))}
    L.check("no frontal |x| > 200 uV in any retained trial over the full screening interval (Fz, FC1, FC2)",
            "0 rows", f"{len(fr_df)} rows", len(fr_df) == 0)
    if len(fr_df):
        raise Stop("STOPPED_FRONTAL_IMPLEMENTATION_INCONSISTENCY",
                   f"frontal sample above 200 uV in retained trials {sorted(set(fr_df['stim_no'].tolist()))}: "
                   "Strategy C amplitude rule did not reject them; investigate")

    # screening-interval length (must be the full -0.3..+1.0 s grid, 651 samples at 500 Hz)
    n_sm = int(sm.sum())
    L.check("screening interval covers -0.3 to +1.0 s on every epoch (651 samples)", "651", n_sm, n_sm == 651)

    # independent brute-force check of the locked rules for every candidate
    def brute_flags(i):
        f = [ch_uv[c][idx_c[i]][sm] for c in PRIMARY]
        v = ch_uv["VEOG"][idx_c[i]][sm]
        amp = any(bool(np.any(np.abs(x) > FRONT_AMP)) for x in f)
        p2p = False
        for x in f:
            for st in range(0, len(x) - 250 + 1, 50):          # 500 ms windows, 100 ms steps
                seg = x[st:st + 250]
                if float(seg.max() - seg.min()) > FRONT_P2P:
                    p2p = True
        vf = False
        for st in range(0, len(v) - 100 + 1, 25):              # 200 ms windows, 50 ms steps
            seg = v[st:st + 100]
            if float(seg.max() - seg.min()) > VEOG_P2P:
                vf = True
        return amp, p2p, vf

    mism = [int(meta.stim_no.values[idx_c[i]]) for i in range(len(idx_c))
            if brute_flags(i) != (bool(flag_fa[i]), bool(flag_fp[i]), bool(flag_v[i]))]
    S["rule_implementation_check"] = {"candidates": len(idx_c), "mismatches": mism,
                                      "rules": ["frontal amplitude 200 uV", "frontal p2p 150 uV, 500 ms / 100 ms",
                                                "VEOG p2p 150 uV, 200 ms / 50 ms"]}
    L.check("brute-force rule check (frontal amplitude; frontal p2p 500 ms/100 ms; VEOG p2p 200 ms/50 ms) equals vectorised flags",
            "0 mismatches", f"{len(mism)} mismatches", len(mism) == 0)
    if mism:
        raise Stop("STOPPED_RULE_IMPLEMENTATION_MISMATCH", f"vectorised rules differ from brute force for stimuli {mism}")

    # information only (not criteria): EOG and mastoid samples above 200 uV inside retained screening intervals
    info = {}
    for ch in ["VEOG", "HEOG"] + REF:
        seg = ch_uv[ch][idx_c][:, sm]
        info[ch] = int(((np.abs(seg) > FRONT_AMP).any(axis=1) & retained_any).sum())
    S["information_only_EOG_mastoid_over200_in_retained_screens"] = info
    L.say(f"INFORMATION ONLY (not a criterion, no stop): retained trials with |x| > 200 uV on VEOG/HEOG/LM/RM: {info}")

    # screen-zone check (report only; the locked full-screen decisions are used). Does any decision change if the
    # screen is restricted to samples inside the usable recording (after the start zone, before the end zone)?
    def screen_decision(k, colmask):
        fr = np.stack([ch_uv[c][k][colmask] for c in PRIMARY], axis=0)[None]
        vv = ch_uv["VEOG"][k][colmask][None]
        a_, p_, f_ = screen_flags(fr, vv)
        return bool(a_.any() or p_.any() or f_.any())

    t_idx = np.round(t_ep * SF).astype(int)
    zone_rows = []
    for k in idx_c:
        absi = s_all[k] + t_idx
        usable = (absi >= START_BOUND) & (absi < BOUND)
        if not (sm & ~usable).any():
            continue
        cols_use = sm & usable
        if cols_use.sum() < int(round(0.5 * SF)) + 1:
            zone_rows.append({"stim_no": int(meta.stim_no.values[k]), "evaluable": False, "changed": False})
            continue
        full_d = screen_decision(k, sm)
        use_d = screen_decision(k, cols_use)
        zone_rows.append({"stim_no": int(meta.stim_no.values[k]), "evaluable": True,
                          "full_screen_rejected": full_d, "usable_screen_rejected": use_d,
                          "changed": bool(full_d != use_d)})
    zone_df = pd.DataFrame(zone_rows, columns=["stim_no", "evaluable", "full_screen_rejected",
                                               "usable_screen_rejected", "changed"])
    zone_df.to_csv(out / f"screen_zone_check_{sub}.csv", index=False)
    n_ev = int(zone_df["evaluable"].sum())
    n_ch = int(zone_df["changed"].sum())
    S["screen_zone_check"] = {"candidate_screens_overlapping_a_zone": len(zone_df), "evaluable": n_ev,
                              "decision_changes": n_ch,
                              "stimuli_with_decision_change": zone_df.loc[zone_df["changed"] == True, "stim_no"].tolist()}
    L.say(f"Screen-zone check: {len(zone_df)} candidate screens overlap a zone; {n_ev} evaluable; decision changes {n_ch} (report only, not applied)")

    # ---- 8. Morlet total power, calibrated
    arr = np.stack([ch_uv[c][idx_c] for c in TFR_CH], axis=1) * 1e-6
    P = tfr_array_morlet(arr, SF, FREQS, n_cycles=NC, zero_mean=True, output="power", use_fft=True,
                         decim=1, n_jobs=1)
    pos_ok = bool(np.isfinite(P).all() and (P >= 0).all())
    L.check("Morlet power finite and non-negative", "yes", "yes" if pos_ok else "no", pos_ok)
    if not pos_ok:
        raise Stop("STOPPED_NONFINITE_POWER", "non-finite or negative Morlet power")
    Pcal = P / cal[None, None, :, None] * 1e12
    ct = epochs.times
    tw_p = (ct >= WIN_P[0] - 1e-9) & (ct <= WIN_P[1] + 1e-9)
    tw_s = (ct >= WIN_S[0] - 1e-9) & (ct <= WIN_S[1] + 1e-9)

    def analyse(key, edge, strat, win_lab, tw, rej, excl, chans=PRIMARY, boot=True):
        keep = (~rej) & (~excl)
        cand_c = int((cong_c & ~excl).sum())
        cand_i = int((inc_c & ~excl).sum())
        vc = per_trial(Pcal[keep & cong_c], chans, tw)
        vi = per_trial(Pcal[keep & inc_c], chans, tw)
        D = D_from(vc, vi)
        lo = hi = np.nan
        if boot:
            rng = np.random.default_rng(SEED)
            bs = np.array([D_from(rng.choice(vc, len(vc)), rng.choice(vi, len(vi))) for _ in range(N_BOOT)])
            lo, hi = np.percentile(bs, [2.5, 97.5])
        return {"key": key, "edge": edge, "strategy": strat, "window": win_lab, "channels": "+".join(chans),
                "candidates_congruent": cand_c, "candidates_incongruent": cand_i,
                "rejected_pct_congruent": round(100 * (rej & cong_c & ~excl).sum() / cand_c, 1) if cand_c else np.nan,
                "rejected_pct_incongruent": round(100 * (rej & inc_c & ~excl).sum() / cand_i, 1) if cand_i else np.nan,
                "analysed_c": len(vc), "analysed_i": len(vi),
                "mean_power_cong_uV2": round(float(vc.mean()), 4), "mean_power_inc_uV2": round(float(vi.mean()), 4),
                "D": round(float(D), 3), "CI95_low": round(float(lo), 3) if boot else "",
                "CI95_high": round(float(hi), 3) if boot else ""}

    res = [
        analyse("PRIMARY", "S1", "C", "200-400 ms", tw_p, rej_C, excl_S1),
        analyse("SENSITIVITY", "S3", "C", "200-500 ms", tw_s, rej_C, excl_S3),
        analyse("REQUIRED_SENS_A", "S1", "A", "200-400 ms", tw_p, rej_A, excl_S1),
        analyse("SUPPLEMENTARY_A_500", "S3", "A", "200-500 ms", tw_s, rej_A, excl_S3),
        analyse("REF_NOEDGE_C_400", "none", "C", "200-400 ms", tw_p, rej_C, none_excl),
        analyse("REF_NOEDGE_C_500", "none", "C", "200-500 ms", tw_s, rej_C, none_excl),
        analyse("REF_NOEDGE_A_400", "none", "A", "200-400 ms", tw_p, rej_A, none_excl),
        analyse("REF_NOEDGE_A_500", "none", "A", "200-500 ms", tw_s, rej_A, none_excl),
        analyse("INFO_405_EXCL_400", "S3", "C", "200-400 ms", tw_p, rej_C, excl_S3),
    ]
    for c in PRIMARY:
        res.append(analyse(f"DESC_{c}", "S1", "C", "200-400 ms", tw_p, rej_C, excl_S1, chans=[c], boot=False))
    for c in EXPLORATORY:
        res.append(analyse(f"EXPLORATORY_{c}", "S1", "C", "200-400 ms", tw_p, rej_C, excl_S1, chans=[c], boot=False))
    resdf = pd.DataFrame(res)
    resdf.to_csv(out / f"results_{sub}.csv", index=False)
    L.say(resdf[["key", "edge", "strategy", "window", "channels", "analysed_c", "analysed_i", "D",
                 "CI95_low", "CI95_high"]].to_string(index=False))

    # D3 averaging-order check
    for lab, rej, excl, tw, ref_key in [("primary", rej_C, excl_S1, tw_p, "PRIMARY"),
                                       ("sensitivity", rej_C, excl_S3, tw_s, "SENSITIVITY")]:
        keep = (~rej) & (~excl)
        cc = Pcal[keep & cong_c][:, [TFR_CH.index(c) for c in PRIMARY]][:, :, :, tw].reshape(-1).mean()
        ci_ = Pcal[keep & inc_c][:, [TFR_CH.index(c) for c in PRIMARY]][:, :, :, tw].reshape(-1).mean()
        Dc = 10 * np.log10(ci_ / cc)
        refD = float(resdf.loc[resdf.key == ref_key, "D"].iloc[0])
        L.check(f"averaging order ({lab}): all cells at once = per-trial route", f"{refD:.3f} dB",
                f"{Dc:.3f} dB", abs(Dc - refD) < 1e-3)

    # regression against the approved v3 sub-016 numbers
    if sub == "sub-016":
        lock = pd.read_csv(LOCK_V3_RESULTS)
        lock = lock[lock.channels == "Fz+FC1+FC2"]
        for _, r in lock.iterrows():
            e = "S1" if str(r.edge_set).startswith("S1") else "S3" if str(r.edge_set).startswith("S3") else "none"
            m = resdf[(resdf.strategy == r.artifact_strategy) & (resdf.window == r.window) & (resdf.edge == e)
                      & (resdf.analysed_c == int(r.analysed_congruent)) & (resdf.analysed_i == int(r.analysed_incongruent))]
            ok = len(m) >= 1 and abs(float(m.D.iloc[0]) - float(r.D_dB)) <= 0.0015
            L.check(f"regression vs lock v3: {r.artifact_strategy}, {r.window}, edge {e}",
                    f"{r.D_dB} dB, {int(r.analysed_congruent)}/{int(r.analysed_incongruent)}",
                    f"{float(m.D.iloc[0]) if len(m) else 'no match'} dB", ok)

    # ---- 9. QC flags and threshold
    qrows = []
    for lab, excl in [("primary (S1)", excl_S1), ("sensitivity (S3)", excl_S3)]:
        kc, ki = cong_c & ~excl, inc_c & ~excl
        rc = 100 * (rej_C & kc).sum() / kc.sum() if kc.sum() else np.nan
        ri = 100 * (rej_C & ki).sum() / ki.sum() if ki.sum() else np.nan
        qrows.append({"analysis_set": lab, "candidates_cong": int(kc.sum()), "candidates_inc": int(ki.sum()),
                      "rejected_cong": int((rej_C & kc).sum()), "rejected_inc": int((rej_C & ki).sum()),
                      "rejected_pct_cong": round(rc, 1), "rejected_pct_inc": round(ri, 1),
                      "QC_warning_over_25pct_cong": bool(rc > 100 * QC_RATE),
                      "QC_warning_over_25pct_inc": bool(ri > 100 * QC_RATE),
                      "review_flag_diff_ge_10pts": bool(abs(ri - rc) >= 100 * QC_DIFF),
                      "diff_points_inc_minus_cong": round(ri - rc, 1),
                      "exclusion_from_flags": "none (descriptive only)"})
    qc_df = pd.DataFrame(qrows)
    qc_df.to_csv(out / f"qc_flags_{sub}.csv", index=False)
    L.say(qc_df.to_string(index=False))
    prim = resdf.iloc[0]
    sens = resdf.iloc[1]
    thr = min(int(prim.analysed_c), int(prim.analysed_i)) >= MIN_TRIALS
    L.say(f"ELIGIBILITY (primary threshold, {MIN_TRIALS} correct artifact-clean trials per condition): "
          f"{'MET' if thr else 'NOT MET'} ({int(prim.analysed_c)} / {int(prim.analysed_i)})")
    S["primary_threshold_met"] = bool(thr)

    # ---- 10. trial table
    def full(v):
        o = np.zeros(n_stim, bool)
        o[idx_c] = v
        return o

    rejC_f, fa_f, fp_f, fv_f = full(rej_C), full(flag_fa), full(flag_fp), full(flag_v)
    theta_p = np.full(n_stim, np.nan)
    theta_p[idx_c] = per_trial(Pcal, PRIMARY, tw_p)
    theta_s = np.full(n_stim, np.nan)
    theta_s[idx_c] = per_trial(Pcal, PRIMARY, tw_s)

    def reason(i, edge_f, end_f, start_f):
        r = meta.iloc[i]
        if r.phase == "practice":
            return "practice (first 10 stimuli, inferred)"
        if r.resp_code == "":
            return "no response"
        if not r.pair_ok:
            return "response suffix mismatch"
        if r.correct != 1.0:
            return "incorrect"
        if not (RT_MIN_S <= r.rt_corrected_samples <= RT_MAX_S):
            return "RT outside 200-1000 ms (corrected, integer samples)"
        if edge_f[i]:
            zones = "+".join(z for z, f in [("end", end_f[i]), ("start", start_f[i])] if f)
            return f"filter-edge {zones} (analysis window crosses usable boundary)"
        if rejC_f[i]:
            parts = [n for n, f in [("frontal_amp", fa_f[i]), ("frontal_p2p", fp_f[i]), ("VEOG", fv_f[i])] if f]
            return "artifact C: " + "+".join(parts)
        return "kept"

    trial = meta.copy()
    trial["flag_frontal_amp200"] = fa_f
    trial["flag_frontal_p2p150"] = fp_f
    trial["flag_VEOG150"] = fv_f
    trial["rejected_strategy_C"] = rejC_f
    trial["edge_excluded_primary"] = EXC_P
    trial["edge_excluded_sensitivity"] = EXC_S
    trial["edge_start_primary"] = S0P
    trial["edge_start_sensitivity"] = S0S
    trial["edge_end_primary"] = S1_end
    trial["edge_end_sensitivity"] = S3_end
    trial["info_end_wavelet_tail"] = END_tail
    trial["info_start_full_support"] = S0_full_info
    trial["theta_primary_cal_uV2_200_400"] = theta_p
    trial["theta_sensitivity_cal_uV2_200_500"] = theta_s
    trial["reason_primary"] = [reason(i, EXC_P, S1_end, S0P) for i in range(n_stim)]
    trial["reason_sensitivity"] = [reason(i, EXC_S, S3_end, S0S) for i in range(n_stim)]
    trial.to_csv(out / f"trial_table_{sub}.csv", index=False)
    kept_p = int((trial.reason_primary == "kept").sum())
    L.check("primary kept count equals primary analysed count",
            int(prim.analysed_c + prim.analysed_i), kept_p, kept_p == int(prim.analysed_c + prim.analysed_i))
    kept_s = int((trial.reason_sensitivity == "kept").sum())
    L.check("sensitivity kept count equals sensitivity analysed count",
            int(sens.analysed_c + sens.analysed_i), kept_s, kept_s == int(sens.analysed_c + sens.analysed_i))

    S["primary"] = {"congruent": int(prim.analysed_c), "incongruent": int(prim.analysed_i), "D_dB": float(prim.D),
                    "CI95": [float(prim.CI95_low), float(prim.CI95_high)]}
    S["sensitivity_C_500"] = {"congruent": int(sens.analysed_c), "incongruent": int(sens.analysed_i),
                              "D_dB": float(sens.D)}
    S["required_sensitivity_A_400"] = {"congruent": int(resdf.iloc[2].analysed_c),
                                       "incongruent": int(resdf.iloc[2].analysed_i), "D_dB": float(resdf.iloc[2].D)}
    S["supplementary_A_500"] = {"congruent": int(resdf.iloc[3].analysed_c),
                                "incongruent": int(resdf.iloc[3].analysed_i), "D_dB": float(resdf.iloc[3].D)}


def main():
    ap = argparse.ArgumentParser(description="ds006018 Flanker locked pipeline v3 (one participant).")
    ap.add_argument("sub")
    a = ap.parse_args()
    sub = a.sub
    if sub not in AUTHORIZED:
        sys.exit(f"{sub} is not authorised for processing. AUTHORIZED = {AUTHORIZED}")
    out = RUNS / sub
    if out.exists() and any(out.iterdir()):
        sys.exit(f"Refusing to overwrite: {out} already contains files")
    out.mkdir(parents=True, exist_ok=True)
    L = Log()
    S = {"subject": sub, "pipeline": "process_participant_v3.py (implements METHODOLOGY_LOCK_v3)",
         "started": datetime.datetime.now().isoformat(timespec="seconds"), "mne_version": mne.__version__,
         "status": None, "stop_reason": "",
         "locked_settings": {"sfreq": SF, "shift_samples": SHIFT, "primary_electrodes": PRIMARY,
                             "exploratory_electrodes": EXPLORATORY, "reference": REF,
                             "filter": "FIR 0.1-40 Hz zero-phase on EEG and EOG", "epoch_s": EPOCH,
                             "freqs_Hz": FREQS.tolist(), "n_cycles": NC, "zero_mean": True,
                             "windows_s": [WIN_P, WIN_S], "screen_s": SCREEN,
                             "min_trials_per_condition": MIN_TRIALS, "bootstrap": [N_BOOT, SEED]}}
    try:
        run(sub, out, L, S)
        n_fail = sum(1 for c in L.checks if not c["pass"])
        S["status"] = "COMPLETED" if n_fail == 0 else "COMPLETED_WITH_FAILED_CHECKS"
    except Stop as s:
        S["status"] = s.status
        S["stop_reason"] = str(s)
        L.say(f"STOP {s.status}: {s}")
    except Exception as e:  # unexpected: record and report, do not hide
        S["status"] = "ERROR"
        S["stop_reason"] = f"{type(e).__name__}: {e}"
        L.say(traceback.format_exc())
    finally:
        pd.DataFrame(L.checks).to_csv(out / f"checks_{sub}.csv", index=False)
        (out / f"log_{sub}.txt").write_text("\n".join(L.lines) + "\n")
        S["checks_passed"] = sum(c["pass"] for c in L.checks)
        S["checks_failed"] = sum(not c["pass"] for c in L.checks)
        S["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
        (out / f"summary_{sub}.json").write_text(json.dumps(S, indent=2, default=str))
        print(f"\nStatus: {S['status']}; checks passed {S['checks_passed']}, failed {S['checks_failed']}; out {out}")


if __name__ == "__main__":
    main()
