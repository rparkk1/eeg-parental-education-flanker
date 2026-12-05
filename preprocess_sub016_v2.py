#!/usr/bin/env python3
"""Pilot preprocessing and frontal theta power, ds006018 sub-016 (Flanker). Sub-016 only. (v2)

Reads the original dataset read-only. Writes NEW files only to ~/ds006018_inspection/pilot_sub016/.
An existing file name is never overwritten (a _run2, _run3 ... suffix is added instead).

Steps
  1 events.tsv -> stimulus table; candidate trials; cross-check with the earlier validator
  2 load BrainVision; types HEL/HER/VER = eog, LM/RM = eeg; add zero Cz (documentation)
  3 bipolar EOG BEFORE re-referencing: VEOG = VER - Fp2, HEOG = HER - HEL
  4 re-reference EEG to mean(LM, RM)
  5 FIR 0.1-40 Hz zero-phase on EEG AND EOG channels (picks given explicitly)
  6 quality screen (STOP if a primary or mastoid channel is flagged; nothing is interpolated)
  7 epochs -1.0..+1.0 s around the corrected stimulus onset (+10 samples = 20 ms, stimulus codes only); no baseline
  8 candidate trials = experimental (first 10 stimuli excluded), response paired and suffix-matched,
    correct (hand digit == target digit), RT 200-1000 ms on the corrected onset
  9 provisional artifact screens on candidates, window -0.5..+0.8 s (frontal amplitude and peak-to-peak; EOG)
 10 Morlet total power, 4-8 Hz (0.5 Hz), n_cycles = 4, zero_mean = True, per trial
    (MNE units) and amplitude-calibrated units (each bin divided by its measured MNE scale factor)
 11 D = 10*log10(mean_incongruent / mean_congruent) on linear means, no baseline. Planned version:
    arithmetic mean over bins of MNE power. Flagged alternative: the same on calibrated bins.
"""
import csv
import datetime
import re
import sys
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from mne.time_frequency import tfr_array_morlet
from scipy.signal import welch

mne.set_log_level("WARNING")

# ---------------------------------------------------------------- settings
SUB = "sub-016"
# --- Configurable paths (override via environment variables; defaults work from the repo root) ---
DS = Path(os.environ.get("DS006018_DATA_DIR", "ds006018-download"))
EEG_DIR = DS / SUB / "eeg"
STEM = f"{SUB}_task-flanker"
VHDR = EEG_DIR / f"{STEM}_eeg.vhdr"
EVTSV = EEG_DIR / f"{STEM}_events.tsv"
_ROOT = Path(os.environ.get("DS006018_INSPECTION_ROOT", Path.cwd()))
VALID_CSV = _ROOT / "flanker_validation" / "trial_level_all_stimuli.csv"
OUT = _ROOT / "pilot_sub016"
OUT.mkdir(parents=True, exist_ok=True)

SFREQ = 500.0
SHIFT_SAMPLES = 10
PRIMARY = ["Fz", "FC1", "FC2"]
EXPLORATORY = ["F3", "F4"]
TFR_CH = PRIMARY + EXPLORATORY
REF = ["LM", "RM"]
SCALP_EEG = ["Fp1", "Fz", "F3", "F7", "FC5", "FC1", "C3", "T7", "CP5", "CP1", "Pz", "P3", "P7", "O1",
             "Oz", "O2", "P4", "P8", "CP6", "CP2", "C4", "FC6", "FC2", "F4", "F8", "Fp2"]
FREQS = np.arange(4.0, 8.25, 0.5)
N_CYCLES = 4.0
EPOCH = (-1.0, 1.0)
WIN_PRIM = (0.200, 0.400)
WIN_SENS = (0.200, 0.500)
SCREEN = (-0.5, 0.8)
VALID_LIMIT = EPOCH[1] - 0.34        # 4 Hz power kernel >= 1% of peak reaches +/-0.34 s
N_PRACTICE = 10
RT_MIN, RT_MAX = 200.0, 1000.0
CONG = ("11", "12")
STIM = ("11", "12", "21", "22")
REJECT_WARN = 0.25
DIFF_WARN = 0.10                    # difference in rejection rate between conditions that triggers a warning
CAL_AMP = 10e-6                     # amplitude of the synthetic sine used for calibration

FLAT_STD_UV, FLAT_FRAC = 0.5, 0.05
NOISY_P2P_UV, NOISY_FRAC = 150.0, 0.10
LARGE_UV, LARGE_FRAC = 200.0, 0.01
STD_RATIO = 3.0

STARTED = datetime.datetime.now().isoformat(timespec="seconds")
SUMMARY = []


def out_path(name):
    p = OUT / name
    if not p.exists():
        return p
    stem, suf = p.stem, p.suffix
    i = 2
    while (OUT / f"{stem}_run{i}{suf}").exists():
        i += 1
    return OUT / f"{stem}_run{i}{suf}"


def say(msg=""):
    print(msg, flush=True)
    SUMMARY.append(msg)


def finish(status, reason=""):
    p = out_path("pilot_summary_sub016.md")
    header = [f"# Pilot summary: {SUB} (Flanker, v2). Status: {status}", "",
              f"Started {STARTED}; finished {datetime.datetime.now().isoformat(timespec='seconds')}",
              f"MNE {mne.__version__}; reason: {reason}" if reason else f"MNE {mne.__version__}", ""]
    p.write_text("\n".join(header + SUMMARY) + "\n")
    print("\nSummary written to", p, flush=True)
    sys.exit(0 if status.startswith("completed") else 3)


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


def sliding_range(X, win, step, thr, times):
    """X (n, ch, T) uV. Per trial: flag if any window of any channel has max-min > thr;
    also return the largest range seen and the first flagged window start (s)."""
    n, _, T = X.shape
    flag = np.zeros(n, bool)
    first_t = np.full(n, np.nan)
    maxr = np.zeros(n)
    for s in range(0, T - win + 1, step):
        seg = X[:, :, s:s + win]
        r = (seg.max(axis=2) - seg.min(axis=2)).max(axis=1)
        maxr = np.maximum(maxr, r)
        hit = r > thr
        new = hit & ~flag
        first_t[new] = times[s]
        flag |= hit
    return flag, first_t, maxr


def abs_exceed(X, thr, times):
    m = (np.abs(X) > thr).any(axis=1)
    flag = m.any(axis=1)
    first_idx = m.argmax(axis=1)
    first_t = np.where(flag, times[first_idx], np.nan)
    maxabs = np.abs(X).max(axis=(1, 2))
    return flag, first_t, maxabs


def qc_metrics(x_uv):
    n_seg = len(x_uv) // int(SFREQ)
    seg = x_uv[: n_seg * int(SFREQ)].reshape(n_seg, int(SFREQ))
    seg_std = seg.std(axis=1)
    seg_p2p = seg.max(axis=1) - seg.min(axis=1)
    return {"std_uV": float(x_uv.std()),
            "flat_frac_1s": float((seg_std < FLAT_STD_UV).mean()),
            "noisy_frac_1s_p2p_gt150": float((seg_p2p > NOISY_P2P_UV).mean()),
            "large_frac_samples_abs_gt200": float((np.abs(x_uv) > LARGE_UV).mean())}


def calibration_factors(freqs):
    """MNE Morlet power of a known sine (amplitude CAL_AMP) divided by its amplitude squared.
    Dividing MNE power by these factors gives amplitude-equivalent power per frequency bin."""
    t = np.arange(0, 4, 1 / SFREQ)
    out = []
    for f in freqs:
        x = (CAL_AMP * np.sin(2 * np.pi * f * t))[None, None, :]
        P = tfr_array_morlet(x, SFREQ, [f], n_cycles=N_CYCLES, zero_mean=True, output="power")[0, 0, 0]
        out.append(P[int(1.5 * SFREQ): int(2.5 * SFREQ)].mean() / CAL_AMP ** 2)
    return np.array(out)


# ---------------------------------------------------------------- 1. events and candidate trials
say("## 1. Events and candidate trials (events.tsv)")
ev = [{"t": float(r["onset"]), "s": int(float(r["sample"])), "code": norm(r["value"])}
      for r in csv.DictReader(open(EVTSV), delimiter="\t")]
for e in ev:
    e["kind"] = kind(e["code"])
counts = {}
for e in ev:
    counts[e["kind"]] = counts.get(e["kind"], 0) + 1
say(f"Events in file: {len(ev)}; by kind: {counts}")
stim_ix = [k for k, e in enumerate(ev) if e["kind"] == "stim"]
trials = []
for n, i in enumerate(stim_ix, start=1):
    st = ev[i]
    code = st["code"]
    phase = "practice" if n <= N_PRACTICE else "experimental"
    cond = "congruent" if code in CONG else "incongruent"
    row = {"sub": SUB, "stim_no": n, "phase": phase, "condition": cond, "stim_code": code,
           "stim_sample_tsv": st["s"], "stim_sample_corrected": st["s"] + SHIFT_SAMPLES,
           "stim_time_corrected_s": round((st["s"] + SHIFT_SAMPLES) / SFREQ, 3),
           "resp_code": "", "hand": "", "rt_raw_ms": "", "rt_corrected_ms": "", "pair_ok": False,
           "correct": "", "rt_ok": False, "candidate": False, "rt_ok_raw": False, "candidate_raw_rt": False}
    nxt = ev[i + 1] if i + 1 < len(ev) else None
    if nxt is not None and nxt["kind"] == "resp":
        rc = nxt["code"]
        raw_rt = (nxt["t"] - st["t"]) * 1000.0
        corr_rt = raw_rt - SHIFT_SAMPLES / SFREQ * 1000.0
        suffix_ok = rc[1:] == code
        correct = int(rc[0] == rc[2]) if suffix_ok else ""
        row.update({"resp_code": rc, "hand": "left" if rc[0] == "1" else "right",
                    "rt_raw_ms": round(raw_rt, 1), "rt_corrected_ms": round(corr_rt, 1),
                    "pair_ok": suffix_ok, "correct": correct,
                    "rt_ok": RT_MIN <= corr_rt <= RT_MAX, "rt_ok_raw": RT_MIN <= raw_rt <= RT_MAX})
        row["candidate"] = bool(phase == "experimental" and suffix_ok and correct == 1 and row["rt_ok"])
        row["candidate_raw_rt"] = bool(phase == "experimental" and suffix_ok and correct == 1 and row["rt_ok_raw"])
    trials.append(row)
meta = pd.DataFrame(trials)
n_stim = len(meta)
say(f"Stimulus codes {n_stim}: practice {(meta.phase == 'practice').sum()}, experimental {(meta.phase == 'experimental').sum()}")
cand_mask_tbl = meta.candidate.astype(bool).values
say("Candidates (corrected-onset RT): congruent {}, incongruent {}".format(
    int((meta.candidate & (meta.condition == 'congruent')).sum()),
    int((meta.candidate & (meta.condition == 'incongruent')).sum())))
say("Candidates (raw RT): congruent {}, incongruent {}".format(
    int((meta.candidate_raw_rt & (meta.condition == 'congruent')).sum()),
    int((meta.candidate_raw_rt & (meta.condition == 'incongruent')).sum())))
vc = [r for r in csv.DictReader(open(VALID_CSV)) if r["sub"] == SUB and r["phase"] == "experimental"]
v_c = sum(1 for r in vc if r["status"] == "correct_in_window" and r["condition"] == "congruent")
v_i = sum(1 for r in vc if r["status"] == "correct_in_window" and r["condition"] == "incongruent")
m_c = int((meta.candidate & (meta.condition == 'congruent')).sum())
m_i = int((meta.candidate & (meta.condition == 'incongruent')).sum())
say(f"Cross-check with validator: validator {v_c}/{v_i}, this script {m_c}/{m_i}")
if (v_c, v_i) != (m_c, m_i):
    finish("stopped", "candidate counts differ from the validator output")

# ---------------------------------------------------------------- 2. load, EOG, reference, filter
say("\n## 2. Loading, EOG, reference and filter")
raw = mne.io.read_raw_brainvision(str(VHDR), preload=True, verbose="WARNING")
raw.set_channel_types({"HEL": "eog", "HER": "eog", "VER": "eog", "LM": "eeg", "RM": "eeg"})
raw = mne.add_reference_channels(raw, ref_channels=["Cz"])
raw = mne.set_bipolar_reference(raw, anode=["VER"], cathode=["Fp2"], ch_name=["VEOG"], drop_refs=False)
raw = mne.set_bipolar_reference(raw, anode=["HER"], cathode=["HEL"], ch_name=["HEOG"], drop_refs=False)
raw.set_channel_types({"VEOG": "eog", "HEOG": "eog"})
say("Loaded; types set; Cz added (zero); VEOG = VER - Fp2 and HEOG = HER - HEL built before referencing")
raw.set_eeg_reference(REF, ch_type="eeg", verbose=False)
lm_rm = raw.get_data(picks=REF).mean(axis=0)
say(f"Re-referenced to mean(LM, RM); check: mean of referenced LM and RM = {np.max(np.abs(lm_rm)):.1e} V")
if np.max(np.abs(lm_rm)) > 1e-12:
    finish("stopped", "re-referencing did not apply")
raw_unf = raw.copy()
raw.filter(l_freq=0.1, h_freq=40.0, picks=["eeg", "eog"], method="fir", phase="zero", fir_design="firwin",
           verbose=False)
for c in ["VEOG", "HEOG"]:
    if abs(raw.get_data(picks=[c]).mean()) > 1e-3:
        finish("stopped", f"{c} not filtered")
say("Filtered 0.1-40 Hz (FIR, zero-phase) on EEG and EOG channels")
raw_path = out_path(f"raw_filtered_0.1-40Hz_{SUB}_raw.fif")
raw.save(raw_path, overwrite=False)
say(f"Saved filtered continuous copy: {raw_path.name}")

# ---------------------------------------------------------------- 3. quality
say("\n## 3. Channel quality (filtered continuous data; nothing interpolated)")
qc_names = [c for c in raw.ch_names if c in SCALP_EEG + REF + ["VEOG", "HEOG", "Cz"]]
rows = []
for c in qc_names:
    m = qc_metrics(raw.get_data(picks=[c])[0] * 1e6)
    m["channel"] = c
    m["role"] = ("primary" if c in PRIMARY else "exploratory" if c in EXPLORATORY else
                 "reference" if c in REF else "eog" if c in ("VEOG", "HEOG") else "other")
    rows.append(m)
qc = pd.DataFrame(rows)
scalp_median = qc[qc["channel"].isin(SCALP_EEG)]["std_uV"].median()
qc["std_ratio_to_scalp_median"] = qc["std_uV"] / scalp_median
flg = []
for _, r in qc.iterrows():
    f = []
    if r["flat_frac_1s"] > FLAT_FRAC:
        f.append("flat")
    if r["noisy_frac_1s_p2p_gt150"] > NOISY_FRAC:
        f.append("noisy")
    if r["large_frac_samples_abs_gt200"] > LARGE_FRAC:
        f.append("large_amplitude")
    if r["channel"] in SCALP_EEG and r["std_ratio_to_scalp_median"] > STD_RATIO:
        f.append("high_std")
    flg.append(";".join(f))
qc["flags"] = flg
qc_path = out_path("channel_quality_sub016.csv")
qc.to_csv(qc_path, index=False)
say(qc[["channel", "role", "std_uV", "noisy_frac_1s_p2p_gt150", "large_frac_samples_abs_gt200",
        "std_ratio_to_scalp_median", "flags"]].round(3).to_string(index=False))
blocking = qc[qc["role"].isin(["primary", "reference"]) & (qc["flags"] != "")]
if len(blocking):
    say("PRIMARY OR MASTOID CHANNEL FLAGGED:\n" + blocking[["channel", "flags"]].to_string(index=False))
    finish("stopped", "primary or mastoid channel flagged; not interpolated; review required")
say("No primary (Fz, FC1, FC2) or mastoid (LM, RM) channel flagged.")

psd_chs = ["Fz", "FC1", "FC2", "F3", "F4", "LM", "RM", "VEOG", "HEOG"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, src, title in [(axes[0], raw_unf, "Before 0.1-40 Hz filter (after referencing)"),
                       (axes[1], raw, "After 0.1-40 Hz filter")]:
    for c in psd_chs:
        f, p = welch(src.get_data(picks=[c])[0] * 1e6, fs=SFREQ, nperseg=2048)
        k = (f > 0) & (f <= 60)
        ax.semilogy(f[k], p[k], label=c, lw=1)
    ax.axvline(60, color="k", ls="--", lw=0.8)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("Frequency (Hz)")
axes[0].set_ylabel("PSD (uV^2/Hz)")
axes[1].legend(fontsize=7, ncol=3)
fig.tight_layout()
f_psd = out_path("psd_before_after_filter_sub016.png")
fig.savefig(f_psd, dpi=110)
plt.close(fig)
say(f"Saved {f_psd.name}")

i0, i1 = int(100 * SFREQ), int(110 * SFREQ)
fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
trace_chs = ["Fz", "FC1", "FC2", "F3", "F4", "LM", "RM", "VEOG", "HEOG"]
for ax, src, title in [(axes[0], raw_unf, "Before filter (referenced, demeaned per channel)"),
                       (axes[1], raw, "After 0.1-40 Hz filter (demeaned per channel)")]:
    tt = np.arange(i0, i1) / SFREQ
    for k, c in enumerate(trace_chs):
        x = src.get_data(picks=[c])[0][i0:i1] * 1e6
        ax.plot(tt, x - x.mean() - k * 150, lw=0.6)
    ax.set_yticks([-k * 150 for k in range(len(trace_chs))])
    ax.set_yticklabels(trace_chs, fontsize=8)
    ax.set_title(title, fontsize=9)
axes[1].set_xlabel("Time (s), 100-110 s")
fig.tight_layout()
f_tr = out_path("raw_vs_filtered_traces_sub016.png")
fig.savefig(f_tr, dpi=110)
plt.close(fig)
say(f"Saved {f_tr.name}")

# ---------------------------------------------------------------- 4. epochs (all stimuli), save
say("\n## 4. Epochs")
events = np.column_stack([meta["stim_sample_corrected"].values, np.zeros(n_stim, dtype=int),
                          meta["stim_code"].astype(int).values]).astype(int)
epochs = mne.Epochs(raw, events, event_id={"11": 11, "12": 12, "21": 21, "22": 22}, tmin=EPOCH[0],
                    tmax=EPOCH[1], baseline=None, metadata=meta, preload=True,
                    reject_by_annotation=False, verbose=False)
say(f"Epochs: {len(epochs)} of {n_stim} stimulus events; window {EPOCH[0]} to {EPOCH[1]} s; no baseline")
if len(epochs) != n_stim:
    finish("stopped", "MNE dropped stimulus epochs")
ep_path = out_path("epochs_stimlocked_sub016-epo.fif")
epochs.save(ep_path, overwrite=False)
say(f"Saved all {len(epochs)} epochs with metadata: {ep_path.name}")
times = epochs.times
cand = epochs.metadata["candidate"].astype(bool).values
cand_idx = np.where(cand)[0]
cond_all = epochs.metadata["condition"].values
cond_c = cond_all[cand_idx]
n_c_cong = int((cond_c == "congruent").sum())
n_c_inc = int((cond_c == "incongruent").sum())

# ---------------------------------------------------------------- 5. artifact screens (candidates)
say("\n## 5. Provisional artifact screens on candidate trials (window -0.5..+0.8 s)")
screen_chs = ["Fz", "FC1", "FC2", "VEOG", "HEOG"]
Xall = epochs.get_data(picks=screen_chs)[cand_idx] * 1e6
s_mask = (times >= SCREEN[0] - 1e-9) & (times <= SCREEN[1] + 1e-9)
X = Xall[:, :, s_mask]
ts = times[s_mask]
fr = [screen_chs.index(c) for c in PRIMARY]
ve = [screen_chs.index("VEOG")]
he = [screen_chs.index("HEOG")]
r1, f1, m1 = abs_exceed(X[:, fr], 200.0, ts)
r2, f2, m2 = sliding_range(X[:, fr], 250, 50, 150.0, ts)
r3, f3, m3 = sliding_range(X[:, ve], 100, 25, 150.0, ts)
r4, f4, m4 = sliding_range(X[:, he], 50, 5, 32.0, ts)
RULES = [
    dict(key="amp200_frontal", desc="abs > 200 uV, Fz/FC1/FC2", window="-0.5..+0.8 s", thr=200, flag=r1, first=f1, maxv=m1,
         maxlabel="max abs (uV)", origin="lab rule (MMN/P3b/ERN +/-200 uV)"),
    dict(key="p2p150_500ms_frontal", desc="peak-to-peak > 150 uV, 500 ms windows, 100 ms steps, Fz/FC1/FC2",
         window="-0.5..+0.8 s", thr=150, flag=r2, first=f2, maxv=m2, maxlabel="max 500 ms range (uV)",
         origin="ERP CORE ERN per-participant values 50-200 (median 150), 500 ms windows"),
    dict(key="veog_p2p150_200ms", desc="VEOG peak-to-peak > 150 uV, 200 ms windows, 50 ms steps (uncorrected VEOG)",
         window="-0.5..+0.8 s", thr=150, flag=r3, first=f3, maxv=m3, maxlabel="max 200 ms range (uV)",
         origin="lab VEOG rule (MMN/P3b); applied to uncorrected VEOG over a broader window"),
    dict(key="heog_32uV_100ms", desc="HEOG peak-to-peak > 32 uV, 100 ms windows, 10 ms steps (APPROXIMATION of the lab step-like rule)",
         window="-0.5..+0.8 s", thr=32, flag=r4, first=f4, maxv=m4, maxlabel="max 100 ms range (uV)",
         origin="P3b uncorrected HEOG 32 uV (stimulus window); algorithm approximated, not the ERPLAB step rule"),
]
R = np.column_stack([r["flag"] for r in RULES])
keys = [r["key"] for r in RULES]
rule_full = np.zeros((n_stim, len(RULES)), bool)
rule_full[cand_idx] = R
any_full = rule_full.any(axis=1)
pos_cong = cond_c == "congruent"
pos_inc = cond_c == "incongruent"
say(f"Candidates: congruent {n_c_cong}, incongruent {n_c_inc}, total {len(cand_idx)}")
art_rows = []
for j, r in enumerate(RULES):
    only = int((R[:, j] & (R.sum(axis=1) == 1)).sum())
    other = int((R[:, j] & (np.delete(R, j, axis=1).any(axis=1))).sum())
    rc_ = int((R[:, j] & pos_cong).sum())
    ri_ = int((R[:, j] & pos_inc).sum())
    q = np.percentile(r["maxv"], [50, 90, 99])
    art_rows.append({"rule": r["key"], "description": r["desc"], "window": r["window"], "threshold_uV": r["thr"],
                     "origin": r["origin"], "candidates_congruent": n_c_cong, "candidates_incongruent": n_c_inc,
                     "rejected_congruent": rc_, "rejected_incongruent": ri_, "rejected_total": int(R[:, j].sum()),
                     "rejected_pct_of_candidates": round(100 * R[:, j].mean(), 1),
                     "rate_congruent_pct": round(100 * rc_ / n_c_cong, 1),
                     "rate_incongruent_pct": round(100 * ri_ / n_c_inc, 1),
                     "rejected_only_by_this_rule": only, "also_rejected_by_other_rules": other,
                     "max_value_median": round(float(q[0]), 1), "max_value_p90": round(float(q[1]), 1),
                     "max_value_p99": round(float(q[2]), 1), "max_value_metric": r["maxlabel"]})
    say(f"  {r['key']:24s} rejected {int(R[:, j].sum()):3d} ({100*R[:, j].mean():5.1f}%): congruent {rc_}/{n_c_cong} ({100*rc_/n_c_cong:.1f}%), incongruent {ri_}/{n_c_inc} ({100*ri_/n_c_inc:.1f}%); "
        f"{r['maxlabel']} median {q[0]:.1f}, p90 {q[1]:.1f}")
any_c = int(R.any(axis=1).sum())
art_rows.append({"rule": "ANY_RULE", "description": "union of the four rules", "window": "", "threshold_uV": "",
                 "origin": "", "candidates_congruent": n_c_cong, "candidates_incongruent": n_c_inc,
                 "rejected_congruent": int((R.any(axis=1) & pos_cong).sum()),
                 "rejected_incongruent": int((R.any(axis=1) & pos_inc).sum()), "rejected_total": any_c,
                 "rejected_pct_of_candidates": round(100 * any_c / len(cand_idx), 1),
                 "rate_congruent_pct": round(100 * (R.any(axis=1) & pos_cong).sum() / n_c_cong, 1),
                 "rate_incongruent_pct": round(100 * (R.any(axis=1) & pos_inc).sum() / n_c_inc, 1),
                 "rejected_only_by_this_rule": "", "also_rejected_by_other_rules": "",
                 "max_value_median": "", "max_value_p90": "", "max_value_p99": "", "max_value_metric": ""})
art_path = out_path("artifact_rejection_summary_sub016.csv")
pd.DataFrame(art_rows).to_csv(art_path, index=False)
say(f"Saved {art_path.name}")
rate_any = any_c / len(cand_idx)
diff = (R.any(axis=1)[pos_inc].mean() - R.any(axis=1)[pos_cong].mean())
if rate_any > REJECT_WARN:
    say(f"QC WARNING: {100*rate_any:.1f}% of candidates rejected (> 25%). Not an automatic exclusion.")
if abs(diff) > DIFF_WARN:
    say(f"QC WARNING: rejection rates differ between conditions by {100*diff:+.1f} percentage points "
        f"(incongruent minus congruent). This can bias the contrast.")

# sensitivity analysis sets (pre-specified; the planned primary set is all four rules)
SETS = {"primary_all_rules": [0, 1, 2, 3],
        "sensitivity_frontal_only": [0, 1],
        "sensitivity_frontal_plus_VEOG": [0, 1, 2]}
kept_by_set = {}
for name, idxs in SETS.items():
    k = ~R[:, idxs].any(axis=1)
    kept_by_set[name] = k
    say(f"  kept under {name}: congruent {int((k & pos_cong).sum())}, incongruent {int((k & pos_inc).sum())}")

# ---------------------------------------------------------------- 6. trial table
tt_out = meta.copy()
for j, r in enumerate(RULES):
    tt_out["rej_" + r["key"]] = [bool(rule_full[i, j]) if cand[i] else "" for i in range(n_stim)]
tt_out["any_rule"] = [bool(any_full[i]) if cand[i] else "" for i in range(n_stim)]
for name in SETS:
    kk = np.zeros(n_stim, bool)
    kk[cand_idx] = kept_by_set[name]
    tt_out["kept_" + name] = [bool(kk[i]) if cand[i] else False for i in range(n_stim)]
reasons = []
for i in range(n_stim):
    row = meta.iloc[i]
    if row.phase == "practice":
        reasons.append("practice")
    elif row.resp_code == "":
        reasons.append("missing_response")
    elif not row.pair_ok:
        reasons.append("suffix_mismatch")
    elif row.correct != 1:
        reasons.append("incorrect")
    elif not row.rt_ok:
        reasons.append("rt_outside_200_1000")
    elif any_full[i]:
        reasons.append("artifact:" + "+".join(r["key"] for j, r in enumerate(RULES) if rule_full[i, j]))
    else:
        reasons.append("kept")
tt_out["exclusion_reason"] = reasons
tt_path = out_path("trial_table_sub016.csv")
tt_out.to_csv(tt_path, index=False)
say(f"Saved {tt_path.name}")
stage = pd.Series(reasons).value_counts().rename_axis("stage").reset_index(name="n_stimuli")
stage.to_csv(out_path("stage_counts_sub016.csv"), index=False)
say("Trial stages (410 stimuli):\n" + stage.to_string(index=False))

# ---------------------------------------------------------------- 7. Morlet power for candidates
say("\n## 6. Morlet power (candidates, then subsets)")
cand_epochs = epochs[cand]
P = tfr_array_morlet(cand_epochs.get_data(picks=TFR_CH), SFREQ, FREQS, n_cycles=N_CYCLES, zero_mean=True,
                     output="power", use_fft=True, decim=1, n_jobs=1)          # (n_c, 5, 9, T) V^2, MNE units
say(f"MNE Morlet power array (candidates, channels, frequencies, times): {P.shape}")
cal = calibration_factors(FREQS)
cal_path = out_path("morlet_calibration_factors_sub016.csv")
pd.DataFrame({"frequency_Hz": FREQS, "mne_power_per_unit_amplitude_sq": cal,
              "factor_times_frequency": cal * FREQS}).to_csv(cal_path, index=False)
say("MNE scale factor per bin (MNE power / true amplitude^2): " +
    ", ".join(f"{f:.1f} Hz: {c:.1f}" for f, c in zip(FREQS, cal)))
say(f"Scale factor x frequency = {np.round(cal * FREQS, 1)} (constant => factor is proportional to 1/f)")
P_cal = P / cal[None, None, :, None]                                             # amplitude-equivalent
P_uv2 = P * 1e12                                                                  # MNE units in uV^2 (not calibrated)
P_cal_uv2 = P_cal * 1e12                                                          # calibrated, uV^2
ct = cand_epochs.times
tw_p = (ct >= WIN_PRIM[0] - 1e-9) & (ct <= WIN_PRIM[1] + 1e-9)
tw_s = (ct >= WIN_SENS[0] - 1e-9) & (ct <= WIN_SENS[1] + 1e-9)
assert WIN_SENS[1] <= VALID_LIMIT, "analysis window reaches the edge zone"
say(f"Analysis windows lie inside the valid interior (|t| <= {VALID_LIMIT:.2f} s): primary 0.20-0.40 s, sensitivity 0.20-0.50 s")
if not np.isfinite(P).all() or (P < 0).any():
    finish("stopped", "non-finite or negative power")
say(f"Largest calibrated power among candidates: {P_cal_uv2.max():.1f} uV^2")
flat_argmax = np.unravel_index(np.argmax(P_cal_uv2), P_cal_uv2.shape)
say(f"  at candidate {flat_argmax[0]} (epoch index {cand_idx[flat_argmax[0]]}), channel {TFR_CH[flat_argmax[1]]}, "
    f"frequency {FREQS[flat_argmax[2]]:.1f} Hz, time {ct[flat_argmax[3]]:+.3f} s "
    f"(outside the valid interior and screen window at this time: {not (abs(ct[flat_argmax[3]]) <= VALID_LIMIT)})")


def window_power(Parr, rows, chans, tw):
    sel = Parr[rows]
    if sel.shape[0] == 0:
        return float("nan")
    Pm = sel.mean(axis=0)                              # step 1: arithmetic mean over trials
    ch = [TFR_CH.index(c) for c in chans]
    Pm = Pm[ch].mean(axis=0)                           # step 2: channels
    Pm = Pm.mean(axis=0)                               # step 3: frequency bins
    return float(Pm[tw].mean())                        # step 4: time window


def contrast(Parr, rows_c, rows_i, chans, tw):
    mc = window_power(Parr, rows_c, chans, tw)
    mi = window_power(Parr, rows_i, chans, tw)
    return mc, mi, 10.0 * np.log10(mi / mc)


OUTCOME = []
for set_name in SETS:
    keep = kept_by_set[set_name]
    rc_mask = keep & pos_cong
    ri_mask = keep & pos_inc
    for scaling, Parr, unit in [("MNE units (planned)", P_uv2, "uV^2, MNE scale"),
                                ("amplitude-calibrated (flagged alternative)", P_cal_uv2, "uV^2, amplitude-equivalent")]:
        for wname, tw in [("primary 0.200-0.400 s", tw_p), ("sensitivity 0.200-0.500 s", tw_s)]:
            mc, mi, d = contrast(Parr, rc_mask, ri_mask, PRIMARY, tw)
            OUTCOME.append(dict(artifact_set=set_name, scaling=scaling, window=wname, channels="Fz+FC1+FC2",
                                n_congruent=int(rc_mask.sum()), n_incongruent=int(ri_mask.sum()),
                                mean_power_congruent=mc, mean_power_incongruent=mi, unit=unit, D_dB=d))
        if set_name == "primary_all_rules":
            for ch in PRIMARY + EXPLORATORY:
                mc, mi, d = contrast(Parr, rc_mask, ri_mask, [ch], tw_p)
                OUTCOME.append(dict(artifact_set=set_name, scaling=scaling, window="primary 0.200-0.400 s",
                                    channels=ch + (" (exploratory)" if ch in EXPLORATORY else ""),
                                    n_congruent=int(rc_mask.sum()), n_incongruent=int(ri_mask.sum()),
                                    mean_power_congruent=mc, mean_power_incongruent=mi, unit=unit, D_dB=d))
# robustness: mean of per-trial dB (planned scaling, primary set, not primary)
keep = kept_by_set["primary_all_rules"]
ch_ix = [TFR_CH.index(c) for c in PRIMARY]
per_trial = P_uv2[:, ch_ix][:, :, :, tw_p].mean(axis=(1, 2, 3))
db = 10.0 * np.log10(per_trial)
d_rob = db[keep & pos_inc].mean() - db[keep & pos_cong].mean()
OUTCOME.append(dict(artifact_set="primary_all_rules", scaling="MNE units (planned)", window="primary 0.200-0.400 s",
                    channels="Fz+FC1+FC2", n_congruent=int((keep & pos_cong).sum()),
                    n_incongruent=int((keep & pos_inc).sum()), mean_power_congruent="", mean_power_incongruent="",
                    unit="dB", D_dB=float(d_rob)))
outc = pd.DataFrame(OUTCOME)
res_path = out_path("theta_power_results_sub016.csv")
outc.to_csv(res_path, index=False)
say(outc[["artifact_set", "scaling", "window", "channels", "n_congruent", "n_incongruent", "D_dB"]]
    .round(3).to_string(index=False))
say(f"Saved {res_path.name}")
D_planned = outc[(outc.artifact_set == "primary_all_rules") & (outc.scaling.str.startswith("MNE")) &
                 (outc.window.str.startswith("primary")) & (outc.channels == "Fz+FC1+FC2")].D_dB.iloc[0]
D_cal = outc[(outc.artifact_set == "primary_all_rules") & (outc.scaling.str.startswith("amplitude")) &
             (outc.window.str.startswith("primary")) & (outc.channels == "Fz+FC1+FC2")].D_dB.iloc[0]
say(f"\nPlanned primary D (MNE units, arithmetic mean over bins) = {D_planned:.3f} dB")
say(f"Amplitude-calibrated D (same windows and trials) = {D_cal:.3f} dB")
say(f"Difference caused by the frequency scaling = {D_cal - D_planned:+.3f} dB  -> DECISION REQUIRED before reporting one primary value")
if not (np.isfinite(D_planned) and np.isfinite(D_cal)):
    finish("stopped", "non-finite contrast")

# ---------------------------------------------------------------- 8. figures
say("\n## 7. Figures")
fz_all = epochs.get_data(picks=["Fz"])[:, 0] * 1e6
acc = list(cand_idx[np.where(kept_by_set["primary_all_rules"])[0][:4]])
rej = [i for i in cand_idx if any_full[i]][:4]
fig, axes = plt.subplots(4, 2, figsize=(12, 10), sharex=True)
for col, (lab, idxs) in enumerate([("accepted", acc), ("rejected", rej)]):
    for ri in range(4):
        ax = axes[ri, col]
        if ri < len(idxs):
            i = idxs[ri]
            ax.plot(times, fz_all[i], lw=0.7)
            ax.axvspan(SCREEN[0], SCREEN[1], color="grey", alpha=0.1)
            ax.axvspan(WIN_PRIM[0], WIN_PRIM[1], color="orange", alpha=0.15)
            hit = "+".join(r["key"] for j, r in enumerate(RULES) if rule_full[i, j]) or "none"
            ax.set_title(f"{lab}: stim {int(meta.stim_no[i])} {meta.condition[i]} [{hit}]", fontsize=7)
        ax.set_ylim(-300, 300)
for ax in axes[:, 0]:
    ax.set_ylabel("Fz (uV)")
axes[-1, 0].set_xlabel("Time from stimulus (s)")
axes[-1, 1].set_xlabel("Time from stimulus (s)")
fig.tight_layout()
f_ep = out_path("epoch_examples_Fz_sub016.png")
fig.savefig(f_ep, dpi=100)
plt.close(fig)
say(f"Saved {f_ep.name} (grey = screen window, orange = primary window)")

eog = epochs.get_data(picks=["VEOG", "HEOG"]) * 1e6
ve_ex = [i for i in cand_idx if rule_full[i, 2]][:3]
he_ex = [i for i in cand_idx if rule_full[i, 3] and not rule_full[i, 2]][:3]
fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharey="row")
for k, i in enumerate(ve_ex):
    axes[0, k].plot(times, eog[i, 0], lw=0.7)
    axes[0, k].set_title(f"VEOG-rejected: stim {int(meta.stim_no[i])}", fontsize=8)
for k, i in enumerate(he_ex):
    axes[1, k].plot(times, eog[i, 1], lw=0.7, color="tab:green")
    axes[1, k].set_title(f"HEOG-rejected (HEOG rule only): stim {int(meta.stim_no[i])}", fontsize=8)
for ax in axes.ravel():
    ax.axvspan(SCREEN[0], SCREEN[1], color="grey", alpha=0.1)
    ax.axvspan(WIN_PRIM[0], WIN_PRIM[1], color="orange", alpha=0.15)
axes[1, 0].set_xlabel("Time (s)")
fig.tight_layout()
f_eog = out_path("eog_screening_examples_sub016.png")
fig.savefig(f_eog, dpi=100)
plt.close(fig)
say(f"Saved {f_eog.name}")

keep = kept_by_set["primary_all_rules"]
ch_fz = TFR_CH.index("Fz")
Pc = P_cal_uv2[keep & pos_cong][:, ch_fz].mean(axis=0)
Pi = P_cal_uv2[keep & pos_inc][:, ch_fz].mean(axis=0)
ratio = 10.0 * np.log10(Pi / Pc)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
vmax = np.nanmax(np.abs(ratio))
for ax, img, ttl, cb in [(axes[0], Pc, "Congruent: mean power (calibrated uV^2)", "uV^2"),
                         (axes[1], Pi, "Incongruent: mean power (calibrated uV^2)", "uV^2"),
                         (axes[2], ratio, "10 log10(inc / cong), no baseline", "dB")]:
    if cb == "uV^2":
        im = ax.pcolormesh(ct, FREQS, img, shading="auto", cmap="magma")
    else:
        im = ax.pcolormesh(ct, FREQS, img, shading="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.axvline(-VALID_LIMIT, color="w", ls=":", lw=1)
    ax.axvline(VALID_LIMIT, color="w", ls=":", lw=1)
    ax.axvspan(WIN_PRIM[0], WIN_PRIM[1], fc="none", ec="k", ls="--")
    ax.set_title(ttl, fontsize=9)
    ax.set_xlabel("Time (s); dotted = valid-interior limit; dashed = 200-400 ms")
    ax.set_ylabel("Frequency (Hz)")
    fig.colorbar(im, ax=ax, label=cb)
fig.suptitle(f"{SUB} Fz, Morlet power, kept trials (n congruent {int((keep & pos_cong).sum())}, incongruent {int((keep & pos_inc).sum())})", fontsize=10)
fig.tight_layout()
f_tfr = out_path("tfr_Fz_congruent_incongruent_sub016.png")
fig.savefig(f_tfr, dpi=100)
plt.close(fig)
say(f"Saved {f_tfr.name}")

ch_ix = [TFR_CH.index(c) for c in PRIMARY]
fig, ax = plt.subplots(figsize=(10, 4))
for cond, col, rows in [("congruent", "tab:blue", keep & pos_cong), ("incongruent", "tab:red", keep & pos_inc)]:
    tc = P_cal_uv2[rows][:, ch_ix].mean(axis=(1, 2))
    m = tc.mean(axis=0)
    se = tc.std(axis=0, ddof=1) / np.sqrt(tc.shape[0])
    ax.plot(ct, m, color=col, label=f"{cond} (n={tc.shape[0]})")
    ax.fill_between(ct, m - se, m + se, color=col, alpha=0.2)
ax.axvspan(WIN_PRIM[0], WIN_PRIM[1], color="orange", alpha=0.15, label="200-400 ms")
ax.axvline(-VALID_LIMIT, color="k", ls=":")
ax.axvline(VALID_LIMIT, color="k", ls=":")
ax.set_xlabel("Time from stimulus (s)")
ax.set_ylabel("4-8 Hz power, calibrated (uV^2), Fz/FC1/FC2")
ax.legend(fontsize=8)
fig.tight_layout()
f_ts = out_path("theta_timecourse_primary_sub016.png")
fig.savefig(f_ts, dpi=110)
plt.close(fig)
say(f"Saved {f_ts.name}")

# ---------------------------------------------------------------- 9. checks and decision points
say("\n## 8. Checks and decisions")
say(f"Candidates {len(cand_idx)}; rejected by at least one screen {any_c} ({100*rate_any:.1f}%)")
say(f"Remaining (primary set): congruent {int((keep & pos_cong).sum())}, incongruent {int((keep & pos_inc).sum())}")
if min(int((keep & pos_cong).sum()), int((keep & pos_inc).sum())) < 50:
    say("WARNING: fewer than 50 trials in a condition after the primary screens.")
say("DECISION 1 (frequency scaling): MNE Morlet power scales as 1/f; a plain average over 4-8 Hz bins weights 4 Hz about twice as much as 8 Hz.")
say("DECISION 2 (artifact rule): the HEOG rule is an approximation; compare the sensitivity sets before choosing a rule set.")
say("DECISION 3: whether to accept the primary screens as final, given the QC warnings above.")
status = "completed_with_decisions_required"
finish(status, "pilot ran; decisions listed in section 8 must be made before reporting a primary value")
