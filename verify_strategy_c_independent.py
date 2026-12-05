#!/usr/bin/env python3
"""READ-ONLY independent verification of the Strategy C artifact rules for one participant.

For every candidate trial recorded in the v5 trial table, this script:
  1. re-extracts the screening interval (-0.3 to +1.0 s, 651 samples) from the filtered continuous recording
     (same reference, EOG construction and 0.1-40 Hz filter as the pipeline);
  2. computes the three Strategy C flags with explicit loop-based brute-force code that does not use the
     pipeline's sliding-window functions:
       frontal amplitude   : any |x| > 200 uV on Fz, FC1 or FC2 in the interval
       frontal peak-to-peak: any 500 ms window (250 samples), starts every 100 ms (50 samples), range > 150 uV, Fz/FC1/FC2
       VEOG peak-to-peak   : any 200 ms window (100 samples), starts every 50 ms (25 samples), range > 150 uV
  3. compares them with the flags stored in the v5 trial table and with the pipeline's vectorised flags.

Writes only to ~/ds006018_inspection/strategy_c_verification_v6/. Modifies no data, no run output and no decision.
Usage: python verify_strategy_c_independent.py sub-002
"""
import json
import sys
import os
from pathlib import Path

import mne
import numpy as np
import pandas as pd

_ROOT = Path(os.environ.get("DS006018_INSPECTION_ROOT", Path.cwd()))
sys.path.insert(0, str(_ROOT / "pipeline_v6"))
import process_participant_v6 as P  # noqa: E402  (data loading and the vectorised comparison only)

mne.set_log_level("ERROR")
OUT = _ROOT / "strategy_c_verification_v6"
OUT.mkdir(parents=True, exist_ok=True)
PRE, POST = 150, 500          # -0.3 s and +1.0 s at 500 Hz, both ends included (651 samples)
AMP, P2P_F, P2P_V = 200.0, 150.0, 150.0


def brute_frontal_amp(x_fr):
    for arr in x_fr:
        for v in arr:
            if abs(v) > AMP:
                return True
    return False


def brute_frontal_p2p(x_fr):
    n = len(x_fr[0])
    for arr in x_fr:
        for start in range(0, n - 250 + 1, 50):
            win = arr[start:start + 250]
            if max(win) - min(win) > P2P_F:
                return True
    return False


def brute_veog_p2p(v):
    n = len(v)
    for start in range(0, n - 100 + 1, 25):
        win = v[start:start + 100]
        if max(win) - min(win) > P2P_V:
            return True
    return False


def verify(sub):
    run = P.HOME / "pipeline_v5" / "runs" / sub
    tt = pd.read_csv(run / f"trial_table_{sub}.csv")
    cand = tt[tt["candidate"].astype(str).str.lower() == "true"].copy()
    raw = P.load_raw(sub)
    raw.filter(l_freq=0.1, h_freq=40.0, picks=["eeg", "eog"], method="fir", phase="zero",
               fir_design="firwin", verbose=False)
    X = {c: raw.get_data(picks=[c])[0] * 1e6 for c in P.PRIMARY + ["VEOG"]}
    N = raw.n_times
    rows, not_eval = [], []
    for _, r in cand.iterrows():
        k = int(r["stim_sample_corrected"])
        a, b = k - PRE, k + POST + 1
        if a < 0 or b > N:
            not_eval.append(int(r["stim_no"]))
            continue
        x_fr = [X[c][a:b].tolist() for c in P.PRIMARY]
        v = X["VEOG"][a:b].tolist()
        bf = (brute_frontal_amp(x_fr), brute_frontal_p2p(x_fr), brute_veog_p2p(v))
        fr_arr = np.stack([X[c][a:b] for c in P.PRIMARY], axis=0)[None]
        vv = X["VEOG"][a:b][None]
        va, vp, vf = P.screen_flags(fr_arr, vv)
        vec = (bool(va.any()), bool(vp.any()), bool(vf.any()))
        stored = (str(r["flag_frontal_amp200"]).lower() == "true", str(r["flag_frontal_p2p150"]).lower() == "true",
                  str(r["flag_VEOG150"]).lower() == "true")
        rows.append({"sub": sub, "stim_no": int(r["stim_no"]), "condition": r["condition"],
                     "n_samples_screen": b - a,
                     "brute_frontal_amp": bf[0], "brute_frontal_p2p": bf[1], "brute_VEOG_p2p": bf[2],
                     "vector_frontal_amp": vec[0], "vector_frontal_p2p": vec[1], "vector_VEOG_p2p": vec[2],
                     "stored_frontal_amp": stored[0], "stored_frontal_p2p": stored[1], "stored_VEOG_p2p": stored[2],
                     "brute_eq_stored": bf == stored, "brute_eq_vector": bf == vec, "vector_eq_stored": vec == stored})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"strategy_c_check_{sub}.csv", index=False)
    n = len(df)
    summ = {
        "sub": sub,
        "candidates_in_v5_trial_table": int(len(cand)),
        "evaluated": n,
        "not_evaluable_outside_recording": not_eval,
        "screen_samples_all_651": bool((df.n_samples_screen == 651).all()) if n else None,
        "mismatch_brute_vs_stored": int((~df.brute_eq_stored).sum()) if n else 0,
        "mismatch_brute_vs_vector": int((~df.brute_eq_vector).sum()) if n else 0,
        "mismatch_vector_vs_stored": int((~df.vector_eq_stored).sum()) if n else 0,
        "mismatch_stim_nos_brute_vs_stored": sorted(df.loc[~df.brute_eq_stored, "stim_no"].tolist()) if n else [],
        "brute_flag_counts": {"frontal_amp": int(df.brute_frontal_amp.sum()) if n else 0,
                              "frontal_p2p": int(df.brute_frontal_p2p.sum()) if n else 0,
                              "VEOG_p2p": int(df.brute_VEOG_p2p.sum()) if n else 0},
        "rejected_strategy_C_brute": int((df.brute_frontal_amp | df.brute_frontal_p2p | df.brute_VEOG_p2p).sum()) if n else 0,
        "rejected_strategy_C_stored": int(tt["rejected_strategy_C"].astype(str).str.lower().eq("true").sum()),
    }
    json.dump(summ, open(OUT / f"strategy_c_summary_{sub}.json", "w"), indent=2)
    print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        verify(s)
