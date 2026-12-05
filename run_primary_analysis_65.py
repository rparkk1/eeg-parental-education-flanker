#!/usr/bin/env python3
"""PRIMARY analysis (65 eligible participants, INCLUDING sub-073): one-way ANOVA of participant-level D on parental education.
Same locked code and methods as the sensitivity analysis (sensitivity_excl_sub073_v7); only the participant set differs.

Read-only with respect to all previous outputs. Writes only to ~/ds006018_inspection/sensitivity_excl_sub073_v7/.
Locked methodology (METHODOLOGY_LOCK_v3, sections 5-11) is used unchanged:
  D = 10 * log10(mean incongruent calibrated theta power / mean congruent calibrated theta power),
  primary window 200-400 ms, Fz+FC1+FC2, Strategy C, linear means per participant, no covariates.
  Recomputed here from each participant's kept trials (theta_primary_cal_uV2_200_400) and cross-checked against results_<sub>.csv.
Participant set: the 65 eligible participants (final_participant_summary_v6) minus sub-073 = 64.
Pre-specified diagnostics: Welch ANOVA reported if the largest/smallest group size ratio > 2 or Levene p < 0.05.
"""
import hashlib
import json
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

H = Path(os.environ.get("DS006018_INSPECTION_ROOT", Path.cwd()))
# --- Configurable paths (override via environment variables; defaults work from the repo root) ---
DS = Path(os.environ.get("DS006018_DATA_DIR", "ds006018-download"))
OUT = H / "primary_analysis_65_v7"
OUT.mkdir(parents=True, exist_ok=True)
NAMES = ["participant_D_excl_sub073.csv", "group_summary_excl_sub073.csv", "anova_excl_sub073.json",
         "verification_checks_excl_sub073.csv", "run_log_excl_sub073.txt"]
for n in NAMES:
    if (OUT / n).exists():
        sys.exit(f"refusing to overwrite {OUT / n}")

LOG, CHECKS = [], []


def say(m=""):
    print(m, flush=True)
    LOG.append(str(m))


def check(name, expected, observed, ok):
    CHECKS.append({"check": name, "expected": str(expected), "observed": str(observed), "pass": bool(ok)})
    say(f"[{'PASS' if ok else 'FAIL'}] {name}: expected {expected}; observed {observed}")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


EXCLUDE = "sub-073"
CATS = ["High school or less", "Some college or associate degree", "Bachelor's degree or higher"]
MAP = {"High School or Less": CATS[0], "Some College or Associate Degree": CATS[1],
       "Bachelor's Degree or Higher": CATS[2]}

# ---------------------------------------------------------------- participant set
summ = json.load(open(H / "final_participant_summary_v6" / "final_summary_v6.json"))
status = pd.read_csv(H / "participant_status_v6" / "participant_status_v6.csv")
eligible65 = summ["eligible_ids"]
check("primary eligible set has 65 participants", 65, len(eligible65), len(eligible65) == 65)
check("sub-073 is in the primary (65) set", "present", "present" if EXCLUDE in eligible65 else "absent",
      EXCLUDE in eligible65)
analysis = list(eligible65)
removed = sorted(set(eligible65) - set(analysis))
check("primary set has 65 participants", 65, len(analysis), len(analysis) == 65)
check("no participant removed from the eligible set", "[]", str(removed), removed == [])
nonelig = set(summ["not_eligible"] + summ["excluded_confirmed"] + summ["held_out"])
check("no not-eligible, excluded or held participant included", "none",
      str(sorted(set(analysis) & nonelig)), not (set(analysis) & nonelig))

# ---------------------------------------------------------------- education (labels as in participants.tsv)
p = pd.read_csv(DS / "participants.tsv", sep="\t", dtype=str)
p = p[["participant_id", "Highest_Adult_Edu_Grouped"]].rename(
    columns={"participant_id": "sub", "Highest_Adult_Edu_Grouped": "label"})
p["category"] = p["label"].map(MAP)
edu = dict(zip(p["sub"], p["category"]))
check("all analysed participants have a mapped education category", "65 mapped",
      f"{sum(isinstance(edu.get(s), str) for s in analysis)} mapped",
      all(isinstance(edu.get(s), str) for s in analysis))

# ---------------------------------------------------------------- D per participant from kept trials
rows = []
sts = status.set_index("sub")
for sub in analysis:
    src = "v6" if str(sts.loc[sub, "run_source"]).startswith("v6") else "v5"
    run = H / ("pipeline_v6" if src == "v6" else "pipeline_v5") / "runs" / sub
    tt = pd.read_csv(run / f"trial_table_{sub}.csv")
    kept = tt[tt["reason_primary"] == "kept"]
    kc = kept[kept["condition"] == "congruent"]["theta_primary_cal_uV2_200_400"].astype(float)
    ki = kept[kept["condition"] == "incongruent"]["theta_primary_cal_uV2_200_400"].astype(float)
    mc, mi = kc.mean(), ki.mean()
    D = 10.0 * np.log10(mi / mc)
    res = pd.read_csv(run / f"results_{sub}.csv")
    D_res = float(res.loc[res["key"] == "PRIMARY", "D"].iloc[0])
    cnt_ok = (len(kc) == int(sts.loc[sub, "primary_cong"])) and (len(ki) == int(sts.loc[sub, "primary_inc"]))
    rows.append({"sub": sub, "run_source": src, "education_category": edu.get(sub),
                 "in_primary_set": True,
                 "n_congruent_kept": len(kc), "n_incongruent_kept": len(ki),
                 "mean_cong_calibrated_uV2": mc, "mean_inc_calibrated_uV2": mi,
                 "D_dB_recomputed": D, "D_dB_results_file": D_res,
                 "abs_diff_D": abs(D - D_res), "counts_match_status": cnt_ok})
pdf = pd.DataFrame(rows)
pdf.to_csv(OUT / "participant_D_excl_sub073.csv", index=False)
sens = pdf[pdf["in_primary_set"]].copy()
check("kept trial counts equal participant-status primary counts (all 65)", "65/65",
      f"{int(sens.counts_match_status.sum())}/65", bool(sens.counts_match_status.all()))
check("recomputed D equals results-file D within 0.0015 dB (all 65)", "max |diff| < 0.0015",
      f"max {sens.abs_diff_D.max():.5f}", bool((sens.abs_diff_D < 0.0015).all()))
check("all D values finite", "65 finite", f"{int(np.isfinite(sens.D_dB_recomputed).sum())} finite",
      bool(np.isfinite(sens.D_dB_recomputed).all()))

# ---------------------------------------------------------------- group descriptives (planned)
groups = {c: sens.loc[sens.education_category == c, "D_dB_recomputed"].values for c in CATS}
ns = {c: len(v) for c, v in groups.items()}
say(f"Group sizes (65): {ns}")
check("group sizes sum to 65", 65, sum(ns.values()), sum(ns.values()) == 65)
desc = []
for c in CATS:
    x = groups[c]
    n = len(x)
    m = x.mean()
    sd = x.std(ddof=1)
    tcrit = stats.t.ppf(0.975, n - 1)
    sub_c = sens[sens.education_category == c]
    desc.append({"education_category": c, "n": n, "mean_D_dB": m, "sd_D_dB": sd,
                 "ci95_low_dB": m - tcrit * sd / np.sqrt(n), "ci95_high_dB": m + tcrit * sd / np.sqrt(n),
                 "descriptive_mean_congruent_uV2": sub_c["mean_cong_calibrated_uV2"].mean(),
                 "descriptive_mean_incongruent_uV2": sub_c["mean_inc_calibrated_uV2"].mean()})
gdf = pd.DataFrame(desc)
gdf.to_csv(OUT / "group_summary_excl_sub073.csv", index=False)
say(gdf.to_string(index=False))

# ---------------------------------------------------------------- one-way ANOVA (planned primary test, on 64)
allv = np.concatenate([groups[c] for c in CATS])
N = len(allv)
k = len(CATS)
grand = allv.mean()
ssb = sum(len(groups[c]) * (groups[c].mean() - grand) ** 2 for c in CATS)
ssw = sum(((groups[c] - groups[c].mean()) ** 2).sum() for c in CATS)
sst = ssb + ssw
df1, df2 = k - 1, N - k
msb, msw = ssb / df1, ssw / df2
F, pval = stats.f_oneway(*[groups[c] for c in CATS])
eta2 = ssb / sst
omega2 = (ssb - df1 * msw) / (sst + msw)


def ncf_ci(F_obs, d1, d2, n_tot, alpha=0.05):
    def lam_for(target):
        f = lambda lam: stats.ncf.cdf(F_obs, d1, d2, lam) - target
        if f(0.0) < 0:
            return 0.0
        hi = 1.0
        while f(hi) > 0 and hi < 1e6:
            hi *= 2
        return brentq(f, 0.0, hi)
    lo_l = lam_for(1 - alpha / 2)
    hi_l = lam_for(alpha / 2)
    return lo_l / (lo_l + n_tot), hi_l / (hi_l + n_tot)


eta_lo, eta_hi = ncf_ci(F, df1, df2, N)
say(f"One-way ANOVA (65): F({df1}, {df2}) = {F:.3f}, p = {pval:.4f}; eta2 = {eta2:.4f} "
    f"(95% CI {eta_lo:.4f} to {eta_hi:.4f}); omega2 = {omega2:.4f}")
check("ANOVA sums of squares partition", "SST = SSB + SSW", f"{sst:.6f} = {ssb + ssw:.6f}",
      abs(sst - (ssb + ssw)) < 1e-9)

# ---------------------------------------------------------------- pre-specified diagnostics
size_ratio = max(ns.values()) / min(ns.values())
lev_stat, lev_p = stats.levene(*[groups[c] for c in CATS], center="mean")
trig_ratio = size_ratio > 2
trig_lev = lev_p < 0.05
say(f"Diagnostics: size ratio {size_ratio:.2f} (trigger if > 2: {trig_ratio}); Levene (mean-centred) "
    f"W = {lev_stat:.3f}, p = {lev_p:.4f} (trigger if < 0.05: {trig_lev})")
welch = None
if trig_ratio or trig_lev:
    w = {c: len(groups[c]) / groups[c].var(ddof=1) for c in CATS}
    W = sum(w.values())
    xw = sum(w[c] * groups[c].mean() for c in CATS) / W
    A = sum(w[c] * (groups[c].mean() - xw) ** 2 for c in CATS) / (k - 1)
    tmp = sum((1 - w[c] / W) ** 2 / (len(groups[c]) - 1) for c in CATS)
    B = 2 * (k - 2) / (k ** 2 - 1) * tmp
    Fw = A / (1 + B)
    df2w = (k ** 2 - 1) / (3 * tmp)
    pw = stats.f.sf(Fw, df1, df2w)
    welch = {"F": float(Fw), "df1": df1, "df2": float(df2w), "p": float(pw)}
    say(f"Welch ANOVA (reported because a pre-specified trigger fired): F({df1}, {df2w:.2f}) = {Fw:.3f}, p = {pw:.4f}")
else:
    say("Welch ANOVA: not triggered (neither pre-specified diagnostic fired); not reported")

result = {"analysis": "primary analysis, 65 eligible participants including sub-073", "n_participants": int(N),
          "n_per_group": {c: int(v) for c, v in ns.items()},
          "anova": {"F": float(F), "df_between": df1, "df_within": df2, "p": float(pval),
                    "SS_between": float(ssb), "SS_within": float(ssw), "eta2": float(eta2),
                    "eta2_ci95": [float(eta_lo), float(eta_hi)], "omega2": float(omega2),
                    "eta2_ci_method": "noncentral F inversion (Smithson)"},
          "diagnostics": {"size_ratio": float(size_ratio), "size_ratio_trigger": bool(trig_ratio),
                          "levene_mean_centred_W": float(lev_stat), "levene_p": float(lev_p),
                          "levene_trigger": bool(trig_lev)},
          "welch_reported": welch is not None, "welch": welch,
          "missing_education_in_primary_set": 0,
          "removed_from_eligible_set": removed, "sub073_included": "sub-073" in analysis,
          "inputs_sha256": {
              "final_summary_v6.json": sha(H / "final_participant_summary_v6" / "final_summary_v6.json"),
              "participant_status_v6.csv": sha(H / "participant_status_v6" / "participant_status_v6.csv"),
              "participants.tsv": sha(DS / "participants.tsv")}}
json.dump(result, open(OUT / "anova_excl_sub073.json", "w"), indent=2)
pd.DataFrame(CHECKS).to_csv(OUT / "verification_checks_excl_sub073.csv", index=False)
say(f"\nChecks: {sum(c['pass'] for c in CHECKS)} passed, {sum(not c['pass'] for c in CHECKS)} failed")
(OUT / "run_log_excl_sub073.txt").write_text("\n".join(LOG) + "\n")
print("written to", OUT)
