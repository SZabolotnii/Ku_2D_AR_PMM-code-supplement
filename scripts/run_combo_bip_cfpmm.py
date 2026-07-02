#!/usr/bin/env python3
"""
Combination experiment: BIP-cleaning -> CF-PMM fit, vs the BIP (BIP+Huber) baseline.

The paper's joint-regime claim (Section 5.4, decision rule iv, abstract) is that on innovations
that are BOTH skewed AND additive-outlier-contaminated, a two-stage pipeline -- bounded-innovation
cleaning followed by a moment-free CF-PMM fit -- improves on BIP (which refits with Huber on the
cleaned field). The main A4 harness (run_pilot_A4.py) does NOT contain this combination estimator,
so this focused script computes it for real, paired against BIP on the SAME simulated fields, at the
paper's main sample size n=64, R=200, same seed and same DGP as A4 (estimator code imported verbatim
from run_pilot_A4). Output backs every number in Section 5.4.

Run:  python scripts/run_combo_bip_cfpmm.py   ->   results/combo_bip_cfpmm_results.json (+ .csv)
"""
import sys, os, json, time, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import run_pilot_A4 as A4

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

N = 64
R = 200
# Asymmetric families (the "skewed" half of the joint regime) + a symmetric control.
FAMS = ["gaussian", "skewnormal_a4", "skewnormal_a8", "gamma_k2", "gamma_k4", "twopiece_g2"]
SCEN = [("clean", 0.0), ("AO5", 0.05), ("AO10", 0.10)]


def bip_clean_field(X, it=4):
    """BIP separable cleaning with ESTIMATED coefficients -- identical logic to A4.bip_ar2d but
    returns the cleaned field instead of the Huber refit (so a different final estimator can be
    plugged in). Coefficients a=phi[0], b=phi[1] of the separable model are re-estimated each pass."""
    b = A4.irls(*A4.design(X), "huber")
    Xc = X
    for _ in range(it):
        a_hat = float(np.clip(b[0], -0.98, 0.98))
        b_hat = float(np.clip(b[1], -0.98, 0.98))
        Xc = A4._bip_clean_axis(X, a_hat, axis=0)
        Xc = A4._bip_clean_axis(Xc, b_hat, axis=1)
        bn = A4.irls(*A4.design(Xc), "huber")
        if not np.all(np.isfinite(bn)) or np.max(np.abs(bn - b)) < 1e-6:
            b = bn if np.all(np.isfinite(bn)) else b
            break
        b = bn
    return Xc


def bip_huber(X):
    """BIP baseline (== the 'BIP' column of Table 1): cleaning + Huber refit."""
    return A4.bip_ar2d(X)


def bip_cfpmm(X):
    """Combination: BIP cleaning, then a CF-PMM (moment-free) fit on the cleaned design."""
    Xc = bip_clean_field(X)
    Z, y = A4.design(Xc)
    return A4.cfpmm(Z, y)


def cfpmm_only(X):
    """CF-PMM with no cleaning (context: how much the cleaning step contributes)."""
    Z, y = A4.design(X)
    return A4.cfpmm(Z, y)


def main():
    A4.rng = np.random.default_rng(A4.SEED)            # reset stream for reproducibility
    fams = A4.families()
    phi = A4.PHI_TRUE
    out = {"seed": A4.SEED, "R": R, "n": N, "phi_true": phi.tolist(), "fam": {}}
    estimators = {"BIP_Huber": bip_huber, "BIP_CFPMM": bip_cfpmm, "CFPMM_only": cfpmm_only}
    rows = []
    t0 = time.time()
    for fn in FAMS:
        gen = fams[fn]
        c3, c4 = A4.innov_moments(gen)
        out["fam"][fn] = {"c3": c3, "c4": c4, "scen": {}}
        for scen, p in SCEN:
            acc = {e: [] for e in estimators}
            for _ in range(R):
                X = A4.simulate(N, gen)
                Xo = X if p == 0 else A4.add_AO(X, p)
                for e, fnx in estimators.items():
                    try:
                        b = fnx(Xo)
                        ok = np.all(np.isfinite(b)) and np.max(np.abs(b)) < 5.0
                        acc[e].append(b if ok else np.full(3, np.nan))
                    except Exception:
                        acc[e].append(np.full(3, np.nan))
            cell = {}
            mse_vec = {}
            for e, arr in acc.items():
                arr = np.asarray(arr)
                ok = np.all(np.isfinite(arr), 1)
                a = arr[ok]
                if len(a) == 0:
                    cell[e] = {"mse": None, "n_ok": 0}
                    mse_vec[e] = np.array([])
                    continue
                m = ((a - phi) ** 2).sum(1)
                cell[e] = {"mse": float(m.mean()), "n_ok": int(ok.sum())}
                mse_vec[e] = m
            # paired bootstrap: BIP_CFPMM better than BIP_Huber? (per-rep SE difference, >0 => combo wins)
            vh, vc = mse_vec["BIP_Huber"], mse_vec["BIP_CFPMM"]
            if len(vh) and len(vc):
                L = min(len(vh), len(vc))
                diff = vh[:L] - vc[:L]                  # >0 => combo (BIP_CFPMM) better
                bsd = np.array([A4.rng.choice(diff, L, replace=True).mean() for _ in range(2000)])
                cell["combo_vs_bip"] = {
                    "ratio_combo_over_bip": cell["BIP_CFPMM"]["mse"] / cell["BIP_Huber"]["mse"]
                    if cell["BIP_Huber"]["mse"] else None,
                    "mean_diff": float(diff.mean()),
                    "boot_ci": [float(np.percentile(bsd, 2.5)), float(np.percentile(bsd, 97.5))],
                    "combo_strictly_better": bool(np.percentile(bsd, 2.5) > 0),
                    "bip_strictly_better": bool(np.percentile(bsd, 97.5) < 0)}
            out["fam"][fn]["scen"][scen] = cell
            cv = cell.get("combo_vs_bip", {})
            rows.append([fn, c3, c4, scen,
                         cell["BIP_Huber"]["mse"], cell["BIP_CFPMM"]["mse"], cell["CFPMM_only"]["mse"],
                         cv.get("ratio_combo_over_bip"), cv.get("combo_strictly_better"),
                         cv.get("bip_strictly_better")])
            print(f"{fn:16s} {scen:5s}  BIP+Huber={cell['BIP_Huber']['mse']:.4f}  "
                  f"BIP+CFPMM={cell['BIP_CFPMM']['mse']:.4f}  CFPMM={cell['CFPMM_only']['mse']:.4f}  "
                  f"combo_win={cv.get('combo_strictly_better')}", flush=True)
    out["elapsed_sec"] = round(time.time() - t0, 1)
    json.dump(out, open(os.path.join(RESULTS_DIR, "combo_bip_cfpmm_results.json"), "w"), indent=2)
    with open(os.path.join(RESULTS_DIR, "combo_bip_cfpmm_table.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["family", "c3", "c4", "scen", "BIP_Huber", "BIP_CFPMM", "CFPMM_only",
                    "ratio_combo_over_bip", "combo_strict_win", "bip_strict_win"])
        w.writerows(rows)
    print(f"\nelapsed {out['elapsed_sec']}s -> results/combo_bip_cfpmm_results.json (+ .csv)")


if __name__ == "__main__":
    main()
