#!/usr/bin/env python3
"""
Sensitivity of the regime-map verdict to the AR coefficient vector.

The main study fixes phi=(a,b,-ab)=(0.5,0.4,-0.2). A natural Q1-Q2 referee objection is that the
regime map could be an artifact of that single design point. This script re-runs the two HEADLINE
verdicts -- (i) the clean-asymmetric PMM3 win and (ii) the additive-outlier BIP win -- across a panel
of separable coefficient vectors spanning weak/strong AR, anisotropy, and a sign flip, at n=64,
R=200, same seed and same estimator code as run_pilot_A4 (imported verbatim). A compact set of
estimators is used (enough to adjudicate the two verdicts), not the full apparatus.

Run:  python scripts/run_sensitivity_phi.py   ->   results/sensitivity_phi_results.json (+ .csv)
"""
import sys, os, json, time, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.signal import lfilter
import run_pilot_A4 as A4

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

N = 64
R = 200
# separable (a,b): phi = (a, b, -a*b). Spans the (0,1)^2 stable region + a sign flip.
ABS = [(0.5, 0.4), (0.7, 0.6), (0.3, 0.2), (0.8, 0.3), (0.6, -0.5)]
FAMS = ["gaussian", "skewnormal_a8", "gamma_k2", "student_df3", "stable_a1.5"]
SCEN = [("clean", 0.0), ("AO10", 0.10)]
# compact estimator set sufficient to adjudicate the two verdicts
ESTS = ["OLS", "Huber", "GM", "PMM3", "PMM3_GM", "CFPMM", "BIP"]
PMM_WIN = ["PMM3", "PMM3_GM"]              # claimant for the clean-asymmetric verdict
ROBUST = ["Huber", "GM", "BIP"]            # baseline set the PMM win must beat (clean) / BIP wins (AO)


def simulate_ab(n, gen, a, b, burn=15):
    """Separable AR-2D simulator with arbitrary (a,b) -- generalizes A4.simulate (which fixes A,Bp)."""
    Nn = n + burn
    eps = gen((Nn, Nn))
    X = lfilter([1.0], [1.0, -a], eps, axis=0)
    X = lfilter([1.0], [1.0, -b], X, axis=1)
    return X[burn:, burn:]


def main():
    A4.rng = np.random.default_rng(A4.SEED)
    fams = A4.families()
    out = {"seed": A4.SEED, "R": R, "n": N, "ab_grid": ABS, "estimators": ESTS, "cells": []}
    rows = []
    t0 = time.time()
    for (a, b) in ABS:
        phi = np.array([a, b, -a * b])
        for fn in FAMS:
            gen = fams[fn]
            for scen, p in SCEN:
                acc = {e: [] for e in ESTS}
                for _ in range(R):
                    X = simulate_ab(N, gen, a, b)
                    Xo = X if p == 0 else A4.add_AO(X, p)
                    Z, y = A4.design(Xo)
                    for e in ESTS:
                        try:
                            if e == "BIP":
                                bb = A4.bip_ar2d(Xo)
                            elif e == "OLS":
                                bb = A4.ols(Z, y)
                            elif e == "Huber":
                                bb = A4.irls(Z, y, "huber")
                            elif e == "GM":
                                bb = A4.gm(Z, y)
                            elif e == "PMM3":
                                bb = A4.pmm(Z, y, 3)
                            elif e == "PMM3_GM":
                                bb = A4.pmm(Z, y, 3, wlev=A4._lev_weights(Z))
                            elif e == "CFPMM":
                                bb = A4.cfpmm(Z, y)
                            ok = np.all(np.isfinite(bb)) and np.max(np.abs(bb)) < 5.0
                            acc[e].append(bb if ok else np.full(3, np.nan))
                        except Exception:
                            acc[e].append(np.full(3, np.nan))
                mse = {}
                for e, arr in acc.items():
                    arr = np.asarray(arr); ok = np.all(np.isfinite(arr), 1); aa = arr[ok]
                    mse[e] = float(((aa - phi) ** 2).sum(1).mean()) if len(aa) else None
                # verdict adjudication
                best_pmm = min((e for e in PMM_WIN if mse[e]), key=lambda e: mse[e], default=None)
                best_rob = min((e for e in ROBUST if mse[e]), key=lambda e: mse[e], default=None)
                c3 = fams_c3.get(fn)
                if scen == "clean":
                    verdict = ("PMM_wins" if best_pmm and best_rob and mse[best_pmm] < mse[best_rob]
                               else "robust_wins")
                else:
                    verdict = ("BIP_wins" if mse.get("BIP") and mse["BIP"] == min(
                        v for v in mse.values() if v) else "other_wins")
                cell = {"a": a, "b": b, "family": fn, "scen": scen, "mse": mse,
                        "best_pmm": best_pmm, "best_robust": best_rob, "verdict": verdict}
                out["cells"].append(cell)
                rows.append([a, b, fn, scen] + [mse[e] for e in ESTS] + [verdict])
                print(f"a={a:+.1f} b={b:+.1f} {fn:14s} {scen:5s}  "
                      + "  ".join(f"{e}={mse[e]:.4f}" if mse[e] else f"{e}=nan" for e in ESTS)
                      + f"   -> {verdict}", flush=True)
    out["elapsed_sec"] = round(time.time() - t0, 1)
    json.dump(out, open(os.path.join(RESULTS_DIR, "sensitivity_phi_results.json"), "w"), indent=2)
    with open(os.path.join(RESULTS_DIR, "sensitivity_phi_table.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["a", "b", "family", "scen"] + ESTS + ["verdict"]); w.writerows(rows)
    print(f"\nelapsed {out['elapsed_sec']}s -> results/sensitivity_phi_results.json (+ .csv)")


# innovation skewness lookup (for reporting)
fams_c3 = {"gaussian": 0.0, "skewnormal_a8": 0.94, "gamma_k2": 1.41, "student_df3": 0.0, "stable_a1.5": None}

if __name__ == "__main__":
    main()
