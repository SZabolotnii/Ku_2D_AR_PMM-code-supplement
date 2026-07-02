#!/usr/bin/env python3
"""
Pilot A4 — UNIFIED submission-grade run.

Closes the coverage gap that blocked Pilot A from being paper-ready: no single previous run
covered the whole final estimator apparatus and the full innovation taxonomy and a sample-size
sweep. A3 had a broader exploratory estimator set but only 6 families x {clean,AO10} at n=64;
v1 had 14 families but only 6 estimators. A4-public = {10 estimators} x {full 16-family taxonomy} x {clean,AO5,AO10} x
{n=32,64,128}, R=200, with the bootstrap strict-win test (best-PMM-family vs best-symmetric-psi)
and a per-cell divergence audit (n_ok). This is the evidence base for the regime-map tables.

Estimator math is COPIED VERBATIM from run_pilot_A3.py (the canonical apparatus) so A4 reproduces
A3 within Monte-Carlo error on the overlapping cells (regression anchor). Two performance changes,
both distribution-preserving:
  * simulate(): the field is SEPARABLE, (1-aB1)(1-bB2)X = eps, so X = AR(1)_a down columns then
    AR(1)_b along rows. Implemented with scipy.signal.lfilter (vectorized) instead of the O(N^2)
    Python double loop. Mathematically identical to the A3 recursion.
  * symmetric alpha-stable via the exact Chambers-Mallows-Stuck (CMS) generator (vectorized, fast),
    replacing scipy's slow levy_stable.rvs. Same distribution (symmetric, beta=0, unit scale).
  * CF-PMM objective subsamples residuals to <=4000 points for large n (ECF on a subsample is a
    consistent estimator; bounds Powell cost). Disabled when n_design <= 4000.

Run:  python run_pilot_A4.py            # full run -> pilot_A4_results.json + pilot_A4_table.csv
      python run_pilot_A4.py --smoke    # 1 family, R=3, n=64 timing probe
"""
import json, time, traceback, sys, csv, os
import numpy as np
from numpy.linalg import solve, lstsq, inv
from scipy import stats, optimize
from scipy.signal import lfilter

SEED = 20260626
rng = np.random.default_rng(SEED)
A, Bp = 0.5, 0.4
PHI_TRUE = np.array([A, Bp, -A * Bp])                  # [p10, p01, p11], p11 = -a*b (separable)
RIDGE = 1e-8
CF_MAXPTS = 4000
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")


def _std(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / x.std()


# ----------------- innovation families (full taxonomy) -----------------
def _cms_symmetric_stable(alpha, shape):
    """Exact symmetric (beta=0) alpha-stable via Chambers-Mallows-Stuck; unit scale."""
    n = int(np.prod(shape))
    U = (rng.random(n) - 0.5) * np.pi                 # Uniform(-pi/2, pi/2)
    W = -np.log(rng.random(n))                         # Exp(1)
    if abs(alpha - 1.0) < 1e-12:
        X = np.tan(U)
    else:
        X = (np.sin(alpha * U) / np.cos(U) ** (1.0 / alpha)
             * (np.cos(U - alpha * U) / W) ** ((1.0 - alpha) / alpha))
    return X.reshape(shape)


def families():
    f = {}
    # symmetric light / reference
    f["gaussian"]       = lambda sh: rng.standard_normal(sh)
    f["laplace"]        = lambda sh: rng.laplace(0, 1 / np.sqrt(2), sh)        # anchor (LAD MLE)
    # asymmetric (main bet)
    f["skewnormal_a4"]  = lambda sh: _std(stats.skewnorm.rvs(4.0, size=sh, random_state=rng))
    f["skewnormal_a8"]  = lambda sh: _std(stats.skewnorm.rvs(8.0, size=sh, random_state=rng))
    f["gamma_k2"]       = lambda sh: _std(rng.gamma(2.0, 1.0, sh))            # skew ~1.41
    f["gamma_k4"]       = lambda sh: _std(rng.gamma(4.0, 1.0, sh))            # skew ~1.0

    def two_piece(gamma):
        def g(sh):
            n = int(np.prod(sh)); z = np.abs(rng.standard_normal(n))
            right = rng.random(n) < gamma / (1 + gamma)
            return _std(np.where(right, z * gamma, -z)).reshape(sh)
        return g
    f["twopiece_g2"]    = two_piece(2.0)
    # symmetric heavy
    def student(df):
        return lambda sh: rng.standard_t(df, sh) / np.sqrt(df / (df - 2.0))
    f["student_df3"]    = student(3.0)
    f["student_df5"]    = student(5.0)
    f["student_df8"]    = student(8.0)

    def contam(eps, k):
        def g(sh):
            n = int(np.prod(sh)); big = rng.random(n) < eps
            return _std(rng.standard_normal(n) * np.where(big, k, 1.0)).reshape(sh)
        return g
    f["contam_10pct_3x"] = contam(0.10, 3.0)
    f["gengauss_b1.2"]  = lambda sh: _std(stats.gennorm.rvs(1.2, size=sh, random_state=rng))
    f["gengauss_b1.5"]  = lambda sh: _std(stats.gennorm.rvs(1.5, size=sh, random_state=rng))
    # alpha-stable (moments break -> motivates CF-PMM); unit scale, symmetric
    f["stable_a1.8"]    = lambda sh: _cms_symmetric_stable(1.8, sh)
    f["stable_a1.5"]    = lambda sh: _cms_symmetric_stable(1.5, sh)
    f["stable_a1.2"]    = lambda sh: _cms_symmetric_stable(1.2, sh)
    return f


def innov_moments(gen, n=200000):
    try:
        x = gen((n,)); x = x[np.isfinite(x)]; s = x.std()
        if s == 0 or not np.isfinite(s):
            return None, None
        xc = (x - x.mean()) / s
        return float(np.mean(xc ** 3)), float(np.mean(xc ** 4) - 3.0)
    except Exception:
        return None, None


# ----------------- vectorized separable AR-2D -----------------
def simulate(n, gen, burn=15):
    N = n + burn
    eps = gen((N, N))
    X = lfilter([1.0], [1.0, -A], eps, axis=0)        # AR(1) coef a down columns
    X = lfilter([1.0], [1.0, -Bp], X, axis=1)         # AR(1) coef b along rows
    return X[burn:, burn:]


def add_AO(X, p, mag=8.0):
    Xc = X.copy(); s = X.std(); m = rng.random(X.shape) < p
    Xc[m] += rng.choice([-1.0, 1.0], int(m.sum())) * mag * s
    return Xc


def design(X):
    n = X.shape[0]
    Z = np.stack([X[0:n-1, 1:n].ravel(),              # X[i-1, j]
                  X[1:n, 0:n-1].ravel(),              # X[i,   j-1]
                  X[0:n-1, 0:n-1].ravel()], axis=1)   # X[i-1, j-1]
    y = X[1:n, 1:n].ravel()
    return Z, y


# ----------------- estimators (VERBATIM from run_pilot_A3.py) -----------------
def ols(Z, y):
    b, *_ = lstsq(Z, y, rcond=None); return b


def irls(Z, y, kind="huber", c=1.345, it=60, tol=1e-9):
    b = ols(Z, y)
    for _ in range(it):
        r = y - Z @ b; s = np.median(np.abs(r - np.median(r))) / 0.6745 + 1e-12; u = r / s
        w = np.where(np.abs(u) <= c, 1.0, c / np.maximum(np.abs(u), 1e-12)) if kind == "huber" \
            else 1.0 / np.maximum(np.abs(r), 1e-6)
        ZtW = Z.T * w; bn = solve(ZtW @ Z, ZtW @ y)
        if np.max(np.abs(bn - b)) < tol: return bn
        b = bn
    return b


def _lev_weights(Z):
    med = np.median(Z, 0); mad = np.median(np.abs(Z - med), 0) / 0.6745 + 1e-12
    d = np.sqrt(np.sum(((Z - med) / mad) ** 2, 1))
    return np.minimum(1.0, np.sqrt(stats.chi2.ppf(0.95, Z.shape[1])) / np.maximum(d, 1e-9))


def gm(Z, y, c=1.345, it=60, tol=1e-9):
    wl = _lev_weights(Z); b = ols(Z, y)
    for _ in range(it):
        r = y - Z @ b; s = np.median(np.abs(r - np.median(r))) / 0.6745 + 1e-12; u = r / s
        wr = np.where(np.abs(u) <= c, 1.0, c / np.maximum(np.abs(u), 1e-12))
        w = wl * wr; ZtW = Z.T * w; bn = solve(ZtW @ Z, ZtW @ y)
        if np.max(np.abs(bn - b)) < tol: return bn
        b = bn
    return b


def _pmm_coeffs(r, S):
    rc = r - r.mean(); m = [1.0, 0.0]
    for k in range(2, 2 * S + 1): m.append(np.mean(rc ** k))
    F = np.array([[m[a + bb] - m[a] * m[bb] for bb in range(1, S + 1)] for a in range(1, S + 1)])
    return solve(F, np.array([a * m[a - 1] for a in range(1, S + 1)])), m, F


def pmm(Z, y, S=3, it=40, tol=1e-9, wlev=None):
    b = ols(Z, y)
    for _ in range(it):
        r = y - Z @ b
        try: k, m, _ = _pmm_coeffs(r, S)
        except np.linalg.LinAlgError: break
        rc = r - r.mean(); g = np.zeros_like(r); gp = np.zeros_like(r)
        for i in range(1, S + 1):
            g += k[i - 1] * (rc ** i - m[i]); gp += k[i - 1] * i * (rc ** (i - 1))
        if wlev is not None: g = g * wlev; gp = gp * wlev
        U = Z.T @ g; J = (Z.T * gp) @ Z
        try: step = solve(J, U)
        except np.linalg.LinAlgError: break
        bn = b + step
        if not np.all(np.isfinite(bn)): break
        if np.max(np.abs(bn - b)) < tol: return bn
        b = bn
    return b


def patp_powers(alpha, S=3):
    ps = []
    for i in range(1, S + 1):
        Ac = 1.0 / i; Bc = 4 - i - 3.0 / i; Cc = 2 * i - 4 + 2.0 / i
        ps.append(Ac + Bc * alpha + Cc * alpha ** 2)
    return np.array(ps)                                # p_1 == 1 for all alpha (linear anchor)


def _patp_terms(u, p):
    au = np.maximum(np.abs(u), 1e-3); su = np.sign(u)
    Psi  = np.stack([su * au ** p[i]         for i in range(len(p))], axis=1)
    Psip = np.stack([p[i] * au ** (p[i] - 1.0) for i in range(len(p))], axis=1)
    return Psi, Psip


def patp_fit(Z, y, alpha, S=3, it=40, tol=1e-9, wlev=None):
    p = patp_powers(alpha, S); b = ols(Z, y)
    r = y - Z @ b; s = np.median(np.abs(r - np.median(r))) / 0.6745 + 1e-9
    gc = None; gp = None
    for _ in range(it):
        r = y - Z @ b; u = r / s
        Psi, Psip = _patp_terms(u, p); mpsi = Psi.mean(0)
        Fm = (Psi.T @ Psi) / len(u) - np.outer(mpsi, mpsi) + RIDGE * np.eye(S)
        v = Psip.mean(0)
        try: k = solve(Fm, v)
        except np.linalg.LinAlgError: break
        gc = (Psi - mpsi) @ k; gp = (Psip @ k) / s
        ww = wlev if wlev is not None else 1.0
        gcw = gc * ww; gpw = gp * ww
        U = Z.T @ gcw; J = (Z.T * gpw) @ Z
        try: step = solve(J + RIDGE * np.eye(Z.shape[1]), U)
        except np.linalg.LinAlgError: break
        bn = b + step
        if not np.all(np.isfinite(bn)): break
        conv = np.max(np.abs(bn - b)) < tol
        b = bn; s = np.median(np.abs((y - Z @ b) - np.median(y - Z @ b))) / 0.6745 + 1e-9
        if conv: break
    av = np.inf
    sane = np.all(np.isfinite(b)) and np.max(np.abs(b)) < 5.0
    if gc is not None and gp is not None and sane:
        ww = wlev if wlev is not None else np.ones_like(gc)
        gcw = gc * ww; gpw = gp * ww
        def _wins(x):
            c = np.quantile(np.abs(x), 0.98) + 1e-12; return np.clip(x, -c, c)
        gcw, gpw = _wins(gcw), _wins(gpw)
        Ab = (Z.T * gpw) @ Z + RIDGE * np.eye(Z.shape[1]); Bb = (Z.T * (gcw ** 2)) @ Z
        try:
            Ai = inv(Ab); av = float(np.trace(Ai @ Bb @ Ai.T))
        except np.linalg.LinAlgError:
            av = np.inf
        if not np.isfinite(av) or av <= 0: av = np.inf
    return b, av


def patp_frac(Z, y): return patp_fit(Z, y, 0.0)[0]


def _bip_clean_axis(M, coef, axis, k=2.5):
    """Separable bounded-innovation-propagation cleaning along one axis.
    For the separable field (1-aB1)(1-bB2)X=eps, BIP cleaning factorizes into two 1-D passes:
    stepping along the axis, an observation whose standardized one-step innovation exceeds k is
    replaced by its Huber-bounded value BEFORE it propagates into later predictions (Muler-Yohai
    BIP logic, ported to the 2-D NSHP recursion). Vectorized across the orthogonal axis."""
    Xc = np.moveaxis(M.copy(), axis, 0)               # work along leading axis
    raw = np.moveaxis(M, axis, 0)
    innov = raw[1:] - coef * raw[:-1]
    s = np.median(np.abs(innov - np.median(innov))) / 0.6745 + 1e-12
    for t in range(1, Xc.shape[0]):
        pred = coef * Xc[t-1]
        r = raw[t] - pred; u = r / s
        w = np.where(np.abs(u) <= k, 1.0, k / np.maximum(np.abs(u), 1e-12))
        Xc[t] = pred + r * w                          # bounded value used downstream
    return np.moveaxis(Xc, 0, axis)


def bip_ar2d(X, it=4):
    """BIP-AR-2D: alternate (i) separable bounded cleaning using the CURRENT coefficient estimate
    and (ii) Huber-M refit on the cleaned design, to convergence. Coefficients are ESTIMATED, not
    oracle: for the separable model p10=a, p01=b, p11=-ab, so the cleaning uses a=phi[0], b=phi[1]
    from the current fit. The published AO baseline (replaces the GM-cleaning proxy)."""
    b = irls(*design(X), "huber")                     # robust start on the raw field
    for _ in range(it):
        a_hat, b_hat = float(np.clip(b[0], -0.98, 0.98)), float(np.clip(b[1], -0.98, 0.98))
        Xc = _bip_clean_axis(X, a_hat, axis=0)
        Xc = _bip_clean_axis(Xc, b_hat, axis=1)
        bn = irls(*design(Xc), "huber")
        if not np.all(np.isfinite(bn)) or np.max(np.abs(bn - b)) < 1e-6:
            b = bn if np.all(np.isfinite(bn)) else b
            break
        b = bn
    return b


def cfpmm(Z, y):
    b0 = irls(Z, y, "huber")
    r0 = y - Z @ b0; s = np.median(np.abs(r0 - np.median(r0))) / 0.6745 + 1e-12
    u = np.geomspace(0.2 / s, 3.0 / s, 8)
    if len(y) > CF_MAXPTS:                              # ECF on a subsample (consistent; bounds cost)
        idx = rng.choice(len(y), CF_MAXPTS, replace=False); Zs, ys = Z[idx], y[idx]
    else:
        Zs, ys = Z, y
    def obj(phi):
        r = ys - Zs @ phi
        return float(np.sum([np.mean(1.0 - np.cos(uu * r)) for uu in u]))
    res = optimize.minimize(obj, b0, method="Powell",
                            options={"maxiter": 400, "xtol": 1e-5, "ftol": 1e-7})
    return res.x if np.all(np.isfinite(res.x)) else b0


EST = {"OLS": ols, "LAD": lambda Z, y: irls(Z, y, "lad"), "Huber": lambda Z, y: irls(Z, y, "huber"),
       "GM": gm,
       "PMM2": lambda Z, y: pmm(Z, y, 2), "PMM3": lambda Z, y: pmm(Z, y, 3),
       "PATPfrac": patp_frac,
       "PMM3_GM": lambda Z, y: pmm(Z, y, 3, wlev=_lev_weights(Z)),
       "CFPMM": cfpmm}
FIELD_EST = {"BIP": bip_ar2d}                         # estimators that need the 2-D field, not (Z,y)
COLS = list(EST.keys()) + list(FIELD_EST.keys())
SYMPSI = ["LAD", "Huber", "GM", "BIP"]                # robust baselines PMM must strictly beat
PMMFAM = ["PMM2", "PMM3", "PATPfrac", "PMM3_GM", "CFPMM"]
SIZES = [32, 64, 128]
SCEN = [("clean", 0.0), ("AO5", 0.05), ("AO10", 0.10)]


def cond_pmm3(Z, y):
    """Conditioning of the PMM3 moment matrix F at the OLS residuals (regularization diagnostic)."""
    try:
        _, _, F = _pmm_coeffs(y - Z @ ols(Z, y), 3)
        return float(np.linalg.cond(F))
    except Exception:
        return None


def run(R=200, sizes=SIZES, fam_filter=None):
    fams = families()
    if fam_filter: fams = {k: v for k, v in fams.items() if k in fam_filter}
    out = {"seed": SEED, "R": R, "sizes": sizes, "phi_true": PHI_TRUE.tolist(), "fam": {}}
    for fn, gen in fams.items():
        c3, c4 = innov_moments(gen)
        out["fam"][fn] = {"c3": c3, "c4": c4, "n": {}}
        for n in sizes:
            out["fam"][fn]["n"][n] = {}
            for scen, p in SCEN:
                acc = {e: [] for e in COLS}
                cond_acc = []
                for _ in range(R):
                    X = simulate(n, gen); Xo = X if p == 0 else add_AO(X, p); Z, y = design(Xo)
                    cond_acc.append(cond_pmm3(Z, y))
                    for e, fnx in EST.items():
                        try:
                            b = fnx(Z, y)
                            ok = np.all(np.isfinite(b)) and np.max(np.abs(b)) < 5.0
                            acc[e].append(b if ok else np.full(3, np.nan))
                        except Exception:
                            acc[e].append(np.full(3, np.nan))
                    for e, fnx in FIELD_EST.items():       # field-level estimators (BIP)
                        try:
                            b = fnx(Xo)
                            ok = np.all(np.isfinite(b)) and np.max(np.abs(b)) < 5.0
                            acc[e].append(b if ok else np.full(3, np.nan))
                        except Exception:
                            acc[e].append(np.full(3, np.nan))
                res = {}; se = {}
                for e, arr in acc.items():
                    arr = np.asarray(arr); ok = np.all(np.isfinite(arr), 1); a = arr[ok]
                    if len(a) == 0:
                        res[e] = {"mse": None, "var_total": None, "bias_total": None,
                                  "n_ok": 0, "var_ratio": None}; se[e] = np.array([]); continue
                    mse = ((a - PHI_TRUE) ** 2).sum(1)
                    res[e] = {"mse": float(mse.mean()), "var_total": float(a.var(0).sum()),
                              "bias_total": float(np.abs(a.mean(0) - PHI_TRUE).sum()),
                              "n_ok": int(ok.sum())}
                    se[e] = mse
                ov = res["OLS"]["var_total"]
                for e in res:
                    vt = res[e].get("var_total"); res[e]["var_ratio"] = (vt / ov) if (vt and ov) else None
                # bootstrap strict-win: best-PMM-family vs best-symmetric-psi
                bs_sym = min([e for e in SYMPSI if res[e]["mse"]], key=lambda e: res[e]["mse"], default=None)
                bs_pmm = min([e for e in PMMFAM if res[e]["mse"]], key=lambda e: res[e]["mse"], default=None)
                verdict = {"best_sympsi": bs_sym, "best_pmm": bs_pmm}
                if bs_sym and bs_pmm and len(se[bs_pmm]) and len(se[bs_sym]):
                    L = min(len(se[bs_pmm]), len(se[bs_sym]))
                    if L > 10:
                        diff = se[bs_sym][:L] - se[bs_pmm][:L]      # >0 => PMM better
                        bsd = np.array([rng.choice(diff, L, replace=True).mean() for _ in range(1000)])
                        verdict.update({
                            "mse_ratio_pmm_over_sym": res[bs_pmm]["mse"] / res[bs_sym]["mse"],
                            "boot_ci": [float(np.percentile(bsd, 2.5)), float(np.percentile(bsd, 97.5))],
                            "pmm_strictly_better": bool(np.percentile(bsd, 2.5) > 0)})
                cond_ok = [c for c in cond_acc if c is not None and np.isfinite(c)]
                out["fam"][fn]["n"][n][scen] = {
                    "estimators": res, "verdict": verdict,
                    "cond_F_median": float(np.median(cond_ok)) if cond_ok else None}
    return out


def write_csv(rep, path):
    cols = COLS
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["family", "c3", "c4", "n", "scen"] + cols
                   + ["best_pmm", "best_sympsi", "mse_ratio", "pmm_strict_win", "cond_F_med"])
        for fn, fd in rep["fam"].items():
            for n, nd in fd["n"].items():
                for scen, sd in nd.items():
                    est = sd["estimators"]; v = sd["verdict"]
                    row = [fn, fd["c3"], fd["c4"], n, scen]
                    row += [est[c]["mse"] for c in cols]
                    row += [v.get("best_pmm"), v.get("best_sympsi"),
                            v.get("mse_ratio_pmm_over_sym"), v.get("pmm_strictly_better"),
                            sd.get("cond_F_median")]
                    w.writerow(row)


if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    t0 = time.time()
    try:
        if smoke:
            rep = run(R=3, sizes=[64], fam_filter=["gamma_k2", "stable_a1.2"])
        else:
            rep = run()
    except Exception:
        rep = {"error": traceback.format_exc()}
    rep["elapsed_sec"] = round(time.time() - t0, 1)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    suffix = "_smoke" if smoke else ""
    json.dump(rep, open(os.path.join(RESULTS_DIR, f"pilot_A4{suffix}_results.json"), "w"), indent=2)
    if "fam" in rep:
        write_csv(rep, os.path.join(RESULTS_DIR, f"pilot_A4{suffix}_table.csv"))
        print("families:", len(rep["fam"]), "| sizes:", rep["sizes"], "| R:", rep["R"])
    if "error" in rep:
        print(rep["error"])
    print(f"elapsed {rep['elapsed_sec']}s -> results/pilot_A4{suffix}_results.json (+ .csv)")
