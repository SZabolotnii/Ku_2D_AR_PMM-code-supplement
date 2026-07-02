#!/usr/bin/env python3
"""Component ablation (PaperMentor [254]) from already-released result files.

Two cumulative ladders, each adding one mechanism at a time, so the marginal
contribution of every component of the apparatus is isolated rather than only
comparing full named estimators. No new Monte-Carlo: reads pilot_A4_results.json
(the R=200 study) and combo_bip_cfpmm_results.json. Emits tables/table7_ablation.tex.

Ladder A (clean asymmetric innovations -- the PMM side): OLS -> +PMM2 (skewness
channel) -> +PMM3 (adds the kurtosis channel) -> +leverage bounding (PMM3 in GM).
Ladder B (10% additive outliers -- the robust side): OLS -> +Huber (residual
bounding) -> +GM (adds leverage bounding) -> +BIP (adds bounded-innovation cleaning
= arrests propagation) -> +CF-PMM refit (moment-free redescending refit).
Each row reports the mean total MSE and the mean MSE relative to OLS over the
relevant family group, plus the marginal factor versus the previous row.
"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS_DIR = os.path.join(ROOT, "results")
TABLES_DIR = os.path.join(ROOT, "tables")
A4 = json.load(open(os.path.join(RESULTS_DIR, "pilot_A4_results.json")))
CB = json.load(open(os.path.join(RESULTS_DIR, "combo_bip_cfpmm_results.json")))

ASYM = ["skewnormal_a4", "skewnormal_a8", "gamma_k2", "gamma_k4", "twopiece_g2"]
N = "64"

def mse(fam, scen, est):
    return A4["fam"][fam]["n"][N][scen]["estimators"][est]["mse"]

def mean_mse(fams, scen, est):
    vals = [mse(f, scen, est) for f in fams if mse(f, scen, est) is not None]
    return sum(vals) / len(vals)

# ---- Ladder A: clean asymmetric, cumulative PMM components ----
ladderA = [("OLS (baseline)", "OLS"),
           ("$+$ degree-2 skewness channel ($\\mathrm{PMM}_2$)", "PMM2"),
           ("$+$ degree-3 kurtosis channel ($\\mathrm{PMM}_3$)", "PMM3"),
           ("$+$ leverage bounding ($\\mathrm{PMM}_3\\subset$GM)", "PMM3_GM")]
rowsA = []
prev = None
for label, est in ladderA:
    m = mean_mse(ASYM, "clean", est)
    base = mean_mse(ASYM, "clean", "OLS")
    marg = "" if prev is None else f"{m/prev:.2f}"
    rowsA.append((label, m, m / base, marg))
    prev = m

# ---- Ladder B: 10% additive outliers, cumulative robust components ----
# average over all 16 families for the cleaning ladder (AO is family-agnostic)
ALLFAM = list(A4["fam"].keys())
def cb_mse(scen_key, key):
    vals = [CB["fam"][f]["scen"][scen_key][key]["mse"] for f in CB["fam"]
            if CB["fam"][f]["scen"][scen_key][key]["mse"] is not None]
    return sum(vals) / len(vals)

ladderB = [("OLS (baseline)", lambda: mean_mse(ALLFAM, "AO10", "OLS")),
           ("$+$ residual bounding (Huber)", lambda: mean_mse(ALLFAM, "AO10", "Huber")),
           ("$+$ leverage bounding (GM)", lambda: mean_mse(ALLFAM, "AO10", "GM")),
           ("$+$ bounded-innovation cleaning (BIP)", lambda: mean_mse(ALLFAM, "AO10", "BIP")),
           ("$+$ moment-free refit (BIP$+$CF-PMM)", lambda: cb_mse("AO10", "BIP_CFPMM"))]
rowsB = []
prev = None
baseB = mean_mse(ALLFAM, "AO10", "OLS")
for label, f in ladderB:
    m = f()
    marg = "" if prev is None else f"{m/prev:.2f}"
    rowsB.append((label, m, m / baseB, marg))
    prev = m

def fmt_block(rows):
    out = []
    for label, m, rel, marg in rows:
        out.append(f"{label} & {m:.4f} & {rel:.2f} & {marg} \\\\")
    return "\n".join(out)

tex = r"""\begin{table}[t]\centering\small
\caption{Component ablation at $n=64$, $R=200$. Each ladder adds one mechanism of the apparatus at a
time; \emph{rel.\ OLS} is the mean total MSE relative to OLS over the family group, and \emph{marg.}
is the factor versus the row above (a value $<1$ means the added component helped). \emph{Top:} on the
five clean asymmetric families, the degree-2 skewness channel delivers essentially all of the gain,
the degree-3 kurtosis channel adds a little, and leverage bounding is neutral on clean data.
\emph{Bottom:} under $10\%$ additive outliers (mean over all $16$ families), bounded-innovation
cleaning (BIP) is the decisive step, and the moment-free CF-PMM refit adds a further reduction.}
\label{tab:ablation}
\begin{tabular}{lrrr}
\toprule
component (cumulative) & mean MSE & rel.\ OLS & marg. \\
\midrule
\multicolumn{4}{l}{\emph{(A) Clean asymmetric innovations --- the polynomial-maximization side}}\\
""" + fmt_block(rowsA) + r"""
\addlinespace
\multicolumn{4}{l}{\emph{(B) $10\%$ additive outliers --- the robust-cleaning side}}\\
""" + fmt_block(rowsB) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
outpath = os.path.join(TABLES_DIR, "table7_ablation.tex")
open(outpath, "w").write(tex)
print("wrote", os.path.normpath(outpath))
print("\n--- Ladder A (clean asym) ---")
for r in rowsA: print(f"  {r[0]:50s} MSE={r[1]:.4f} relOLS={r[2]:.2f} marg={r[3]}")
print("--- Ladder B (AO10) ---")
for r in rowsB: print(f"  {r[0]:50s} MSE={r[1]:.4f} relOLS={r[2]:.2f} marg={r[3]}")
