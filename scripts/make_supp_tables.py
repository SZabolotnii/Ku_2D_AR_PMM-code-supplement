#!/usr/bin/env python3
"""
Supplementary / new tables for the revised manuscript:
  * tableB1_n32.tex, tableB2_n128.tex  -- the full regime map at the off-main sample sizes
    (fills the Appendix B placeholder), reusing make_figs_tables.table1().
  * table4_combination.tex             -- BIP+Huber vs BIP+CFPMM (combo) from combo_bip_cfpmm_results.json.
  * table5_realpanel.tex               -- 8-image residual skew/kurtosis panel from real_image_panel.json.
Run: python make_supp_tables.py
"""
import os, json
import numpy as np
import make_figs_tables as M

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
RESULTS_DIR = os.path.join(ROOT, "results")
TAB = os.path.join(ROOT, "tables")
os.makedirs(TAB, exist_ok=True)


def appendix_tables():
    rep = json.load(open(os.path.join(RESULTS_DIR, "pilot_A4_results.json")))
    for n, fname, lab in [(32, "tableB1_n32.tex", "tab:full-n32"),
                          (128, "tableB2_n128.tex", "tab:full-n128")]:
        tex = M.table1(rep, n)
        # relabel caption + label so it is an appendix table, not a duplicate of tab:regime
        tex = tex.replace(r"\label{tab:regime}", r"\label{%s}" % lab)
        tex = tex.replace(
            r"PMM wins clean asymmetric rows; BIP wins additive-outlier rows.",
            r"Companion to Table~\ref{tab:regime} (main text, $n=64$); the two headline verdicts "
            r"(PMM on clean asymmetric, BIP under additive outliers) are unchanged at this sample size.")
        open(os.path.join(TAB, fname), "w").write(tex)
        print(f"wrote {fname}")


def combination_table():
    d = json.load(open(os.path.join(RESULTS_DIR, "combo_bip_cfpmm_results.json")))
    order = ["gaussian", "skewnormal_a4", "skewnormal_a8", "gamma_k2", "gamma_k4", "twopiece_g2"]
    scen = ["clean", "AO5", "AO10"]
    L = [r"\begin{table}[t]\centering\small",
         r"\caption{Refining BIP under additive outliers: replacing BIP's Huber refit with a "
         r"CF-PMM (moment-free, redescending-objective) refit on the BIP-cleaned field. Total MSE "
         r"at $n=%d$, $R=%d$; both estimators evaluated on the same simulated fields. "
         r"\emph{ratio}~$=$~MSE(BIP$+$CF-PMM)$/$MSE(BIP); $\checkmark$ marks a strict win for the "
         r"combination (paired bootstrap, $2.5\%%$ lower bound of the per-replication MSE "
         r"difference $>0$). The combination wins under outliers across every family and loses on "
         r"clean data.}\label{tab:combo}" % (d["n"], d["R"]),
         r"\begin{tabular}{llrrrl}", r"\toprule",
         r"family & scen & BIP($+$Huber) & BIP$+$CF-PMM & ratio & strict win \\", r"\midrule"]
    for fn in order:
        fd = d["fam"][fn]
        for si, sc in enumerate(scen):
            c = fd["scen"][sc]
            bh = c["BIP_Huber"]["mse"]; bc = c["BIP_CFPMM"]["mse"]
            cv = c.get("combo_vs_bip", {})
            ratio = cv.get("ratio_combo_over_bip")
            win = r"$\checkmark$" if cv.get("combo_strictly_better") else (
                  r"(BIP)" if cv.get("bip_strictly_better") else "--")
            bhs = f"\\textbf{{{bh:.4f}}}" if (ratio and ratio >= 1) else f"{bh:.4f}"
            bcs = f"\\textbf{{{bc:.4f}}}" if (ratio and ratio < 1) else f"{bc:.4f}"
            fam = fn.replace("_", r"\_") if si == 0 else ""
            L.append(f"{fam} & {sc} & {bhs} & {bcs} & {ratio:.3f} & {win} " + r"\\")
        L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(TAB, "table4_combination.tex"), "w").write("\n".join(L))
    print("wrote table4_combination.tex")


def realpanel_table():
    d = json.load(open(os.path.join(RESULTS_DIR, "real_image_panel.json")))
    imgs = d["images"]; s = d["summary"]
    L = [r"\begin{table}[t]\centering\small",
         r"\caption{NSHP AR-2D residual diagnostics on eight standard \texttt{scikit-image} test "
         r"images (OLS fit, central $%d\times%d$ crop, standardized). Residuals are heavy-tailed for "
         r"every image (excess kurtosis $>0$ throughout) while skewness is mild and of either sign. "
         r"This locates natural-image residuals predominantly in the heavy-tailed, mildly-asymmetric "
         r"zone of the regime map.}\label{tab:realpanel}" % (d["crop"], d["crop"]),
         r"\begin{tabular}{lrrr}", r"\toprule",
         r"image & residual skewness & residual excess kurtosis & $n_{\mathrm{px}}$ \\", r"\midrule"]
    for name, v in imgs.items():
        L.append(f"\\texttt{{{name}}} & {v['resid_skew']:+.3f} & {v['resid_exkurt']:+.2f} & {v['n_resid']} " + r"\\")
    L += [r"\midrule",
          f"range & [{s['skew_min']:+.3f},\\,{s['skew_max']:+.3f}] & "
          f"[{s['exkurt_min']:+.2f},\\,{s['exkurt_max']:+.2f}] & --- " + r"\\",
          r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(TAB, "table5_realpanel.tex"), "w").write("\n".join(L))
    print("wrote table5_realpanel.tex")


if __name__ == "__main__":
    appendix_tables()
    combination_table()
    realpanel_table()
    print("done.")
