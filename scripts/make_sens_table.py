#!/usr/bin/env python3
"""table6_sensitivity.tex from sensitivity_phi_results.json."""
import json, os
BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
RESULTS_DIR = os.path.join(ROOT, "results")
TABLES_DIR = os.path.join(ROOT, "tables")
d = json.load(open(os.path.join(RESULTS_DIR, "sensitivity_phi_results.json")))
cells = {(c["a"], c["b"], c["family"], c["scen"]): c["mse"] for c in d["cells"]}

L = [r"\begin{table}[t]\centering\small",
     r"\caption{Sensitivity of the two headline verdicts to the separable coefficient vector "
     r"$\varphi=(a,b,-ab)$ ($n=64$, $R=200$, compact estimator set). For each $(a,b)$: the "
     r"clean-asymmetric efficiency ratio MSE(best PMM)$/$MSE(best robust baseline) on Gamma($k{=}2$) "
     r"and skew-normal($a{=}8$) (a value $<1$ means PMM wins), and the additive-outlier ($10\%$) "
     r"winner on the two asymmetric families and on a symmetric-heavy ($t_3$) and an $\alpha$-stable "
     r"($\alpha{=}1.5$) control. Both verdicts---PMM on clean asymmetric, BIP under outliers---hold "
     r"at every grid point.}\label{tab:sens}",
     r"\begin{tabular}{lcccc}", r"\toprule",
     r"$(a,b)$ & PMM/rob ($\Gamma_{2}$) & PMM/rob (SN$_{8}$) & AO winner (asym.) & AO winner ($t_3$/stable) \\",
     r"\midrule"]


def rat(a, b, fam):
    m = cells[(a, b, fam, "clean")]
    rob = min(m["Huber"], m["GM"])
    pmm = min(m["PMM3"], m["PMM3_GM"])
    return pmm / rob


def aow(a, b, fam):
    m = {k: v for k, v in cells[(a, b, fam, "AO10")].items() if v}
    return min(m, key=m.get)


for a, b in d["ab_grid"]:
    asym = set(aow(a, b, f) for f in ("gamma_k2", "skewnormal_a8"))
    ctrl = set(aow(a, b, f) for f in ("student_df3", "stable_a1.5"))
    aw = "/".join(sorted(asym))
    cw = "/".join(sorted(ctrl))
    L.append(f"$({a:+.1f},{b:+.1f})$ & {rat(a,b,'gamma_k2'):.2f} & {rat(a,b,'skewnormal_a8'):.2f} "
             f"& {aw} & {cw} " + r"\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(os.path.join(TABLES_DIR, "table6_sensitivity.tex"), "w").write("\n".join(L))
print("wrote table6_sensitivity.tex")
print(open(os.path.join(TABLES_DIR, "table6_sensitivity.tex")).read())
