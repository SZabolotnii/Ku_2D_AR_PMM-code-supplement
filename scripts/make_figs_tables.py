#!/usr/bin/env python3
"""
Generate LaTeX tables and matplotlib figures for the Ku-2D Pillar A paper from the A4 results JSON.

Honest framing: the headline win is PMM2/PMM3 on CLEAN ASYMMETRIC innovations; under additive
outliers BIP dominates; symmetric-heavy clean shows no Kunchenko gain. Every table bolds the
per-cell winner (row-min MSE) so where BIP/Huber win is visible, not hidden.

Usage: python make_figs_tables.py [results.json]
  default input: pilot_A4_results.json ; falls back to pilot_A4_smoke_results.json if missing.
Outputs: tables/table1_regime_map.tex, table2_gvalidation.tex, table3_divergence.tex
         figures/fig1_nshp.{png,pdf}, fig2_regime_heatmap.{png,pdf}, fig3_are_curves.{png,pdf}
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
RESULTS_DIR = os.path.join(ROOT, "results")
TABLES_DIR = os.path.join(ROOT, "tables")
FIGURES_DIR = os.path.join(ROOT, "figures")
COLS = ["OLS", "LAD", "Huber", "GM", "PMM2", "PMM3", "PATPfrac", "PMM3_GM", "CFPMM", "BIP"]
LBL = {"PMM2": "PMM$_2$", "PMM3": "PMM$_3$", "PATPfrac": "PATP", "PMM3_GM": "P$_3\\!\\subset$GM",
       "CFPMM": "CF-PMM", "BIP": "BIP"}
SCEN_ORDER = ["clean", "AO5", "AO10"]
ASYM = ["skewnormal_a4", "skewnormal_a8", "gamma_k4", "gamma_k2", "twopiece_g2"]


def load():
    default = os.path.join(RESULTS_DIR, "pilot_A4_results.json")
    smoke = os.path.join(RESULTS_DIR, "pilot_A4_smoke_results.json")
    path = sys.argv[1] if len(sys.argv) > 1 else (default if os.path.exists(default) else smoke)
    print(f"[make_figs_tables] using {os.path.basename(path)}")
    return json.load(open(path)), path


def main_n(rep):
    sizes = sorted({int(n) for fd in rep["fam"].values() for n in fd["n"]})
    return 64 if 64 in sizes else sizes[-1]


def cell(fam, n, scen, est, rep):
    try:
        return rep["fam"][fam]["n"][str(n)][scen]["estimators"][est]["mse"]
    except (KeyError, TypeError):
        return None


def fmt(v):
    if v is None or not np.isfinite(v):
        return "nan"
    return f"{min(v, 9.99):.4f}"


# ---------------- Table 1: regime map ----------------
def table1(rep, n):
    fams = list(rep["fam"].keys())
    lines = [r"\begin{table}[t]\centering\small",
             r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Mean total MSE over the three coefficients at $n=%d$, $R=%s$. Per-row "
             r"minimum in bold. \emph{Win} names the best estimator in the row. PMM wins clean "
             r"asymmetric rows; BIP wins additive-outlier rows.}\label{tab:regime}" % (n, rep.get("R", "?")),
             r"\begin{tabular}{ll" + "r" * len(COLS) + "l}", r"\toprule",
             "family & scen & " + " & ".join(LBL.get(c, c) for c in COLS) + r" & win \\", r"\midrule"]
    for fam in fams:
        nd = rep["fam"][fam]["n"].get(str(n), {})
        for si, scen in enumerate([s for s in SCEN_ORDER if s in nd]):
            vals = [cell(fam, n, scen, c, rep) for c in COLS]
            fin = [(c, v) for c, v in zip(COLS, vals) if v is not None and np.isfinite(v)]
            win = min(fin, key=lambda x: x[1])[0] if fin else "--"
            wv = min(v for _, v in fin) if fin else None
            cells = []
            for c, v in zip(COLS, vals):
                s = fmt(v)
                if v is not None and wv is not None and np.isfinite(v) and abs(v - wv) < 1e-12:
                    s = r"\textbf{" + s + "}"
                cells.append(s)
            famlab = fam.replace("_", r"\_") if si == 0 else ""
            lines.append(famlab + " & " + scen + " & " + " & ".join(cells) + " & " + LBL.get(win, win) + r" \\")
        lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


# ---------------- Table 2: g-validation ----------------
# families whose required population moments do not exist, so c3/c4/g2_pred are undefined ("--"):
#   alpha-stable (no variance for alpha<2) and Student-t_3 (no finite 3rd or 4th moment, df<=4).
MOMENT_UNDEFINED = {"student_df3"}


def _moments_undefined(fam):
    return fam.startswith("stable_") or fam in MOMENT_UNDEFINED


def table2(rep, n):
    lines = [r"\begin{table}[t]\centering\small",
             r"\caption{Closed-form variance-reduction coefficient vs.\ empirical variance ratio "
             r"(clean, $n=%d$). $g_2^{\mathrm{pred}}=1-c_3^2/(2+c_4)$. Entries are marked `--' where "
             r"the population moments do not exist: $\alpha$-stable (no finite variance) and "
             r"Student-$t_3$ (no finite third or fourth moment); for these, $g_2$ is undefined and the "
             r"empirical variance ratios are reported descriptively only.}\label{tab:gvalid}" % n,
             r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"family & $c_3$ & $c_4$ & $g_2^{\mathrm{pred}}$ & PMM$_2$ var-ratio & PMM$_3$ var-ratio \\",
             r"\midrule"]
    for fam, fd in rep["fam"].items():
        c3, c4 = fd.get("c3"), fd.get("c4")
        sd = fd["n"].get(str(n), {}).get("clean", {}).get("estimators", {})
        vr2 = sd.get("PMM2", {}).get("var_ratio"); vr3 = sd.get("PMM3", {}).get("var_ratio")
        if _moments_undefined(fam) or c3 is None or c4 is None:
            gp, c3s, c4s = "--", "--", "--"
        else:
            gp = f"{1 - c3**2/(2+c4):.3f}"; c3s = f"{c3:.2f}"; c4s = f"{c4:.2f}"
        v2 = f"{vr2:.3f}" if vr2 else "--"; v3 = f"{vr3:.3f}" if vr3 else "--"
        lines.append(f"{fam.replace('_', chr(92)+'_')} & {c3s} & {c4s} & {gp} & {v2} & {v3} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


# ---------------- Table 3: divergence audit ----------------
def table3(rep, n):
    R = rep.get("R", "?")
    lines = [r"\begin{table}[t]\centering\small",
             r"\caption{Divergence audit under $\alpha$-stable innovations ($n=%d$, out of $R=%s$): "
             r"sane replications for the moment-based PATP and PMM$_3$, with median $\mathrm{cond}(F_3)$. "
             r"The fractional PATP basis breaks at small $\alpha$.}\label{tab:diverge}" % (n, R),
             r"\begin{tabular}{llrrr}", r"\toprule",
             r"family & scen & PATP $n_{\mathrm{ok}}$ & PMM$_3$ $n_{\mathrm{ok}}$ & median cond$(F_3)$ \\",
             r"\midrule"]
    for fam, fd in rep["fam"].items():
        if not fam.startswith("stable_"):
            continue
        nd = fd["n"].get(str(n), {})
        for scen in [s for s in SCEN_ORDER if s in nd]:
            est = nd[scen]["estimators"]
            pok = est.get("PATPfrac", {}).get("n_ok", "--"); m3ok = est.get("PMM3", {}).get("n_ok", "--")
            cF = nd[scen].get("cond_F_median")
            cFs = f"{cF:.1e}" if cF else "--"
            lines.append(f"{fam.replace('_', chr(92)+'_')} & {scen} & {pok} & {m3ok} & {cFs} " + r"\\")
        lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


# ---------------- Figure 1: NSHP schematic + example field ----------------
def fig1(rep):
    import run_pilot_A4 as m
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))
    # schematic
    coords = {(0, 0): "$(i,j)$", (-1, 0): "$(i\\!-\\!1,j)$", (0, -1): "$(i,j\\!-\\!1)$", (-1, -1): "$(i\\!-\\!1,j\\!-\\!1)$"}
    for (dx, dy), lab in coords.items():
        col = "#d62728" if (dx, dy) == (0, 0) else "#1f77b4"
        ax1.add_patch(patches.Rectangle((dy - 0.4, -dx - 0.4), 0.8, 0.8, fc=col, alpha=0.3, ec="k"))
        ax1.text(dy, -dx, lab, ha="center", va="center", fontsize=8)
    for (dx, dy) in [(-1, 0), (0, -1), (-1, -1)]:
        ax1.annotate("", xy=(0, 0), xytext=(dy, -dx), arrowprops=dict(arrowstyle="->", color="gray"))
    ax1.set_xlim(-1.8, 1.0); ax1.set_ylim(-1.0, 1.8); ax1.set_aspect("equal"); ax1.axis("off")
    ax1.set_title("NSHP first-order neighbourhood", fontsize=10)
    # example field
    try:
        X = m.simulate(64, m.families()["gamma_k2"])
        ax2.imshow(X, cmap="gray"); ax2.set_title("Example AR-2D field (Gamma innovations)", fontsize=10)
    except Exception as e:
        ax2.text(0.5, 0.5, f"field n/a\n{e}", ha="center");
    ax2.axis("off")
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGURES_DIR, f"fig1_nshp.{ext}"), dpi=300)
    plt.close(fig)


# ---------------- Figure 2: regime heatmap ----------------
def fig2(rep, n):
    rows, labels = [], []
    for fam, fd in rep["fam"].items():
        nd = fd["n"].get(str(n), {})
        for scen in [s for s in SCEN_ORDER if s in nd]:
            ols = cell(fam, n, scen, "OLS", rep)
            row = []
            for c in COLS:
                v = cell(fam, n, scen, c, rep)
                row.append((ols / v) if (v and ols and np.isfinite(v) and v > 0) else np.nan)
            rows.append(row); labels.append(f"{fam}/{scen}")
    M = np.array(rows)
    fig, ax = plt.subplots(figsize=(10, max(4, 0.34 * len(rows))))
    vmax = np.nanpercentile(M, 95) if np.isfinite(M).any() else 2
    im = ax.imshow(M, aspect="auto", cmap="RdBu_r", vmin=0, vmax=max(2, vmax))
    ax.set_xticks(range(len(COLS))); ax.set_xticklabels([LBL.get(c, c).replace("$", "").replace("\\", "") for c in COLS], rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=6)
    for i, row in enumerate(rows):
        if np.isfinite(row).any():
            j = int(np.nanargmax(row)); ax.text(j, i, "*", ha="center", va="center", color="k", fontsize=8)
    fig.colorbar(im, ax=ax, label="MSE(OLS)/MSE  (>1 beats OLS); * = row winner")
    ax.set_title(f"Regime map, efficiency relative to OLS (n={n})", fontsize=10)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGURES_DIR, f"fig2_regime_heatmap.{ext}"), dpi=300)
    plt.close(fig)


# ---------------- Figure 3: ARE curves ----------------
def fig3(rep, n):
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.2))
    # left: clean asymmetric, ARE vs c3
    fams = [f for f in ASYM if f in rep["fam"]]
    fams = sorted(fams, key=lambda f: rep["fam"][f].get("c3") or 0)
    c3s = [rep["fam"][f].get("c3") or 0 for f in fams]
    for est, mk in [("PMM3", "o-"), ("Huber", "s--"), ("BIP", "^--")]:
        are = []
        for f in fams:
            ols = cell(f, n, "clean", "OLS", rep); v = cell(f, n, "clean", est, rep)
            are.append((ols / v) if (v and ols and v > 0) else np.nan)
        axL.plot(c3s, are, mk, label=LBL.get(est, est).replace("$", "").replace("\\", ""))
    axL.axhline(1, color="gray", lw=0.7); axL.set_xlabel("skewness $c_3$"); axL.set_ylabel("efficiency vs OLS")
    axL.set_title("Clean asymmetric: PMM$_3$ gain grows with skew", fontsize=10); axL.legend(fontsize=8)
    # right: AO10 column across families
    allf = list(rep["fam"].keys())
    x = range(len(allf))
    for est, mk in [("BIP", "^-"), ("PMM3", "o--"), ("GM", "s--")]:
        are = []
        for f in allf:
            ols = cell(f, n, "AO10", "OLS", rep); v = cell(f, n, "AO10", est, rep)
            are.append((ols / v) if (v and ols and v > 0) else np.nan)
        axR.plot(list(x), are, mk, label=LBL.get(est, est).replace("$", "").replace("\\", ""))
    axR.axhline(1, color="gray", lw=0.7); axR.set_xticks(list(x))
    axR.set_xticklabels(allf, rotation=90, fontsize=6); axR.set_ylabel("efficiency vs OLS")
    axR.set_title("Additive outliers (10%): BIP dominates", fontsize=10); axR.legend(fontsize=8)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGURES_DIR, f"fig3_are_curves.{ext}"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(TABLES_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    rep, path = load()
    n = main_n(rep)
    print(f"[make_figs_tables] main n = {n}")
    open(os.path.join(TABLES_DIR, "table1_regime_map.tex"), "w").write(table1(rep, n))
    open(os.path.join(TABLES_DIR, "table2_gvalidation.tex"), "w").write(table2(rep, n))
    open(os.path.join(TABLES_DIR, "table3_divergence.tex"), "w").write(table3(rep, n))
    fig1(rep); fig2(rep, n); fig3(rep, n)
    print("[make_figs_tables] wrote tables/table1-3.tex and figures/fig1-3.{png,pdf}")
