# Ku-2D AR PMM code supplement

Code and cached outputs for the paper:

> Skewness-Aware Polynomial-Maximization Estimation of Spatial Autoregressive Fields:
> Efficiency Gains and Regime Limits

This repository contains the public, standalone code supplement. It reproduces the Monte Carlo
regime map, support tables, and figures for the final estimator set used in the manuscript:
OLS, LAD, Huber, GM, PMM2, PMM3, PATP, PMM3 within GM, CF-PMM, and BIP-AR2D.

Exploratory estimator variants that were not retained in the paper are not included.

## Repository layout

- `scripts/` - simulation, estimator, and table/figure generation scripts.
- `results/` - cached JSON/CSV outputs used by the manuscript tables.
- `tables/` - generated LaTeX tables.
- `figures/` - generated PDF/PNG figures and real-image summary JSON.

## Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The scripts are deterministic under the fixed seeds recorded in the JSON outputs.

## Fast checks

Regenerate the manuscript tables and figures from cached results:

```bash
python scripts/make_figs_tables.py
python scripts/make_supp_tables.py
python scripts/make_ablation.py
python scripts/make_sens_table.py
python scripts/real_image_demo.py
python scripts/real_image_multi.py
```

Run a small timing/provenance smoke test:

```bash
python scripts/run_pilot_A4.py --smoke
python scripts/make_figs_tables.py results/pilot_A4_smoke_results.json
```

## Full reproduction

The full Monte Carlo runs are heavier. They overwrite the corresponding files in `results/`.

```bash
python scripts/run_pilot_A4.py
python scripts/run_combo_bip_cfpmm.py
python scripts/run_sensitivity_phi.py
python scripts/run_nonseparable.py
python scripts/run_diagnostic_rule.py
python scripts/real_image_demo.py
python scripts/real_image_multi.py
python scripts/make_figs_tables.py
python scripts/make_supp_tables.py
python scripts/make_ablation.py
python scripts/make_sens_table.py
```

## License

No open-source license has been assigned yet. The repository is public for review and reproduction;
choose and add an explicit license before treating the code as reusable software.
