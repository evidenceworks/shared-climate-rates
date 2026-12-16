# Results and reproduction

Quick checks the supplied numerical records and certificates. Core reconstructs the analytical database, repeats the calculations and runs the independent checks. Each run writes a separate results directory and ZIP. Paths below start in `data/` unless a different directory is shown; program names refer to `code/`.

| Article or SI | Records | Calculation or check |
|---|---|---|
| Table 1; Tables S1–S2 | `scope.csv`, `inputs/SOURCE.json`, `certificates/Frozen_Baselines.csv` | `verify_matrices.py`, `scenario_order.py` |
| Fig. 1; Belgian constraint | `price_regions.csv`, `price_groups/climate_ceiling_certificate.json`, `price_groups/belgium_economic_ceiling.json` | `price_groups.py`, `belgium_economic_diagnostic.py` |
| Fig. 2; Tables S3–S4 | `breadth.csv`, `payoff_band_frontiers.csv`, `frontiers/germany.json` | `certify_frontiers.py`, `finalize_results.py` |
| Fig. 3; Tables S6–S7 | `price_groups/price_group_frontier.csv`, `architecture/policies.csv`, `fixed_groups/fixed_group_policies.csv` | `check_primary_frontier.py`, `fixed_groups.py` |
| Figs. 4, S1; Table S5 | `exclusion_sensitivity.csv`, `dominance_diagnostics.csv`, `alternative_policies.csv` | `verify_coefficients.py`, `verify_additional.py` |
| Tables 2–3 | `aggregate_accounts.csv`, `financial_accounts.csv`, `resource_bounds.csv`, `certificates/verified_matched.csv` | `consolidate.py`, `verify_coefficients.py` |
| Table 4; Table S9; Fig. S2 | `architecture/architecture_summary.csv`, `architecture/architecture_response_summary.csv`, `architecture/country_accounts.csv` | `architecture_accounts.py`, `verify_architecture_accounts.py` |
| Table 5; S9.4 | `guarantees/summary.csv`, `guarantees/national_check.csv` | `guarantees.py`, `verify_guarantees.py` |
| Tables S8, S10–S11; country omissions | `frontiers/frontiers.csv`, `safeguard_frontier.csv`, `sensitivity_v7/final_results/`, `certificates/frontiers/` | `certify_frontiers.py`, `finalize_results.py` |
| Tables S12–S13; Slovenia | `sensitivity_v7/final_results/mechanism_example.json`, `weighted_costs/cost_lines.csv`, `weighted_costs/coverage_bounds.json` | `finalize_results.py`, `weighted_costs.py`, `check_weighted_costs.py` |
| S9.3 | `controlled/inverse_intervals.csv`, `controlled/inverse_deviations.csv`, `controlled/inverse_summary.csv` | `inverse_payments.py`, `verify_inverse.py` |
| Tables S14–S15 | `controlled/comparisons.csv`, `continuous/continuous_summary.csv`, `continuous/continuous_policies.csv` | `verify_controlled.py`, `continuous_beta.py`, `verify_continuous.py` |
| Fig. 5 | `component_stress/stress_summary.csv`, `component_stress/country_stress.csv`, `resistance/resistance_frontier.csv` | `component_stress.py`, `verify_menus.py`, `verify_resistance.py` |
| S10; payment countries at 16 programs | `resistance/resistance_candidates.csv`, `resistance/resistance_severity.csv`, `reach/reach_frontier.csv`, `reach/reach_selections.csv` | `reach_resistance.py`, `identify_support.py` |

[Data and conventions](data.md) defines units, responses and comparisons. [File index](files.csv) lists every distributed file. Core also records five checks in `checks/`: `scenario_order`, `certify_frontiers`, `verify_guarantees`, `verify_menus` and `identify_support`.

## Optional figures

Figures are separate from Quick and Core. Install Liberation Sans and run:

```sh
python -m pip install -r figures/requirements.txt
python -B figures/draw.py --data data --output runs/figures
```

This produces seven vector PDFs from the numerical tables. To plot a new run, supply its `data` directory.

## Original source reconstruction

Core uses the supplied European extract. To rebuild that extract separately, obtain the original source ZIPs named in the database's country table and run:

```sh
python -B code/rebuild.py ORIGINAL_BATCH_FOLDER NEW_FOLDER
```

The parser verifies 299 action files, 23 summaries and 23 configurations from nine source batches, including keys, values and provenance. Run `python -B code/rebuild.py` for its synthetic parser check.
