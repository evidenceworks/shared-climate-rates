# Data and calculation conventions

## Source and units

The [Hawthorne et al. (2026) outputs](https://doi.org/10.5061/dryad.b2rbnzsvt) supply 23 national models, 87,644 spatial units and 13 actions per unit. The analytical database contains 1,139,372 rows keyed by country, local unit ID and analytical scenario ID. Action 0 is `sustainable_current`; the `scenario` table gives the order used in Table S2. Source configurations use a different order.

The nine numerical fields are biodiversity, carbon, forestry and grazing returns, grazing methane, crop returns, transition cost, net land value and C20. Net land value and C20 retain the source fields; reconstruction checks their component identities. Land value and payments are annual 2015 US dollars. C20 combines a carbon stock with 20 years of methane emissions. Biodiversity scores have national scales. Headroom is the national maximum minus the reference score; a headroom fraction is undefined when that difference is zero. Country scores remain separate.

## Choices and accounts

The positive climate gain is measured against action 0. Unit decisions are independent. The canonical allocation selects the smallest analytical ID among exact payoff maximizers. Close comparisons use rational arithmetic. Canonical economic, ecological and payment accounts describe this allocation.

For each outcome, the national guarantee sums the lowest unit-level values among admitted responses. The E, B and C20 minima may occur in different allocations. The response band admits payoff losses up to `epsilon * max(1, max(abs(E)))` within each unit, for epsilon equal to zero, 10^-6 or 10^-4. Endpoints qualify. The effective national threshold is the stored expression `target - 1e-8 * max(1, abs(target))`. Use coefficients at their full stored precision.

Gross disbursements sum positive climate and biodiversity payment components; receipts sum the absolute values of negative components. Net transfers are disbursements less receipts. Resource opportunity cost is maximum unassisted land value minus attained value. Program operating costs, transfers and resource costs are separate accounts. Operating-cost scenarios use hypothetical national costs.

## Comparisons

The architecture menu uses climate rates 0.18 and approximately 0.948205, both used, with 14 positive biodiversity coefficients. Its 119 feasible options come from 376 candidates anchored in `certificates/price_groups.csv`, `certificates/policies.csv` and `certificates/safeguard_frontier_policies.csv` as specified in SI S6.2. The controlled comparisons in S9.1 retain 382 of 1,128 options. S10 extends the architecture menu to 183 and then 238 options. Identify an option by country and both full-precision rates. A policy chosen before a component change retains its rates throughout that comparison.

Continuous optimization fixes climate rates at 0.18 and 0.27. The same 19 countries have biodiversity coefficients over the full positive half-line; the other four retain zero. Fixed assignment uses the regional rate, while flexible assignment permits either rate. Both rates must be used. The four requirement codes in `data/guarantees/` are:

| Code | National requirements |
|---|---|
| `primary` | Reference E and C20; reference B plus 5% of national headroom |
| `B_only` | Primary requirements with the regional policy's B guarantee |
| `C_only` | Primary requirements with the regional policy's C20 guarantee |
| `strict` | Reference E and both regional ecological guarantees |

Canonical and maximin objectives maximize the attained E and its lowest admitted value, respectively. Differences between optimized guarantees compare those minima. `fixed`, `free` and `gain` are dollars per year; Data S1 displays millions. Percentages use the fixed optimum as denominator. Exact national fractions determine gains before rounding.

### Continuous calculation

For payoff `h_ij + beta * b_ij`, where `h_ij = e_ij + lambda * a_ij`, action j is admitted when, for every action k,

```text
(b_ij - b_ik) * beta >= h_ik - h_ij - delta_i.
```

For the widest band, `delta_i = exact(1e-4) * max(1, max_j(abs(e_ij)))`. The sweep treats binary64 inputs and the band coefficient as exact rationals. It checks every endpoint, open interval and final unbounded interval. At an endpoint, intervals beginning there enter before evaluation and those ending there leave afterward. This retains isolated and persistent ties. Positive-payment countries exclude beta = 0; the other countries are evaluated only there.

Within an open interval, choices and E are constant. Transfer `lambda * A + beta * B` is nondecreasing because B is nonnegative. Its infimum can occur at an excluded left boundary. The interval search omits the numerical allowance, giving upper bounds for E and lower bounds for transfers. These are paired with policies passing the guarded calculations at all three response bands. E policies attain their bounds; transfer policies leave the small gaps recorded in `data/continuous/`. An exact dynamic program combines national values and tracks which rates are used. The independent verifier constructs upper envelopes separately.

Inverse-payment calculations retain every canonical land-use choice. They use their own support intervals and constraints. The finite-menu, continuous and fixed-allocation results therefore retain distinct domains.

## Numerical allowances

Roundoff allowances scale machine spacing by the larger of one and the largest sum of absolute payoff components within a unit. Binary64 spacing at one is 2^-52.

| Calculation | Spacing | Multiplier |
|---|---|---:|
| Routine payoff comparisons | Binary64 | 32; some use 16 per payoff |
| Main failure test | Binary64 | 64 |
| Independent replay of selected policies | Binary64, with extended arithmetic | 32 |
| Policy and Belgian accounts | Extended format | 64 |
| Component changes and inverse payments | Extended format | 128 |
| Failure checks | Extended format | 256 |
| Additional inverse-payment check | Binary64 | 32 |

The allowance enlarges the response set and can lower a guarantee. It is separate from the behavioral band and national-target tolerance.

## Records

`data/frontiers/frontiers.csv` contains 744 matched lower and upper bounds, identified by `witness`: 147 sensitivity, 483 country-omission, nine regional and 105 Belgian-floor cases. Some comparisons overlap. Final sensitivity panels are in `data/sensitivity_v7/final_results/`; neighboring directories contain supporting intervals and trial constructions.

The component checks cover 11 policies, the baseline and eight changes under two floor conventions and three bands: 561 cases. S9.1 covers 396 comparisons representing 90 distinct problems, with 162 feasible comparisons. The inverse calculation uses 18 exclusions and 445 adverse deviations; feasible policies preserve all 87,644 choices and pass 69 country-band checks. Exact fractions, selected coefficients and national checks remain in the corresponding numerical files.
