"""Check released reach witnesses against national stress accounts and rational bounds.

Quick mode verifies records, not the original coefficient matrix. Core runs this
check after independently rebuilding the source accounts and Belgian exclusions.
"""

import argparse
import csv
from collections import defaultdict
from fractions import Fraction
import json
import math
from pathlib import Path


TRAINING = (
    "crop_minus10pct", "crop_plus10pct", "forest_minus10pct",
    "forest_plus10pct", "transition_minus10pct", "transition_plus10pct",
    "climate_h10", "climate_h30",
)
HELD_OUT = (
    "grazing_plus10pct", "grazing_minus10pct",
    "crop_minus5_transition_plus5pct",
)
RATES = {0.18, 0.9482048292535914}


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def close(left, right):
    assert math.isclose(float(left), float(right), rel_tol=5e-12, abs_tol=1e-6), (left, right)


def check(data):
    reach = data / "reach"
    resistance = data / "resistance"
    candidates = {int(r["id"]): r for r in read(resistance / "resistance_candidates.csv")}
    national = {(int(r["id"]), r["scenario"]): int(r["failed"])
                for r in read(resistance / "resistance_national.csv")}
    proof = json.loads((resistance / "resistance_verification.json").read_text())
    forced = set(proof["countries_forced_positive"])
    zero_countries = set(proof["countries_forced_zero_at_K14"])
    assert len(forced) == 14 and len(zero_countries) == 9
    assert not forced & zero_countries
    countries = forced | zero_countries
    zero_records = read(resistance / "resistance_zero_certificate.csv")
    baseline_zero = {(r["country"], float(r["rate"])) for r in zero_records
                     if r["scenario"] == "baseline" and int(r["failure"]) == 0}
    positive_crop_forced_failures = {
        country for country in zero_countries
        if all(int(r["failure"]) == 1 for r in zero_records
               if r["country"] == country and r["scenario"] == "crop_plus10pct"
               and (country, float(r["rate"])) in baseline_zero)
    }
    assert positive_crop_forced_failures == {"Czechia", "Portugal"}
    assert {rate for country, rate in baseline_zero if country == "Slovakia"} == {max(RATES)}
    slovak_zero_ids = [i for i, r in candidates.items()
                      if r["country"] == "Slovakia" and float(r["beta"]) == 0]
    assert slovak_zero_ids
    assert {float(candidates[i]["rate"]) for i in slovak_zero_ids} == {max(RATES)}
    assert all(national[i, "crop_minus10pct"] == 1 for i in slovak_zero_ids)

    exclusions = read(reach / "belgium_exclusion.csv")
    arithmetic_rules = {"exact_subtraction", "stored_binary64_subtraction", "binary64_gain_and_technology"}
    assert len(exclusions) == 9
    expected_regions = {
        (0.18, "0", "250", "baseline", "B"),
        (0.18, "250", "infinity", "crop_minus10pct", "E"),
        (max(RATES), "0", "infinity", "baseline", "E"),
    }
    for rule in arithmetic_rules:
        rows = [r for r in exclusions if r["climate_gain_arithmetic"] == rule]
        assert {(float(r["rate"]), r["beta_lower"], r["beta_upper"], r["technology"], r["coordinate"])
                for r in rows} == expected_regions
        for r in rows:
            target = Fraction(r["floor_fraction"])
            outer = Fraction(r["dominance_upper_fraction"])
            tighter = Fraction(r["envelope_upper_fraction"])
            assert tighter <= outer < target - Fraction(1, 100000000) * max(1, abs(target))
            for name, value in (("floor", target), ("dominance_upper", outer), ("envelope_upper", tighter),
                                ("dominance_shortfall", target - outer), ("envelope_shortfall", target - tighter)):
                close(r[name], float(value))

    selected = defaultdict(list)
    for r in read(reach / "reach_selections.csv"):
        k = int(r["K"])
        source = candidates[int(r["id"])]
        assert r["country"] == source["country"]
        for field in ("rate", "beta", "positive", "E", "C", "T"):
            close(r[field], source[field])
        selected[k].append(source)
    frontiers = read(reach / "reach_frontier.csv")
    assert {int(r["K"]) for r in frontiers} == set(selected) == set(range(14, 24))
    assert len(frontiers) == 10
    scenario_checks = 0
    for row in frontiers:
        k = int(row["K"])
        choices = selected[k]
        assert len(choices) == len({r["country"] for r in choices}) == 23
        assert {r["country"] for r in choices} == countries
        assert sum(int(r["positive"]) for r in choices) == k
        assert {float(r["rate"]) for r in choices} == RATES
        assert all(national[int(r["id"]), "baseline"] == 0 for r in choices)
        for field in ("E", "C", "T"):
            close(row[field], math.fsum(float(r[field]) for r in choices))
        counts = {scenario: sum(national[int(r["id"]), scenario] for r in choices)
                  for scenario in TRAINING + HELD_OUT}
        for scenario, count in counts.items():
            assert int(row[scenario]) == count
            scenario_checks += 1
        failed_countries = {r["country"] for r in choices
                            if any(national[int(r["id"]), scenario] for scenario in TRAINING)}
        assert int(row["union_training"]) == len(failed_countries)
        assert row["training_countries"] == "|".join(sorted(failed_countries))
        assert row["additional_complements"] == "|".join(sorted(
            r["country"] for r in choices if int(r["positive"]) and r["country"] in zero_countries))
        # With one additional complement, Czechia/Portugal cannot both become
        # positive and neither can Slovakia. Belgium necessarily fails the
        # opposite crop shock when feasible at baseline: hence cap >= 2.
        lower = 2 if k <= 15 else 1
        assert int(row["continuous_lower_bound"]) == int(row["witness_worst"]) == max(counts[s] for s in TRAINING) == lower
    return {
        "status": "verified",
        "scope": "Released records checked against national stress accounts and rational bound records; source matrix is replayed only in Core.",
        "reach_values": list(range(14, 24)),
        "national_policy_records_checked": sum(map(len, selected.values())),
        "aggregate_scenario_counts_checked": scenario_checks,
        "rational_Belgian_exclusion_records": len(exclusions),
        "source_matrix_recomputed_by_this_script": False,
        "worst_failure_frontier": [2, 2, 1, 1, 1, 1, 1, 1, 1, 1],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    result = check(args.data)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("Reach: 10 frontier values, 230 national records and 110 scenario counts verified.")
