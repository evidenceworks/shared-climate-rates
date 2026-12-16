"""Verify the Slovenian monitoring frontier using interval intersections and existing source accounts."""
import argparse
import csv
from fractions import Fraction as F
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def evaluate(data):
    intervals = json.loads((data / "sensitivity_v7/results/exact_scenario_intervals.json").read_text())["primary"]
    regions = {j: [(F(a), F(b)) for a,b in ii] for j,ii in intervals.items()}
    low = (F(0),F(269,1000))
    def intersects(left,right):
        return max(left[0],right[0]) <= min(left[1],right[1])
    assert not any(intersects(low, pair) for pair in regions["Slovenia"])
    low_countries={j for j,ii in regions.items() if any(intersects(low, p) for p in ii)}
    high_countries={j for j,ii in regions.items()
                    if any(intersects(p,si) for p in ii for si in regions["Slovenia"])}
    possible=low_countries|high_countries
    assert possible=={"Austria","Denmark","Italy","Netherlands","Slovenia"}
    cases=rows(data / "weighted_costs/country_checks.csv")
    archived=rows(data / "architecture/response_accounts.csv")
    by_key={(r["country"],float(r["lambda_climate"]),float(r["beta_B"]),float(r["response_band"])):r for r in archived}
    largest={k:0. for k in ("E_min","B_min","C20_min")}
    signatures=set()
    for r in cases:
        key=(r["country"],float(r["climate_rate"]),float(r["beta"]),float(r["band"]))
        signatures.add((r["policy"],r["country"],key[-1]))
        prev=by_key[key]
        assert prev["compliant"]=="True"
        for k in largest:
            err=abs(float(r[k])-float(prev[k]))
            largest[k]=max(largest[k],err)
            assert err < 1e-12*max(1,abs(float(prev[k]))), (key,k,err)
    assert len(signatures)==len(cases)==207
    for selected in ("fixed","flexible_with_Slovenia_payment","flexible_without_Slovenia_payment"):
        subset=[r for r in cases if r["policy"]==selected and float(r["band"])==0]
        assert len({float(r["climate_rate"]) for r in subset})==2
        monitor={r["country"] for r in subset if float(r["beta"])>0}
        assert len(monitor)=={"fixed":19,"flexible_with_Slovenia_payment":14,"flexible_without_Slovenia_payment":18}[selected]
    return {"countries_whose_closed_outer_intervals_intersect_low_rate":sorted(low_countries),
            "countries_whose_closed_outer_intervals_intersect_Slovenia":sorted(high_countries),
            "union_upper_coverage_if_Slovenia_climate_only":len(possible),
            "minimum_positive_complements_if_Slovenia_climate_only":23-len(possible),
            "matched_country_policy_band_checks":len(cases),"largest_absolute_floor_difference":largest}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"data")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(evaluate(args.data),indent=2)+"\n")
