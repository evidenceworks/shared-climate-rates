"""Outer coverage bounds and constructive policies for heterogeneous monitoring costs."""
import argparse
import csv
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIGEST = "f82ee0744c2eb30c6b72f5fbc993a42645ebb09264917f9b940198a02c36497d"


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def outer_bounds():
    raw = json.loads((ROOT / "data/sensitivity_v7/results/exact_scenario_intervals.json").read_text())["primary"]
    regions = {name: [(F(a), F(b)) for a, b in pairs] for name, pairs in raw.items()}
    fixed = json.loads((ROOT / "data/fixed_groups/fixed_group_verification.json").read_text())
    cuts = {r["country"]: F(r["climate_cutoff_exact"]) for r in fixed["regional_certificates"]}
    endpoints = sorted({F(0), *cuts.values(), *(end for pairs in regions.values() for pair in pairs for end in pair)})
    probes = sorted({*endpoints, *((a+b)/2 for a, b in zip(endpoints, endpoints[1:])), endpoints[-1]+1})
    covered = {p: {name for name, pairs in regions.items() if any(a <= p <= b for a, b in pairs)} for p in probes}
    lows = [p for p in probes if p < cuts["Belgium"]]
    unions = {frozenset(covered[lo] | covered[hi]) for lo in lows for hi in probes}
    max_any = max(len(mask) for mask in unions)
    max_with_slovenia = max(len(mask) for mask in unions if "Slovenia" in mask)
    fixed_allowed = set()
    for cert in fixed["regional_certificates"]:
        group = set(fixed["fixed_groups"][cert["group"]])
        fixed_allowed.update(set.union(*(covered[p] & group for p in probes if p < cuts[cert["country"]])))
    assert max_any == 9 and max_with_slovenia == 5
    assert fixed_allowed == {"Denmark", "Italy", "Netherlands", "Slovenia"}
    return {"upper_climate_only": max_any, "upper_with_Slovenia_climate_only": max_with_slovenia,
            "fixed_possible_climate_only": sorted(fixed_allowed), "closed_endpoint_outer_bound": True,
            "low_cutoff": str(cuts["Belgium"]), "second_fixed_cutoff":str(cuts["Slovenia"]),
            "rational_probes":len(probes), "two_rate_outer_masks":len(unions)}


def run(database, output):
    if hashlib.sha256(database.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Source matrix digest mismatch")
    output.mkdir(parents=True, exist_ok=True)
    bounds = outer_bounds()
    policies = {(r["architecture"],r["country"]): r for r in records(ROOT/"data/architecture/policies.csv")}
    checks = []
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        for base in records(ROOT/"certificates/Frozen_Baselines.csv"):
            country = base["country"]
            query = "SELECT net_econ_value,biodiversity,net_ghg_co2e FROM value WHERE country=? ORDER BY sdu,scenario_id"
            vals = np.array(db.execute(query, (country,)).fetchall(), dtype=np.longdouble).reshape(-1,13,3)
            e,b,c = np.moveaxis(vals,-1,0)
            floors = np.array([float(base["E0"]),float(base["B0"])+0.05*(float(base["Bmax"])-float(base["B0"])),float(base["C0"])])
            no_si = "free_q4" if country in {"Slovenia","Austria"} else "free_q1"
            for name, arch in (("flexible_with_Slovenia_payment","free_q2"),("flexible_without_Slovenia_payment",no_si),("fixed","fixed_q2")):
                policy = policies[arch,country]
                rate = float(policy["lambda_climate"])
                beta = float(policy["beta_B"])
                gain = np.maximum(c - c[:,[0]], 0)
                u = e + rate*gain + beta*b
                scale = np.maximum(1,abs(e).max(axis=1))
                guard = 32*np.finfo(float).eps*np.maximum(1,(abs(e)+rate*gain+beta*abs(b)).max(axis=1))
                for band in (0.,1e-6,1e-4):
                    admitted = u.max(axis=1)[:,None]-u <= (guard+band*scale)[:,None]
                    lower = np.array([np.where(admitted,x,np.inf).min(axis=1).sum() for x in (e,b,c)])
                    margin = (lower-floors)/np.maximum(1,abs(floors))
                    assert np.all(margin >= -1e-8)
                    checks.append(dict(policy=name,country=country,climate_rate=rate,beta=beta,band=band,
                                       E_min=float(lower[0]),B_min=float(lower[1]),C20_min=float(lower[2]),
                                       smallest_scaled_slack=float(min(margin))))
    witnesses = []
    for name in sorted({r["policy"] for r in checks}):
        rows = [r for r in checks if r["policy"] == name and r["band"] == 0]
        active = [r["country"] for r in rows if r["beta"]>0]
        assert len(rows)==23 and len({r["climate_rate"] for r in rows})==2
        witnesses.append(dict(policy=name,K=len(active),other_complements=len(set(active)-{"Slovenia"}),
                              slovenian_complement=int("Slovenia" in active)))
    assert {(r["other_complements"],r["slovenian_complement"]) for r in witnesses}=={(13,1),(18,0),(19,0)}
    bounds["witnesses"]=witnesses
    write_table(output/"country_checks.csv",checks)
    write_table(output/"cost_lines.csv",witnesses)
    (output/"coverage_bounds.json").write_text(json.dumps(bounds,indent=2)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    run(args.database,args.output)
