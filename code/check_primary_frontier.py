"""Cross-check primary complement counts by unpruned union enumeration and source replay.

Coverage uses rational open-cell records. Regional ceilings are independently
rebuilt from strict pairwise dominance. Feasibility is checked on every
source action with extended-precision utility comparisons.
"""

import argparse
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SHA = "f82ee0744c2eb30c6b72f5fbc993a42645ebb09264917f9b940198a02c36497d"
CUTOFFS = {"Belgium": Fraction(269, 1000), "Slovenia": Fraction(2520086288011463, 3632588777198715)}


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def coverage(records, countries, ceiling, max_q):
    intervals = {
        index: [(Fraction(lo), None if hi is None else Fraction(hi)) for lo, hi in records[name]]
        for index, name in enumerate(countries)
    }
    endpoints = {Fraction(0), ceiling}
    for pairs in intervals.values():
        for pair in pairs:
            endpoints.update(value for value in pair if value is not None)
    boundaries = sorted(endpoints)
    cells = []
    for left, right in zip(boundaries, boundaries[1:] + [None]):
        point = left + 1 if right is None else (left + right) / 2
        mask = sum(1 << i for i, pairs in intervals.items()
                   if any(lo < point and (hi is None or point < hi) for lo,hi in pairs))
        cells.append((point < ceiling, mask))
    # Retain ALL reachable sets, including sets dominated in cardinality or by inclusion.
    # Initial location below the ceiling can represent the low rate in any feasible portfolio.
    reachable = {m for low, m in cells if low}
    masks = {m for _, m in cells}
    output = []
    for q in range(1, max_q + 1):
        output.append({"q": q, "reachable_unions": len(reachable),
                       "maximum_coverage": max(u.bit_count() for u in reachable)})
        if q < max_q:
            reachable = {u | m for u in reachable for m in masks}
    return output


def upper_at_cutoff(e, b, gain, cutoff, e0):
    upper = Fraction(0)
    removed = 0
    for eu, bu, gu in zip(e, b, gain):
        # A rate at least cutoff and a nonnegative B payment preserve this strict dominance.
        ev, bv, gv = [[Fraction(float(v)) for v in column] for column in (eu, bu, gu)]
        at_cutoff = [v + cutoff*g for v,g in zip(ev,gv)]
        keep = [s for s in range(len(ev))
                if not any(gv[t] >= gv[s] and bv[t] >= bv[s] and at_cutoff[t] > at_cutoff[s]
                           for t in range(len(ev)))]
        upper += max(ev[s] for s in keep)
        removed += len(ev) - len(keep)
    target=Fraction(float(e0))
    floor = target - max(1, abs(target)) / 100_000_000
    if upper >= floor:
        raise ValueError("The regional exclusion has no positive shortfall.")
    return {"upper_E": str(upper), "effective_E_floor": str(floor),
            "positive_shortfall": float(floor - upper), "removed_actions": removed}


def run(intervals_path, database=None):
    records = json.loads(intervals_path.read_text())["primary"]
    baselines = read_csv(ROOT / "certificates/Frozen_Baselines.csv")
    countries = sorted(records)
    cs = [r["country"] for r in baselines if r["cee11"].lower() == "true"]
    groups = {"Slovenia": sorted(cs), "Belgium": [j for j in countries if j not in cs]}
    primary = coverage(records, countries, CUTOFFS["Belgium"], 7)
    restricted = {a: coverage(records, members, CUTOFFS[a], 1)[0] for a,members in groups.items()}
    lower = [len(countries) - r["maximum_coverage"] for r in primary]
    fixed_lower = len(countries) - sum(r["maximum_coverage"] for r in restricted.values())
    policies=read_csv(ROOT/"data/architecture/policies.csv")
    architectures = [f"free_q{q}" for q in range(1,8)] + ["fixed_q2"]
    for arch,count in zip(architectures,lower + [fixed_lower]):
        p=[r for r in policies if r["architecture"]==arch]
        assert len(p)==len(countries) and len({r["country"] for r in p})==len(countries)
        assert sum(float(r["beta_B"])>0 for r in p)==count
        assert len({float(r["lambda_climate"]) for r in p})<=int(arch[-1])
    report={"free_lower_bounds":lower,"fixed_lower_bound":fixed_lower,"free_cell_unions":primary,
            "fixed_group_cell_unions":restricted,"unit_of_coverage":"national climate-only sets from rational open cells"}
    if database is None:
        return report
    if hashlib.file_digest(database.open("rb"),"sha256").hexdigest()!=SHA:
        raise ValueError("Coefficient digest differs.")
    minimum_margin = np.inf
    n = 0
    anchors = {}
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro",uri=True) as db:
        for record in baselines:
            country=record["country"]
            raw=db.execute("select net_econ_value, biodiversity, net_ghg_co2e from value where country=? order by sdu,scenario_id",(country,)).fetchall()
            e,b,c=np.array(raw,dtype=float).reshape(-1,13,3).transpose(2,0,1)
            assert len(e)==int(record["n_sdu"])
            g = np.maximum(0, c - c[:, :1])
            e0,b0,bmax,c0=(float(record[key]) for key in ("E0","B0","Bmax","C0"))
            if country in CUTOFFS:
                anchors[country]=upper_at_cutoff(e,b,g,CUTOFFS[country],e0)
            v=(e.astype(np.longdouble),b.astype(np.longdouble),c.astype(np.longdouble))
            target=np.array([e0,b0+.05*(bmax-b0),c0],dtype=np.longdouble)
            scale=np.maximum(1,np.abs(v[0]).max(axis=1))
            for p in (r for r in policies if r["country"]==country and r["architecture"] in architectures):
                lam=np.longdouble(float(p["lambda_climate"]))
                beta=np.longdouble(float(p["beta_B"]))
                carbon_pay=lam*g.astype(np.longdouble)
                biodiversity_pay=beta*v[1]
                pay=v[0]+carbon_pay+biodiversity_pay
                # Retain at least the published binary64 roundoff allowance.
                guard=32*np.finfo(float).eps*np.maximum(1,(abs(v[0])+abs(carbon_pay)+abs(biodiversity_pay)).max(axis=1))
                gap = pay.max(axis=1)[:,None]-pay
                for band in [0.,1e-6,1e-4]:
                    a=gap <= (band*scale+guard)[:,None]
                    minima=np.array([np.where(a,col,np.inf).min(axis=1).sum(dtype=np.longdouble) for col in v])
                    margin=float(np.min((minima-target)/np.maximum(1,abs(target))))
                    if margin < -1e-8:
                        raise AssertionError((p["architecture"],country,band,margin))
                    minimum_margin=min(minimum_margin,margin)
                    n+=1
    report.update({"source_sha256":SHA,"source_policy_band_checks":n,
                   "minimum_normalized_margin":minimum_margin,"regional_exclusion_certificates":anchors,
                   "precision_bits":int(np.finfo(np.longdouble).nmant+1)})
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intervals",type=Path,default=ROOT/"data/sensitivity_v7/results/exact_scenario_intervals.json")
    parser.add_argument("--database",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(run(args.intervals,args.database),indent=2)+"\n")
