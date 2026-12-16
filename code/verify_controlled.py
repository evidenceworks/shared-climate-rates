"""Independent SQL/extended-precision replay and integer-program comparison of the two-rate experiments."""
import argparse
import csv
from collections import defaultdict
from fractions import Fraction as Q
import hashlib
import json
import math
from pathlib import Path
import sqlite3

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def close(x,y):
    if not math.isclose(float(x),float(y),rel_tol=1e-12,abs_tol=1e-4):
        raise AssertionError((x,y))


def candidate_replay(repository,database,out):
    base={r["country"]: r for r in read(repository/"certificates/Frozen_Baselines.csv")}
    accounts={(r["country"],float(r["rate"]),float(r["beta"])):r for r in read(out/"candidate_accounts.csv")}
    betas=defaultdict(set)
    for path in ["certificates/price_groups.csv","certificates/policies.csv",
                 "certificates/safeguard_frontier_policies.csv","data/fixed_groups/fixed_group_policies.csv"]:
        for r in read(repository/path):
            if path=="certificates/policies.csv" and (r["climate"]!="positive" or r["bio"]!="level"):
                continue
            if float(r["beta_B"])>0:
                betas[r["country"]].add(float(r["beta_B"]))
    total,verified=0,0
    with sqlite3.connect(database.resolve().as_uri()+"?mode=ro",uri=True) as db:
        for country,ref in base.items():
            pos=sorted(betas[country])
            menu=set(pos)|{0.,pos[0]/2,pos[-1]*2}|{math.sqrt(pos[i]*pos[i+1]) for i in range(len(pos)-1)}
            raw=np.asarray(db.execute("select net_econ_value,biodiversity,net_ghg_co2e from value where country=? order by sdu,scenario_id",(country,)).fetchall()).reshape(-1,13,3)
            gain=np.maximum(raw[:,:,2]-raw[:,[0],2],0).astype(np.longdouble)
            e,b,c=(raw[:,:,j].astype(np.longdouble) for j in range(3))
            target=np.array([float(ref["E0"]),float(ref["B0"])+.05*(float(ref["Bmax"])-float(ref["B0"])),float(ref["C0"])])
            for rate in sorted({k[1] for k in accounts}):
                for beta in sorted(menu):
                    total+=1
                    pc=np.longdouble(rate)*gain; pb=np.longdouble(beta)*b
                    utility=e+pc+pb
                    gap=utility.max(axis=1)[:,None]-utility
                    tol=1e-4*np.maximum(1,abs(e).max(axis=1))+32*np.finfo(float).eps*np.maximum(1,(abs(e)+abs(pc)+abs(pb)).max(axis=1))
                    mask=gap<=tol[:,None]
                    floors=np.array([np.where(mask,v,np.inf).min(axis=1).sum(dtype=np.longdouble) for v in (e,b,c)])
                    compliant=(floors >= target-1e-8*np.maximum(1,abs(target))).all()
                    key=country,rate,beta
                    assert compliant == (key in accounts),key
                    if not compliant:
                        continue
                    verified+=1
                    rec=accounts[key]; s=np.argmax(utility,axis=1).astype("<i2")
                    # Refine all arithmetic-near maximal actions using the exact stored binary coefficients.
                    near=gap <= (64*np.finfo(np.longdouble).eps*np.maximum(1,(abs(e)+abs(pc)+abs(pb)).max(axis=1)))[:,None]
                    for i in np.flatnonzero(near.sum(axis=1)>1):
                        ix=np.flatnonzero(near[i])
                        if np.all(raw[i,ix] == raw[i,ix[0]]) and np.all(gain[i,ix]==gain[i,ix[0]]):
                            s[i]=ix[0];continue
                        vals=[Q(float(e[i,j]))+Q(rate)*Q(float(gain[i,j]))+Q(beta)*Q(float(b[i,j])) for j in ix]
                        s[i]=ix[vals.index(max(vals))]
                    assert hashlib.sha256(s.tobytes()).hexdigest()==rec["assignment"],key
                    ii=np.arange(len(s))
                    for f,val in zip(("Emin","Bmin","Cmin"),floors):
                        close(rec[f],val)
                    for f,val in (("E",e),("B",b),("C",c),("transfer",pc+pb)):
                        close(rec[f],val[ii,s].sum(dtype=np.longdouble))
    return total,verified


def optimization_checks(out):
    candidates=read(out/"candidate_accounts.csv");idx={int(r["id"]):r for r in candidates}
    selected=defaultdict(list)
    for r in read(out/"chosen_policies.csv"):
        selected[int(r["test_id"])].append(int(r["id"]))
    countries=sorted({r["country"] for r in candidates})
    cache={};checks=0;feasible_count=0;infeasible=0
    for test in read(out/"comparisons.csv"):
        lo,hi=float(test["lower"]),float(test["upper"])
        target=test["target"];regime=test["regime"]; candidates_in=[]
        for r in candidates:
            l=float(r["rate"]); anchor=idx[int(r["anchor_id"])]
            if l not in (lo,hi): continue
            cee=bool(int(r["cee"]))
            if regime=="cee_lower" and l!=(lo if cee else hi):continue
            if regime in ("cee_higher","fixed_membership_status") and l!=(hi if cee else lo):continue
            if regime in ("fixed_membership_status","free_fixed_status") and r["positive"]!=anchor["positive"]:continue
            if target=="guaranteed_anchor" and any(float(r[f])<float(anchor[f])-1e-8*max(1,abs(float(anchor[f]))) for f in ("Bmin","Cmin")):continue
            if target=="canonical_band" and any(abs(float(r[f])-float(anchor[f]))>1e-10*max(1,abs(float(anchor[f]))) for f in ("B","C")):continue
            if target=="same_allocation" and r["assignment"]!=anchor["assignment"]:continue
            candidates_in.append(r)
        ids=tuple(int(r["id"]) for r in candidates_in)
        ct={r["country"] for r in candidates_in}; n=len(ids)
        if len(ct)!=len(countries):
            assert test["status"]=="no_menu_policy"
            infeasible+=1;continue
        pos=np.array([int(r["positive"]) for r in candidates_in])
        con=np.stack([[r["country"]==c for r in candidates_in] for c in countries]+
                     [[float(r["rate"])==l for r in candidates_in] for l in (lo,hi)]+[pos]).astype(float)
        def solve(cost, bounds):
            lower=np.r_[np.ones(25),bounds[0]]
            upper=np.r_[np.ones(23),[np.inf]*2,bounds[1]]
            return milp(cost,integrality=np.ones(n),constraints=LinearConstraint(con,lower,upper),bounds=Bounds(0,1),
                        options={"mip_rel_gap":0.0})
        if ids not in cache:
            opt=solve(pos, (0,23))
            cache[ids]=None if opt.status==2 else (round(opt.fun) if opt.success else -1)
        k=cache[ids]
        if k is None:
            assert test["status"]=="no_menu_policy";infeasible+=1;continue
        assert int(test["Kmin"])==k
        bounds={"minimum_K": (k,k), "exact_19":(19,19), "at_most_19":(0,19)}[test["limit"]]
        metric,sign={"floor_E":("Emin",-1),"canonical_E":("E",-1),"min_transfer":("transfer",1)}[test["objective"]]
        coeff=np.array([float(r[metric]) for r in candidates_in])
        # Center by country to suppress solver absolute errors on large base accounts.
        vals={c:min(float(r[metric]) for r in candidates_in if r["country"]==c) for c in countries}
        centered=coeff-np.array([vals[r["country"]] for r in candidates_in])
        key=(ids,bounds,metric)
        if key not in cache:
            res=solve(sign*centered/1e6,bounds)
            assert res.status in (0,2),res.message
            cache[key]=None if res.status==2 else math.fsum(coeff[res.x>.5])
        answer=cache[key]
        if answer is None:
            assert test["status"]=="no_menu_policy";infeasible+=1;continue
        feasible_count+=1
        close(test[metric],answer)
        witnesses=selected[int(test["test_id"])]
        assert set(witnesses)<=set(ids) and len({idx[i]["country"] for i in witnesses})==23
        assert {float(idx[i]["rate"]) for i in witnesses}=={lo,hi}
        assert sum(int(idx[i]["positive"]) for i in witnesses)==int(test["K"])
        for f in ("E","Emin","C","transfer"):
            close(math.fsum(float(idx[i][f]) for i in witnesses),test[f])
        checks+=1
    return dict(feasible_comparisons=feasible_count,infeasible_comparisons=infeasible,verified_witness_sums=checks,
                distinct_milp_problems=len(cache))


def main(repository,database,out,output):
    att,verified=candidate_replay(repository,database,out)
    summary=optimization_checks(out)
    result=dict(screened_country_coefficients=att,matched_feasible_accounts=verified,
                independently_replayed_matrix_sha256=hashlib.sha256(database.read_bytes()).hexdigest(),**summary)
    output.write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("database","results","output"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--repository",type=Path,default=Path(__file__).resolve().parents[1])
    a=p.parse_args()
    main(a.repository,a.database,a.results,a.output)
