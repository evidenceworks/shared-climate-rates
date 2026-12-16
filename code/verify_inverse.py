"""Audit each inverse implementation certificate independently against the source matrix."""
import argparse
import csv
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import sqlite3

import numpy as np


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def num(value):
    return Fraction(float(value))


def close(left,right):
    assert math.isclose(float(left),float(right),rel_tol=2e-13,abs_tol=1e-4),(left,right)


def run(repository,database,out,output):
    intervals=read(out/"inverse_intervals.csv")
    deviations=defaultdict(list)
    for r in read(out/"inverse_deviations.csv"):
        deviations[r["option_id"]].append(r)
    anchor = np.load(repository/"data/architecture/canonical_assignments.npz")
    targets={r["country"]: r for r in read(repository/"certificates/Frozen_Baselines.csv")}
    anchor_floors={r["country"]:r for r in read(repository/"data/architecture/response_accounts.csv")
                   if r["architecture"]=="fixed_q2" and float(r["response_band"])==1e-4}
    floor_checks={(r["option_id"],float(r["band"])):r for r in read(out/"inverse_floors.csv")}
    exclusions=Counter();sums=[Fraction() for _ in range(3)];nchanges=nfloors=0;sum_units=0;beta0=beta_pos=0
    with sqlite3.connect(database.resolve().as_uri()+"?mode=ro",uri=True) as db:
        for country in sorted(targets):
            raw=np.asarray(db.execute("select sdu,net_econ_value,biodiversity,net_ghg_co2e from value where country=? order by sdu,scenario_id",(country,)).fetchall()).reshape(-1,13,4)
            e,b,c=(raw[:,:,j] for j in (1,2,3))
            gain=np.maximum(c-c[:,[0]],0)
            s=anchor["fixed_q2__"+country]
            idx={int(x):i for i,x in enumerate(raw[:,0,0])}
            ii=np.arange(len(s)); sum_units+=len(s)
            aq=sum(map(num,gain[ii,s]),Fraction())
            bq=sum(map(num,b[ii,s]),Fraction())
            assert bq>0
            values={"E":e,"B":b,"C":c}
            base=anchor_floors[country]
            t={"E":float(targets[country]["E0"]),"B":float(base["B_min"]),"C":float(base["C20_min"])}
            eco = {k:v-1e-8*max(1,abs(v)) for k,v in t.items()}
            for r in (r for r in intervals if r["country"]==country):
                lam=num(r["rate"]); option=r["id"]
                def compare(place):
                    u,alt=map(int,place.split("/"));i=idx[u];a=s[i]
                    return (num(e[i,alt])-num(e[i,a])+lam*(num(gain[i,alt])-num(gain[i,a])),
                            num(b[i,a])-num(b[i,alt]))
                if r["exclusion"]=="parallel_dominance":
                    rhs,den=compare(r["lower_sdu_competitor"])
                    assert den==0 and rhs>0
                    exclusions["parallel_dominance"]+=1
                    continue
                lo=Fraction(r["lower_beta_fraction"])
                hi=Fraction(r["upper_beta_fraction"]) if r["upper_beta_fraction"] else None
                if r["lower_sdu_competitor"]=="nonnegative":
                    assert lo==0
                else:
                    rhs,den=compare(r["lower_sdu_competitor"])
                    assert den>0 and rhs/den==lo
                if hi is not None:
                    rhs,den=compare(r["upper_sdu_competitor"])
                    assert den<0 and rhs/den==hi
                if r["exclusion"]:
                    assert r["exclusion"]=="inconsistent_bounds" and hi<lo
                    exclusions["inconsistent_bounds"]+=1
                    continue
                assert int(r["original_rate"])==1
                beta=num(r["feasible_beta"]);high=Fraction(r["safeguard_lower_fraction"])
                assert lo<=high<=beta and (hi is None or beta<=hi)
                assert (float(r["anchor_beta"])>0)==(beta>0)
                if beta>0:
                    assert lo>0
                    beta_pos+=1
                else:
                    beta0+=1
                if r["excluded_coordinate"]:
                    key=r["excluded_coordinate"];v=values[key]
                    actual=sum(map(num,v[ii,s]),Fraction())
                    for dev in deviations[option]:
                        i=idx[int(dev["sdu"])];al=int(dev["alternative"])
                        assert dev["coordinate"]==key and int(dev["anchor_action"])==s[i]
                        rhs,den=compare(f'{dev["sdu"]}/{al}')
                        # Gap of specified anchor from the deviation, conditional on anchor implementation.
                        bound=num(1e-4)*num(max(1,abs(e[i,:]).max()))
                        assert max(-rhs+den*lo,-rhs+den*high)<=bound
                        actual+=num(v[i,al])-num(v[i,s[i]])
                        nchanges+=1
                    assert actual<num(eco[key]);assert float(actual)<eco[key]
                else:
                    assert high==lo
                for j,amount in enumerate((num(r["anchor_rate"])*aq+num(r["anchor_beta"])*bq,
                                           lam*aq+high*bq,lam*aq+beta*bq)):
                    close(amount,r[("original_payment","payment_lower","payment_upper")[j]])
                    sums[j]+=amount
                # Check that every unit has exactly the reported canonical action.
                ld=np.longdouble
                pay=e.astype(ld)+ld(float(lam))*gain.astype(ld)+ld(float(beta))*b.astype(ld)
                dif=pay.max(axis=1)[:,None]-pay
                guard=128*np.finfo(ld).eps*np.maximum(1,(abs(e)+abs(float(lam)*gain)+abs(float(beta)*b)).max(axis=1))
                near=dif<=guard[:,None]
                assert np.all(near[ii,s])
                for i in np.flatnonzero(near.sum(axis=1)>1):
                    alt=np.flatnonzero(near[i])
                    scores=[num(e[i,a])+lam*num(gain[i,a])+beta*num(b[i,a]) for a in alt]
                    assert s[i]==alt[scores.index(max(scores))]
                pc=float(lam)*gain;pb=float(beta)*b;pay64=e+pc+pb
                eps=32*np.finfo(float).eps*np.maximum(1,(abs(e)+abs(pc)+abs(pb)).max(axis=1))
                for band in (0.,1e-6,1e-4):
                    mask=pay64.max(axis=1)[:,None]-pay64<= (band*np.maximum(1,abs(e).max(axis=1))+eps)[:,None]
                    rr=floor_checks[option,band]
                    for key,v in values.items():
                        amount=math.fsum(np.min(np.where(mask,v,np.inf),axis=1))
                        close(amount,rr[{"E":"E_min","B":"B_min","C":"C_min"}[key]])
                        assert amount>=eco[key]
                    nfloors+=1
    assert sum(exclusions.values())==23 and beta_pos==19 and beta0==4
    for r in read(out/"inverse_summary.csv"):
        if r["regime"] in ("free","fixed"):
            for key,amount in zip(("original_payment","payment_lower","payment_upper"),sums):
                close(amount,r[key])
            close(sums[2]-sums[1],r["payment_gap"])
        else:
            assert r["regime"]=="reversed" and r["payment_upper"]==""
    result=dict(source_sha256=hashlib.sha256(database.read_bytes()).hexdigest(),alternate_rate_exclusions=dict(exclusions),
                strictly_positive_necessary_country_coefficients=beta_pos,zero_coefficient_witnesses=beta0,
                verified_canonical_units=sum_units, country_band_combinations=nfloors,
                adverse_unit_actions_verified=nchanges, lower_saving=float(sums[0]-sums[2]),
                upper_saving=float(sums[0]-sums[1]),remaining_gap=float(sums[2]-sums[1]))
    output.write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("database","results","output"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--repository",type=Path,default=Path(__file__).resolve().parents[1])
    a=p.parse_args()
    run(a.repository,a.database,a.results,a.output)
