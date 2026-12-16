"""Reproduce the two-rate reach–resistance frontier and certify the Belgian exclusion.

Use --database for the reconstructed SQLite input. --data defaults to repository data/resistance.
Run after resistance.py --add-interval and verify_resistance.py, or use the released input tables.
"""
import argparse
import csv
import hashlib
import json
import math
import sqlite3
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from resistance import FIT, TEST, RATES, SHASUM, read, write, finite_search


def binary_integers(values):
    ratios=[float(x).as_integer_ratio() for x in values.flat]
    scale=max(d for n,d in ratios)
    return np.array([n*(scale//d) for n,d in ratios],dtype=object).reshape(values.shape),scale


def possible_exact_winner(intercepts,slopes,candidate,lo,hi):
    """Intersect all pairwise linear half-spaces for one action on the closed interval."""
    low_num,low_den=lo,1
    high=None if hi is None else (hi,1)
    for other in range(len(slopes)):
        tilt=slopes[candidate]-slopes[other]
        gap=intercepts[other]-intercepts[candidate]
        if tilt==0:
            if gap>0:return False
        elif tilt>0:
            if gap*low_den>low_num*tilt:low_num,low_den=gap,tilt
        else:
            n,d=-gap,-tilt
            if high is None or n*high[1]<high[0]*d:high=(n,d)
    return high is None or low_num*high[1]<=high[0]*low_den


def belgian_certificate(database,out):
    with sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True) as db:
        raw=np.array(db.execute("""SELECT net_econ_value,biodiversity,net_ghg_co2e,cropland_value
                  FROM value WHERE country='Belgium' ORDER BY sdu,scenario_id""").fetchall(),dtype=float).reshape(-1,13,4)
    e,de=binary_integers(raw[:,:,0]);b,db=binary_integers(raw[:,:,1]);c,dc=binary_integers(raw[:,:,2]);crop,dcr=binary_integers(raw[:,:,3])
    cases=[(RATES[0],0,250,0,'B'),(RATES[0],250,None,-1,'E'),(RATES[1],0,None,0,'E')]
    output=[]
    for gain_rule in ('exact_subtraction','stored_binary64_subtraction','binary64_gain_and_technology'):
        if gain_rule=='exact_subtraction':
            gain=np.maximum(0,c-c[:,[0]]);dg=dc
        else:
            gain,dg=binary_integers(np.maximum(0,raw[:,:,2]-raw[:,0:1,2]))
        for rate,lo,hi,shock,coordinate in cases:
            n,d=rate.as_integer_ratio()
            scale=math.lcm(de,10*dcr,db,d*dg)
            economic=e*(scale//de)+shock*crop*(scale//(10*dcr))
            if gain_rule=='binary64_gain_and_technology':
                # Replay the floating-point stored policy technology exactly as rational coefficients.
                sampled_e=raw[:,:,0] if shock==0 else raw[:,:,0] - 0.1*raw[:,:,3]
                sampled,sd=binary_integers(sampled_e)
                scale=math.lcm(scale,sd)
                economic=sampled*(scale//sd)
            slope=b*(scale//db)
            intercept=economic+gain*n*(scale//(d*dg))
            outcome=economic if coordinate=='E' else slope
            if coordinate=='E':floor=Fraction(sum(economic[:,0]),scale)
            else:floor=Fraction(19*sum(slope[:,0])+sum(slope.max(axis=1)),20*scale)
            if gain_rule=='binary64_gain_and_technology':
                if coordinate=='E':
                    nominal=math.fsum(sampled_e[:,0])
                else:
                    b0=math.fsum(raw[:,0,1])
                    nominal=b0+.05*(math.fsum(raw[:,:,1].max(axis=1))-b0)
                floor=Fraction(nominal)
            left=intercept+lo*slope
            right=slope if hi is None else intercept+hi*slope
            # A strict utility lead at both endpoints excludes the candidate throughout.
            # On the half-line a strict lead at lo and a weak slope advantage suffice.
            higher_left=left[:,:,None]>left[:,None,:]
            higher_right=right[:,:,None]>=right[:,None,:] if hi is None else right[:,:,None]>right[:,None,:]
            mask=~(higher_left&higher_right).any(axis=1)
            assert mask.any(axis=1).all()
            loose=sum(max(z[m]) for z,m in zip(outcome,mask))
            tight=0
            for i,(a,k,z) in enumerate(zip(intercept,slope,outcome)):
                possible=[s for s in range(13) if possible_exact_winner(a,k,s,lo,hi)]
                assert possible and all(mask[i,s] for s in possible)
                tight+=max(z[s] for s in possible)
            upper=Fraction(loose,scale); upper2=Fraction(tight,scale)
            effective=floor-max(1,abs(floor))*Fraction(1,100000000)
            assert upper2<=upper<effective
            output.append(dict(rate=rate,beta_lower=lo,beta_upper='infinity' if hi is None else hi,
                               climate_gain_arithmetic=gain_rule,technology='baseline' if shock==0 else 'crop_minus10pct',
                               coordinate=coordinate,floor=float(floor),dominance_upper=float(upper),envelope_upper=float(upper2),
                               dominance_shortfall=float(floor-upper),envelope_shortfall=float(floor-upper2),
                               floor_fraction=str(floor),dominance_upper_fraction=str(upper),envelope_upper_fraction=str(upper2)))
    write(out/'belgium_exclusion.csv',output)


def milp_check(rows,f,k,cap,ids):
    countries=sorted({r['country'] for r in rows})
    arr=np.array([[r['country']==j for r in rows] for j in countries]+[[r['positive'] for r in rows],
                 [r['rate']==RATES[0] for r in rows]]+[list(vec) for vec in zip(*(f[r['id']] for r in rows))],dtype=float)
    c=np.array([-r['E']/1e9 for r in rows])
    lo=[1]*23+[k,1]+[-np.inf]*8
    for budget in (cap-1,cap):
        hi=[1]*23+[k,22]+[budget]*8
        w=milp(c,integrality=np.ones(len(c)),bounds=Bounds(0,1),constraints=LinearConstraint(arr,lo,hi),options={'mip_rel_gap':0})
        if budget==cap-1:assert w.status==2
        else:assert w.success and abs(-w.fun*1e9-sum(r['E'] for r in rows if r['id'] in ids))<.2


def run(database,data,out):
    assert hashlib.sha256(database.read_bytes()).hexdigest()==SHASUM
    out.mkdir(parents=True,exist_ok=True)
    belgian_certificate(database,out)
    rows=[dict(id=int(r['id']),country=r['country'],rate=float(r['rate']),beta=float(r['beta']),positive=int(r['positive']),
               E=float(r['E']),C=float(r['C']),T=float(r['T'])) for r in read(data/'resistance_candidates.csv') if int(r['id'])>=0]
    lookup={r['id']:r for r in rows}
    local={(int(r['id']),r['scenario']):int(r['failed']) for r in read(data/'resistance_national.csv')}
    verified=read(data/'resistance_zero_certificate.csv')
    check=json.loads((data/'resistance_verification.json').read_text())
    assert check['database_sha256']==SHASUM and check['national_scenario_cells_recomputed']==len(local)
    fixed=set(check['countries_forced_positive'])
    zeros=set(check['countries_forced_zero_at_K14'])
    assert len(fixed)==14 and len(zeros)==9
    zero_ok={(r['country'],float(r['rate'])) for r in verified if r['scenario']=='baseline' and int(r['failure'])==0}
    assert sorted(j for j in zeros if all(int(r['failure'])==1 for r in verified
           if r['country']==j and r['scenario']=='crop_plus10pct' and (j,float(r['rate'])) in zero_ok))==['Czechia','Portugal']
    slovak=[r for r in rows if r['country']=='Slovakia' and r['beta']==0.]
    assert {r['rate'] for r in slovak}=={l for j,l in zero_ok if j=='Slovakia'}=={RATES[1]}
    assert all(local[r['id'],'crop_minus10pct']==1 for r in slovak)
    f={r['id']:tuple(local[r['id'],s] for s in FIT) for r in rows}
    descriptors=[];selections=[]
    for k in range(14,24):
        cap=2 if k<=15 else 1
        ids,visits=finite_search(rows,f,cap,target_k=k)
        assert ids is not None
        milp_check(rows,f,k,cap,ids)
        picked=[lookup[i] for i in ids];assert len(picked)==23 and sum(r['positive'] for r in picked)==k
        assert {r['country'] for r in picked}==fixed|zeros and {r['rate'] for r in picked}==set(RATES)
        assert all(local[r['id'],'baseline']==0 for r in picked)
        for r in picked:selections.append({'K':k,**r})
        counts={s:sum(local[i,s] for i in ids) for s in FIT+TEST}
        assert max(counts[s] for s in FIT)==cap
        row=dict(K=k,continuous_lower_bound=cap,witness_worst=cap,finite_menu_size=len(rows),E=math.fsum(r['E'] for r in picked),
                 C=math.fsum(r['C'] for r in picked),T=math.fsum(r['T'] for r in picked),
                 union_training=sum(any(f[i]) for i in ids),training_countries='|'.join(sorted(lookup[i]['country'] for i in ids if any(f[i]))),
                 additional_complements='|'.join(sorted(r['country'] for r in picked if r['positive'] and r['country'] in zeros)),
                 search_nodes=visits,**counts)
        descriptors.append(row)
    write(out/'reach_frontier.csv',descriptors);write(out/'reach_selections.csv',selections)


if __name__ == "__main__":
    import gzip
    import shutil
    import tempfile

    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, help="Optional reconstructed source SQLite")
    parser.add_argument("--data", type=Path, default=root / "data/resistance")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.database is not None:
        run(args.database, args.data, args.out)
    else:
        with tempfile.TemporaryDirectory(prefix="land_use_coefficients_") as temporary:
            compressed = Path(temporary) / "matrix.gz"
            matrix = Path(temporary) / "matrix.sqlite"
            with compressed.open("wb") as target:
                for part in sorted((root / "inputs").glob("eu23_coefficients.sqlite.gz.part*")):
                    with part.open("rb") as source:
                        shutil.copyfileobj(source, target)
            with gzip.open(compressed, "rb") as source, matrix.open("wb") as target:
                shutil.copyfileobj(source, target)
            run(matrix, args.data, args.out)
