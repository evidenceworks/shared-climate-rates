"""Independent extended-precision replay of all candidate safeguards and the fixed-rate lower bound.

Import no optimization or matrix-evaluation code from the research package.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sqlite3

import numpy as np


def read(path):
    with path.open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


def run(database,data,out):
    expected='f82ee0744c2eb30c6b72f5fbc993a42645ebb09264917f9b940198a02c36497d'
    assert hashlib.sha256(database.read_bytes()).hexdigest()==expected
    out.mkdir(parents=True,exist_ok=True)
    records=read(data/'resistance_candidates.csv')
    selections=read(data/'resistance_selections.csv')
    upper={r['country']:int(r['id']) for r in selections if r['policy']=='interval_cap2'}
    assert len(upper)==23
    by_id={int(r['id']):r for r in records}
    assert sum(float(by_id[i]['beta'])>0 for i in upper.values())==14
    assert {float(by_id[i]['rate']) for i in upper.values()}=={.18,.9482048292535914}
    original={(int(r['id']),r['scenario']):r for r in read(data/'resistance_national.csv')}
    # Integer coefficients below are percentages of each economic component, followed by methane years.
    SHOCKS={'baseline':(0,0,0,0,20),'crop_minus10pct':(-10,0,0,0,20),'crop_plus10pct':(10,0,0,0,20),
            'forest_minus10pct':(0,-10,0,0,20),'forest_plus10pct':(0,10,0,0,20),
            'transition_minus10pct':(0,0,0,-10,20),'transition_plus10pct':(0,0,0,10,20),
            'climate_h10':(0,0,0,0,10),'climate_h30':(0,0,0,0,30),
            'grazing_plus10pct':(0,0,10,0,20),'grazing_minus10pct':(0,0,-10,0,20),
            'crop_minus5_transition_plus5pct':(-5,0,0,5,20)}
    D=np.longdouble
    max_difference=0.; total=0; zero=[]; witness=[]; fewest_ambiguous=None; edge_units=0
    with sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True) as db:
        for country in sorted(upper):
            fields='sdu,scenario_id,biodiversity,net_econ_value,net_ghg_co2e,cropland_value,forestry_value,grazing_value,transition_cost,grazing_methane'
            src=np.asarray(db.execute('SELECT '+fields+' FROM value WHERE country=? ORDER BY sdu,scenario_id',(country,)).fetchall(),dtype=D).reshape(-1,13,10)
            assert np.all(src[:,:,1]==np.arange(13))
            b,e,c,crop,forest,graze,cost,met=(src[:,:,k] for k in range(2,10))
            btarget=(19*b[:,0].sum()+b.max(axis=1).sum())/20
            pairs={(float(r['rate']),float(r['beta'])):int(r['id']) for r in records if r['country']==country}
            for sc,(dc,df,dg,dt,years) in SHOCKS.items():
                en=e+(dc*crop+df*forest+dg*graze-dt*cost)/100
                cn=c+(20-years)*met/1000
                targets=np.array([en[:,0].sum(),btarget,cn[:,0].sum()],dtype=D)
                scale=D('0.0001')*np.maximum(1.,np.max(np.abs(en),axis=1))
                climate=np.maximum(0.,cn-cn[:,0:1])
                tested=dict(pairs)
                if sc in ('baseline','crop_plus10pct'):
                    for lam in (.18,.9482048292535914):tested.setdefault((lam,0.),None)
                for (lam,beta),i in tested.items():
                    pc=D(lam)*climate; pb=D(beta)*b
                    utility=pc+pb+en
                    gap=np.max(utility,axis=1)[:,None]-utility
                    guard=D('256')*np.finfo(D).eps*np.maximum(1.,(abs(pc)+abs(pb)+abs(en)).max(axis=1))
                    left=gap<=(scale-guard)[:,None];right=gap<=(scale+guard)[:,None]
                    assert left.any(axis=1).all()
                    lim=targets-D('1e-8')*np.maximum(1,abs(targets))
                    minima=np.array([np.where(right,z,np.inf).min(axis=1).sum() for z in (en,b,cn)])
                    interior=minima if (left==right).all() else np.array([np.where(left,z,np.inf).min(axis=1).sum() for z in (en,b,cn)])
                    assert np.array_equal(minima<lim,interior<lim),('guard affects classifications',country,lam,beta,sc)
                    edge_units+=int(np.sum((left!=right).any(axis=1)));failure=bool(np.any(minima<lim))
                    row={'country':country,'rate':lam,'beta':beta,'scenario':sc,'failure':int(failure)}
                    for k,v,t in zip(('E','B','C'),minima,targets):
                        row[k+'_margin']=float(v-t)
                    if i is not None:
                        reference=original[i,sc]
                        assert int(reference['failed'])==failure,(i,sc)
                        for k,v in zip(('E','B','C'),minima):
                            diff=abs(v-D(reference[k+'_min']))/max(1.,abs(v));max_difference=max(max_difference,float(diff))
                            assert diff<1e-9,(country,lam,beta,sc,k,float(diff))
                        total+=1
                        if upper[country]==i:witness.append(row)
                    if beta==0. and lam in (.18,.9482048292535914) and sc in ('baseline','crop_plus10pct'):zero.append(row)
    baseline={(r['country'],r['rate']):not r['failure'] for r in zero if r['scenario']=='baseline'}
    assert len(baseline)==46
    forced_positive=sorted(j for j in upper if not any(baseline[j,l] for l in (.18,.9482048292535914)))
    assert len(forced_positive)==14
    forced_zero=sorted(set(upper)-set(forced_positive))
    necessary_failures=sorted(j for j in forced_zero if all(r['failure'] for r in zero if r['country']==j and r['scenario']=='crop_plus10pct' and baseline[j,r['rate']]))
    assert necessary_failures==['Czechia','Portugal']
    counts=[sum(r['failure'] for r in witness if r['scenario']==sc) for sc in SHOCKS]
    assert counts==[0,2,2,0,2,1,2,0,1,1,1,1]
    result={'tested_binary_rates':[.18,.9482048292535914],'database_sha256':expected,
            'countries_forced_positive':forced_positive,'countries_forced_zero_at_K14':forced_zero,
            'necessary_crop_plus_failures':necessary_failures,'upper_count_by_scenario':dict(zip(SHOCKS,counts)),
            'minimax_count_for_fixed_rates_and_continuous_nonnegative_beta':2,'K':14,
            'national_scenario_cells_recomputed':total,'max_relative_minimum_discrepancy':max_difference,
            'unit_evaluations_affected_by_membership_bracket':edge_units,'independent_arithmetic_eps':str(np.finfo(D).eps)}
    write(out/'resistance_zero_certificate.csv',zero)
    write(out/'resistance_upper_certificate.csv',witness)
    (out/'resistance_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--database',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();run(a.database,a.data,a.out)
