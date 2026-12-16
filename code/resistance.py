"""Reevaluate two-rate policy menus on the original land-use decision matrix.

Use --repo to locate the released inputs and --database for a reconstructed database.
With --solve-only, optimize the saved candidate accounts without opening the database.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import sqlite3
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


FIT = ('crop_minus10pct', 'crop_plus10pct', 'forest_minus10pct', 'forest_plus10pct',
       'transition_minus10pct', 'transition_plus10pct', 'climate_h10', 'climate_h30')
TEST = ('grazing_plus10pct', 'grazing_minus10pct', 'crop_minus5_transition_plus5pct')
RATES = (0.18, 0.9482048292535914)
FOCUS = ('Belgium', 'Estonia', 'Germany', 'Latvia')
SHASUM = 'f82ee0744c2eb30c6b72f5fbc993a42645ebb09264917f9b940198a02c36497d'
KEYS = ('E', 'B', 'C')


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def variants(a):
    e,b,c,forest,grazing,methane,crop,transition = a
    combinations = [(e,c), (e-.1*crop,c), (e+.1*crop,c), (e-.1*forest,c),
                    (e+.1*forest,c), (e+.1*transition,c), (e-.1*transition,c),
                    (e,c+.01*methane), (e,c-.01*methane), (e+.1*grazing,c),
                    (e-.1*grazing,c), (e-.05*crop-.05*transition,c)]
    target_b = math.fsum(b[:,0]) + .05*(math.fsum(b.max(1))-math.fsum(b[:,0]))
    for name,(ec,cl) in zip(('baseline',)+FIT+TEST, combinations):
        gains = np.maximum(0., cl-cl[:,[0]])
        scale = np.maximum(1.,np.max(np.abs(ec),axis=1))
        yield name, (ec,b,cl,gains,scale,(math.fsum(ec[:,0]),target_b,math.fsum(cl[:,0])))


def evaluate(v, lam, beta, nominal=False):
    e,b,c,gain,scale,targets = v
    payments = lam*gain+beta*b
    payoff = e+payments
    guard = 64*np.finfo(float).eps*np.maximum(1., (np.abs(e)+abs(lam)*gain+abs(beta)*np.abs(b)).max(1))
    gaps = payoff.max(axis=1)[:,None]-payoff
    admitted = gaps<= (1e-4*scale+guard)[:,None]
    minima = [math.fsum(np.min(np.where(admitted,x,np.inf),axis=1)) for x in (e,b,c)]
    out = {'failed':int(any(m<t-1e-8*max(1.,abs(t)) for m,t in zip(minima,targets)))}
    for key,m,t in zip(KEYS,minima,targets):
        out.update({key+'_min':m,key+'_floor':t,key+'_slack':m-t,
                    key+'_deficit':max(0.,t-m),key+'_relative':max(0.,t-m)/max(1.,abs(t))})
    if nominal and not out['failed']:
        near = gaps<=guard[:,None]
        chosen = np.argmax(payoff,axis=1)
        for i in np.flatnonzero(near.sum(1)>1):
            inds = np.flatnonzero(near[i]); first = inds[0]
            if all(np.all(x[i,inds]==x[i,first]) for x in (e,gain,b)):
                chosen[i]=first
                continue
            def objective(s):
                return Fraction(float(e[i,s])) + Fraction(lam)*Fraction(float(gain[i,s])) + Fraction(beta)*Fraction(float(b[i,s]))
            chosen[i]=max(inds,key=objective)
        ix=(np.arange(len(chosen)),chosen)
        out['canonical']=(math.fsum(e[ix]),math.fsum(c[ix]),math.fsum(payments[ix]))
    return out


def evaluate_matrix(repo, database, outdir, add_interval=False):
    with database.open('rb') as f:
        h=hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()
    if h!=SHASUM: raise ValueError('Database digest differs from the frozen source')
    initial=read(repo/'data/architecture/secondary_candidates.csv')
    policies=read(repo/'data/architecture/policies.csv')
    next_id=len(initial)
    scores=[]; details=[]; validation=[]; external_id=-1
    with sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True) as db:
        for country in sorted({r['country'] for r in initial}):
            query="""SELECT net_econ_value,biodiversity,net_ghg_co2e,forestry_value,grazing_value,
                     grazing_methane,cropland_value,transition_cost FROM value WHERE country=? ORDER BY sdu,scenario_id"""
            a=np.array(db.execute(query,(country,)).fetchall()).reshape(-1,13,8).transpose(2,0,1).copy()
            vs=dict(variants(a))
            orig={(float(r['lambda_climate']),float(r['beta_B'])):r for r in initial if r['country']==country}
            national=[r for r in policies if r['country']==country]
            grid=set(orig)
            if country in FOCUS:
                anchors=sorted({float(r['beta_B']) for r in national if float(r['beta_B'])>0})
                zeros_and_anchors=[0.,*anchors]
                betas=set(zeros_and_anchors)|set(np.geomspace(anchors[0]/4,anchors[-1]*4,33))
                for left,right in zip(zeros_and_anchors,zeros_and_anchors[1:]):
                    betas.update(left+(right-left)*i/8 for i in range(1,8))
                grid.update(itertools.product(RATES,betas))
            extra=set(itertools.product(RATES,range(300,401))) - grid if add_interval and country=='Belgium' else set()
            external={(float(r['lambda_climate']),float(r['beta_B'])) for r in national}
            for lam,beta in sorted(grid|external|extra|set(itertools.product(RATES,[0.]))):
                spec=(lam,beta)
                nominal=evaluate(vs['baseline'],lam,beta,True)
                if spec in orig and nominal['failed']:raise ValueError(('archived candidate rejected',country,spec))
                if spec in grid or spec in extra or (beta==0. and lam in RATES):
                    validation.append({'country':country,'rate':lam,'beta':beta,'baseline_pass':1-nominal['failed'],'old':int(spec in orig),'interval':int(spec in extra)})
                if nominal['failed']:continue
                if spec in orig:
                    ref=orig[spec];i=int(ref['candidate_id'])
                    match=[float(ref[k]) for k in ('E_canonical','C20_canonical','net_transfer')]
                    if not np.allclose(nominal['canonical'],match,rtol=1e-13,atol=1e-5):raise ValueError(('account mismatch',i))
                elif spec in grid:
                    i=next_id;next_id+=1
                elif spec in extra:
                    i=10000+2*(int(beta)-300)+RATES.index(lam)
                else:
                    i=external_id;external_id-=1
                ecan,ccan,tcan=nominal.pop('canonical')
                scores.append(dict(id=i,country=country,rate=lam,beta=beta,positive=int(beta>0),E=ecan,C=ccan,T=tcan,
                                   architectures='|'.join(r['architecture'] for r in national if (float(r['lambda_climate']),float(r['beta_B']))==spec)))
                for sc,v in vs.items():
                    d=nominal if sc=='baseline' else evaluate(v,lam,beta)
                    details.append(dict(id=i,country=country,scenario=sc,**d))
    write(outdir/'resistance_grid.csv',validation)
    write(outdir/'resistance_candidates.csv',sorted(scores,key=lambda r:r['id']))
    write(outdir/'resistance_national.csv',details)


def finite_search(rows, fail, cap, target_k=14, precision=None):
    """Integer branch and bound. The objective uses exact ratios of stored binary country totals.

    Equal states retain the best objective. An upper bound sums remaining unrestricted national
    maxima. Componentwise suffix minima bound each remaining failure constraint separately.
    """
    country_rows=defaultdict(list)
    for r in rows:country_rows[r['country']].append(r)
    minimum_k=sum(min(r['positive'] for r in opts) for opts in country_rows.values())
    if minimum_k>target_k:return None,0
    if minimum_k==target_k:
        country_rows={j:[r for r in opts if r['positive']==min(s['positive'] for s in opts)] for j,opts in country_rows.items()}
    ratios={r['id']:(float(r['E']).as_integer_ratio() if precision is None else (round(float(r['E'])/precision),1)) for opts in country_rows.values() for r in opts}
    scale=max(d for n,d in ratios.values())
    groups=[]
    for opts in country_rows.values():
        patterns={}
        for r in opts:
            i=r['id']; key=(r['positive'],1<<RATES.index(r['rate']),tuple(fail[i]))
            n,d=ratios[i];candidate=(n*(scale//d),-i)
            if candidate>patterns.get(key,(-10**50,0)):patterns[key]=candidate
        groups.append(sorted([(v,-mi,p,q,f) for (p,q,f),(v,mi) in patterns.items()],reverse=True))
    groups.sort(key=len)
    m=len(groups); dim=len(next(iter(fail.values()))); upper=[0]*(m+1); lower=[[0]*dim for _ in range(m+1)]
    kmin=[0]*(m+1);kmax=[0]*(m+1)
    for pos in reversed(range(m)):
        opts=groups[pos]
        upper[pos]=upper[pos+1]+max(v for v,*_ in opts)
        kmin[pos]=kmin[pos+1]+min(o[2] for o in opts);kmax[pos]=kmax[pos+1]+max(o[2] for o in opts)
        lower[pos]=[lower[pos+1][j]+min(o[4][j] for o in opts) for j in range(dim)]
    best=None; best_ids=None;visits=0;stored={}
    def search(pos,value,k,mask,counts,ids):
        nonlocal best,best_ids,visits
        visits+=1
        if k+kmin[pos]>target_k or k+kmax[pos]<target_k:return
        if best is not None and value+upper[pos]<=best:return
        if any(f+l>cap for f,l in zip(counts,lower[pos])):return
        if pos==m:
            if mask==3:best=value;best_ids=ids
            return
        state=(pos,k,mask,counts)
        if stored.get(state,-10**50)>=value:return
        stored[state]=value
        for v,i,p,rate,f in groups[pos]:
            search(pos+1,value+v,k+p,mask|rate,tuple(x+y for x,y in zip(counts,f)),ids+(i,))
    search(0,0,0,0,(0,)*dim,())
    return (sorted(best_ids) if best_ids is not None else None),visits


def check_milp(rows,fail,cap,ids):
    countries=sorted({r['country'] for r in rows}); n=len(rows)
    A=np.array([[r['country']==j for r in rows] for j in countries]+[[r['positive'] for r in rows],[r['rate']==RATES[0] for r in rows]]).astype(float)
    f=np.array([fail[r['id']] for r in rows]).T
    lo=[1]*len(countries)+[14,1]+[-np.inf]*len(f)
    hi=[1]*len(countries)+[14,len(countries)-1]+[cap]*len(f)
    m=milp(-np.array([r['E']/1e9 for r in rows]),integrality=np.ones(n),bounds=Bounds(0,1),
           constraints=LinearConstraint(np.vstack((A,f)),lo,hi),options={'mip_rel_gap':0})
    if ids is None:
        assert m.status==2,(cap,m.status)
        return 'infeasible'
    assert m.success and abs(-m.fun*1e9-math.fsum(r['E'] for r in rows if r['id'] in ids))<.2,(cap,m.message)
    return 'optimal'


def optimize(outdir):
    rows=[dict(id=int(r['id']),country=r['country'],rate=float(r['rate']),beta=float(r['beta']),positive=int(r['positive']),
               E=float(r['E']),C=float(r['C']),T=float(r['T']),architectures=r['architectures']) for r in read(outdir/'resistance_candidates.csv')]
    data={(int(r['id']),r['scenario']):r for r in read(outdir/'resistance_national.csv')}
    byid={r['id']:r for r in rows}
    initial={r['country']:r for r in rows if 'free_q2' in r['architectures'].split('|')}
    allfail={r['id']:tuple(int(data[r['id'],sc]['failed']) for sc in FIT) for r in rows}
    choices=[];summaries=[];frontier=[];rounding=[];recourse=[]
    def record(label,ids):
        selected=[byid[i] for i in ids]
        for r in selected:
            choices.append(dict(policy=label,id=r['id'],country=r['country'],rate=r['rate'],beta=r['beta']))
        for suite,scs in [('training',FIT),('validation',TEST)]:
            union={r['country'] for r in selected if any(int(data[r['id'],s]['failed']) for s in scs)}
            for sc in scs:
                national=[data[r['id'],sc] for r in selected]
                row=dict(policy=label,suite=suite,scenario=sc,failures=sum(int(r['failed']) for r in national),union_size=len(union),
                         union_countries='|'.join(sorted(union)))
                for k in KEYS:
                    worst=max(national,key=lambda r:float(r[k+'_relative']))
                    row[k+'_max_relative']=float(worst[k+'_relative'])
                    row[k+'_max_relative_country']=worst['country'] if row[k+'_max_relative']>0 else ''
                    if k!='B':row[k+'_sum_deficit']=math.fsum(float(r[k+'_deficit']) for r in national)
                summaries.append(row)
    for label in sorted({s for r in rows for s in r['architectures'].split('|') if s}):
        record(label,sorted(r['id'] for r in rows if label in r['architectures'].split('|')))
    for name,options,caps in [
        ('original',[r for r in rows if 0<=r['id']<119],range(14)),
        ('fixed_assignment',[r for r in rows if 0<=r['id']<119 and r['rate']==initial[r['country']]['rate'] and r['positive']==initial[r['country']]['positive']],range(4,7)),
        ('extended',[r for r in rows if 0<=r['id']<10000],range(14))]+([('interval',[r for r in rows if r['id']>=0],range(14))] if any(r['id']>=10000 for r in rows) else []):
        for cap in caps:
            ids,visits=finite_search(options,allfail,cap);status=check_milp(options,allfail,cap,ids)
            label=f'{name}_cap{cap}'
            res=dict(menu=name,cap=cap,policy=label,status=status,nodes=visits,E='',C='',T='',worst='',union='',rate_changes='',status_changes='')
            if ids is not None:
                selected=[byid[i] for i in ids]
                res.update({k:math.fsum(r[k] for r in selected) for k in ('E','C','T')})
                res.update(worst=max(map(sum,zip(*(allfail[i] for i in ids)))),union=sum(any(allfail[i]) for i in ids),
                           rate_changes=sum(r['rate']!=initial[r['country']]['rate'] for r in selected),
                           status_changes=sum(r['positive']!=initial[r['country']]['positive'] for r in selected))
                record(label,ids)
                rounded,v=finite_search(options,allfail,cap,precision=1)
                rounding.append(dict(policy=label,rounded_ids_differ=int(rounded!=ids),land_value_difference=res['E']-math.fsum(byid[i]['E'] for i in rounded)))
            frontier.append(res)
    for sc in TEST:
        options=[r for r in rows if r['id']>=0]
        fail={r['id']:(int(data[r['id'],sc]['failed']),) for r in options}
        for cap in range(24):
            ids,_=finite_search(options,fail,cap)
            if ids is None:continue
            check_milp(options,fail,cap,ids)
            record('recourse_'+sc,ids)
            recourse.append(dict(scenario=sc,minimum_failures=cap,baseline_E=math.fsum(byid[i]['E'] for i in ids),
                                 failed_countries='|'.join(byid[i]['country'] for i in ids if fail[i][0])))
            break
    write(outdir/'resistance_frontier.csv',frontier);write(outdir/'resistance_selections.csv',choices)
    write(outdir/'resistance_severity.csv',summaries);write(outdir/'resistance_recourse.csv',recourse)
    write(outdir/'resistance_objective_rounding.csv',rounding)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--database',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--add-interval',action='store_true',help='Include the separately defined Belgian interval follow-up');p.add_argument('--solve-only',action='store_true');args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    if not args.solve_only:
        if not args.database:p.error('--database is required for matrix replay')
        evaluate_matrix(args.repo,args.database,args.out,args.add_interval)
    optimize(args.out)
