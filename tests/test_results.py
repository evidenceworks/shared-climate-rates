"""Independent expectations for policies reconstructed on the coefficient matrix."""
from pathlib import Path
import csv,sys,math,itertools
from fractions import Fraction as F
root=Path(sys.argv[1])
def read(name): 
    with (root/name).open(newline='') as f:return list(csv.DictReader(f))
rows=read('frontiers/frontiers.csv')
assert len(rows)==len({tuple(r.values())[:6] for r in rows})==744
assert all(r['lower']==r['upper'] and r['status']=='exact' and float(r['slack'])>=0 for r in rows)
def series(exp,t,eps,omit='',rel=0):
    return [int(r['lower']) for r in rows if (r['experiment'],r['scenario'],float(r['eps']),r['omitted'],float(r['BE_relax']))==(exp,t,eps,omit,rel)]
p=[20,14,11,9,7,5,4]
for eps in (0.,1e-6,1e-4):
    mid=[19,13,10,8,6,4,3] if eps<1e-4 else [20,14,11,8,6,4,4]
    for t,target,regional in [('alpha_0',[18,10,5,3,2,2,2],17),('alpha_025',mid,19),('primary',p,19)]:
        assert series('scenario_frontier_final',t,eps)==target
        assert target[0]-target[-1]==16
        assert series('fixed_partition_final',t,eps)==[regional]
    for t in ('economic_floor_minus_1pct','economic_floor_plus_1pct','climate_floor_minus_1pct','climate_floor_plus_1pct'):
        assert series('scenario_frontier_final',t,eps)==p
    assert series('leave_one_country_out_final','primary',eps,'Belgium')==[17,11,8,6,4,3,3]
    for rel in (0,.005,.01,.03,.05):
        assert series('safeguard_frontier','primary',eps,rel=rel)==(p if rel<=.01 else [19,13,10,8,6,5,4])
nat=read('guarantees/national_check.csv')
summary=read('guarantees/summary.csv')
assert len(summary)==8 and len(nat)==368
assert all(r['guarded']=='1' for r in nat if r['exact'])
assert sum(bool(r['exact']) for r in nat)==348
results={}
for r in summary:
    key=r['objective'],r['target']
    block=[x for x in nat if (x['objective'],x['target'])==key]
    assert len({(x['country'],x['rate']) for x in block})==len(block)==46
    fix=[];free=[];switch={}
    for j in sorted({x['country'] for x in block}):
        opts=[x for x in block if x['country']==j and x['exact']]
        a,= [x for x in opts if x['regional']==x['rate']]
        b=max(opts,key=lambda x:F(x['exact']))
        fix.append(a);free.append(b)
        if b!=a:switch[j]=b
        if key==('canonical','C_only') and j=='Spain':
            assert round((float(b['value'])-float(a['value']))/1e6,3)==40.458
    for s,k in ((fix,'fixed'),(free,'free')):
        assert len({x['rate'] for x in s})==2 and sum(float(x['beta'])>0 for x in s)==19
        assert float(sum(F(x['exact']) for x in s))==float(r[k])
    delta=sum(F(x['exact'])-F(y['exact']) for x,y in zip(free,fix))
    assert float(delta)==float(r['gain']) and sorted(switch)==sorted(r['switch'].split('|'))
    results[key]=float(delta)
    if key==('canonical','C_only'):
        assert sum(x['rate']=='0.27' and float(x['B_strict_slack'])<0 for x in switch.values())==7
    if key==('canonical','primary'):
        assert len(switch)==8 and all(x['rate']=='0.18' for x in switch.values())
        for j in switch:
            lo,hi=sorted([x for x in nat if x['country']==j and x['target']=='strict' and x['objective']=='canonical'],key=lambda x:x['rate'])
            assert (F(lo['exact'])>F(hi['exact']))==(j=='Bulgaria')
for m,v in [('canonical',[27.043219,23.683567,88.841125,.427713]),('maximin',[28.608475,24.768318,88.957246,.757000])]:
    assert [round(results[m,t]/1e6,6) for t in ('primary','B_only','C_only','strict')]==v
print('744 attained bounds and 8 assignment comparisons verified.')

