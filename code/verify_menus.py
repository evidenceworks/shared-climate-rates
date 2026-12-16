"""Reconstruct the three finite menus and compare full keys against the current run."""
import csv, sqlite3, gzip, math, sys, itertools
from fractions import Fraction as F
from pathlib import Path
from collections import Counter

import numpy as np
R=Path(sys.argv[1])
data=Path(sys.argv[2])
db=sqlite3.connect(':memory:')
db.deserialize(gzip.decompress(b''.join(f.read_bytes() for f in sorted((R/'inputs').glob('*.part*')))))
def read(filename):
    with open((data/filename[5:] if filename.startswith('data/') else R/filename).with_suffix('.csv'),encoding='utf-8-sig') as f:return list(csv.DictReader(f))
pol=read('data/architecture/policies')
rates=sorted({float(r['lambda_climate']) for r in pol if r['architecture']=='free_q2'})
base=read('certificates/price_groups')
ext=[r for r in read('certificates/policies') if r['climate']=='positive' and r['bio']=='level']+read('certificates/safeguard_frontier_policies')
reg=read('data/fixed_groups/fixed_group_policies')
def check(rate,beta,t,refine=False,guard_factor=32):
    u=e+rate*a+beta*b
    gap=u.max(axis=1)[:,None]-u
    g=guard_factor*np.finfo(float).eps*np.maximum(1.,(abs(e)+rate*a+beta*b).max(1))
    def passes(mask):
        return all(math.fsum(np.where(mask,x,np.inf).min(1))>=v-1e-8*max(1.,abs(v)) for x,v in zip([e,b,c],t))
    m=gap<=(band+g)[:,None]
    ok=passes(m)
    if not refine:return ok
    for i,s in zip(*np.where(abs(gap-band[:,None])<=2*g[:,None])):
        U=[F(float(x))+F(rate)*F(float(y))+F(beta)*F(float(z)) for x,y,z in zip(e[i],a[i],b[i])]
        m[i,s]=max(U)-U[s]<=F(1e-4)*F(float(scale[i]))
    return ok,passes(m)
sets={s:set() for s in ('literal','full','ctrl','zero','pos','extended','partial')}
attempts=Counter();err=Counter();diffs={};size=Counter()
def anchors(rows):
    return sorted({float(r['beta_B']) for r in rows if r['country']==j and float(r['beta_B'])>0})
def grid(name,lam,be):
    attempts[name]+=len(lam)*len(be)
    sets[name].update((j,l,p) for l,p in itertools.product(lam,be) if check(l,p,primary,guard_factor=64 if name in ("zero","pos","extended") else 32))
stress_cases={('secondary_E','crop_plus10pct'),('free_q2','crop_minus10pct'),('fixed_q2','forest_plus10pct')}
st=read('data/component_stress/country_stress')
stress=Counter()
for j in sorted({r["country"] for r in reg}):
    X=np.array(db.execute('select scenario_id,net_econ_value,biodiversity,net_ghg_co2e,cropland_value,forestry_value from value where country=? order by sdu,scenario_id',(j,)).fetchall()).reshape(-1,13,6)
    assert (X[:,:,0]==np.arange(13)).all()
    e,b,c,crop,forest=X[:,:,1:].transpose(2,0,1).copy()
    a=np.maximum(c-c[:,[0]],0.)
    scale=np.maximum(1.,abs(e).max(1));band=1e-4*scale
    primary=np.array([math.fsum(e[:,0]),.95*math.fsum(b[:,0])+.05*math.fsum(b.max(1)),math.fsum(c[:,0])])
    for r in st:
        if r['country']!=j or (r['architecture'],r['scenario']) not in stress_cases or float(r['response_band'])!=1e-4:continue
        en=e+{'crop_plus10pct':.1*crop,'crop_minus10pct':-.1*crop,'forest_plus10pct':.1*forest}[r['scenario']]
        l=float(r['lambda_climate']);p=float(r['beta_B'])
        us=en+l*a+p*b
        gd=32*np.finfo(float).eps*np.maximum(1.,(abs(en)+l*a+p*b).max(1))
        yes=us.max(1)[:,None]-us<=(1e-4*np.maximum(1.,abs(en).max(1))+gd)[:,None]
        thr=primary.copy()
        if r['floor_mode']=='recalculated':thr[0]=math.fsum(en[:,0])
        bad0=False
        for x,v,letter in zip((en,b,c),thr,'EBC'):
            tot=math.fsum(np.where(yes,x,np.inf).min(1))
            flag=tot<v-1e-8*max(1.,abs(v))
            assert math.isclose(tot,float(r[letter+'_min']),rel_tol=1e-11,abs_tol=.05) and flag==(r[letter+'_failed']=='True')
            bad0 |= flag
        assert bad0==(r['all_guarantees_pass']=='False')
        stress['checked']+=1;stress['failed']+=int(bad0)
    grid('literal' ,rates,[0.,*anchors(ext+[r for r in base if float(r['ambition'])==.05])])
    grid('full',rates,[0.,*anchors(ext+base)])
    u=anchors(ext+base+reg)
    grid('ctrl',sorted(set(rates+[.27])),{0.,*u,u[0]/2,2*u[-1],*(math.sqrt(x*y) for x,y in zip(u,u[1:]))})
    if j in ('Belgium','Estonia','Germany','Latvia'):
        z=anchors(pol)
        for key,knots in [('zero',[0.,*z]),('pos',z)]:
            be={0.,*z,*np.geomspace(z[0]/4,4*z[-1],33),*(x+(y-x)*k/8 for x,y in zip(knots,knots[1:]) for k in range(1,8))}
            grid(key,rates,be)
        if j=='Belgium':grid('extended',rates,range(300,401))
sets['zero']|=sets['full'];sets['pos']|=sets['full']
sets['partial']=sets['pos']|sets['extended'];sets['extended']|=sets['zero']
for k,s in sets.items():print(k,attempts[k],len(s))
for k,filename,cols in [('full','data/architecture/secondary_candidates',('lambda_climate','beta_B')),('ctrl','data/controlled/candidate_accounts',('rate','beta')),('extended','data/resistance/resistance_candidates',('rate','beta'))]:
    orig={(r['country'],float(r[cols[0]]),float(r[cols[1]])) for r in read(filename) if int(r.get('id',0))>=0}
    assert sets[k]==orig
    print(k,'symmetric difference',len(sets[k]^orig))
print('Missing first menu',Counter(j for j,x,y in sets['full']-sets['literal']))
print('Missing first segment',Counter(j for j,x,y in sets['zero']-sets['pos']))

assert [len(sets[k]) for k in ('literal','full','ctrl','zero','pos','extended','partial')]==[103,119,382,183,177,238,232]
assert [attempts[k] for k in ('literal','full','ctrl')]==[340,376,1128]
assert stress['checked']==138 and stress['failed']==56
assert len(st)==len({tuple(r[k] for k in ['scenario','floor_mode','architecture','country','response_band']) for r in st})==12903
assert sum(r['all_guarantees_pass']=='False' for r in st)==2009
