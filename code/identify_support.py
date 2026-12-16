"""K=16 identification. Rebuild the zero-payment screen, five Belgian bounds
and all the K=14,...,23 witnesses from the archived matrix.
Usage from the reproduction folder: python -B code/identify_support.py . data/reach
Exact binary64 inputs for lower bounds; exact
decimal shocks, exact 5% and 1/10000, and recomputed effective targets.
"""
from pathlib import Path
import csv,sys,sqlite3,gzip,itertools
import numpy as np
R=Path(sys.argv[1])
def csvs(name):
    with (Path(sys.argv[2])/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
sel=csvs('reach_selections.csv');front=csvs('reach_frontier.csv')
db=sqlite3.connect(':memory:');db.deserialize(gzip.decompress(b''.join(p.read_bytes() for p in sorted((R/'inputs').glob('*.part*')))))
L,H=sorted(set(float(x['rate']) for x in sel))
assert (L,H)==(.18,.9482048292535914)
countries=sorted(set(r['country'] for r in sel))
assert len(countries)==23
# Keep all arithmetic in units of 1/D until multiplying by prices.
D=10*2**140
def scale(x):
    p,q=x.as_integer_ratio();assert D%(10*q)==0
    return p*(D//q)
def array(j):
    raw=db.execute('select net_econ_value,biodiversity,net_ghg_co2e,cropland_value,transition_cost,forestry_value,grazing_methane,grazing_value from value where country=? order by sdu,scenario_id',(j,)).fetchall()
    return np.array(raw).reshape(-1,13,8).transpose(2,0,1)
def exact(X,r=0,shock='',side='',cut=0):
    n=0;a=[0,0,0];t=[0,0,0]
    lam=scale(r)
    for u in range(X.shape[1]):
        m=X[:,u]; e,b,c,ag,tr=([scale(x) for x in rows] for rows in m[:5])
        if shock:e=[x+y//10 for x,y in zip(e,ag if shock=='ag+' else [-z for z in (ag if shock=='ag-' else tr)])]
        t[0]+=20*e[0];t[1]+=19*b[0]+max(b);t[2]+=20*c[0]
        A=[v*D+lam*max(0,w-c[0]) for v,w in zip(e,c)]
        U=[v+D*cut*w for v,w in zip(A,b)]
        if side in ('left','right'):
            # Pairwise endpoint and slope dominance removes actions on a half-interval.
            avail=[i for i in range(13) if not any(U[k]>U[i] and (b[k]>=b[i] if side=='right' else A[k]>A[i]) for k in range(13))]
            n+=max((b if side=='left' else e)[i] for i in avail)
        else:
            top=max(U);band=D*max(D,*map(abs,e))
            active=[i for i,p in enumerate(U) if (top-p)*10000<=band]
            for k,V in enumerate((e,b,c)):a[k]+=min(V[i] for i in active)
    den=D*20*10**8
    thresholds=[v*10**8-max(abs(v),20*D) for v in t]
    if side:
        k=1 if side in ('left','minB') else 0
        upper=n if side!='minB' else a[1]
        deficit=thresholds[k]-upper*20*10**8
        print('BE',r,shock or 'base',side,cut,round(upper/D,6),round(thresholds[k]/den,6),round(deficit/den,6))
        assert deficit>0
    return [(x*20*10**8-y)/den for x,y in zip(a,thresholds)]
be=array('Belgium')
for args in [(H,'','right',0),(L,'','left',250),(L,'ag-','right',250),(L,'ag+','minB',350),(L,'tr+','right',350)]:exact(be,*args)
forced=set();K=range(14,24);fail={(k,s):set() for k in K for s in range(12)}
for j in countries:
    raw=array(j); blocked=[min(exact(raw,r))<0 for r in (L,H)]
    if all(blocked):forced.add(j)
    if j in ['Slovakia','Czechia']:
        assert blocked==[True,False]
        for sh in (['ag-'] if j=='Slovakia' else ['ag+','tr+']):
            margin=exact(raw,H,sh)
            assert min(margin)<0
            print(j,sh,tuple(round(v,6) for v in margin))
    # Witness check in extended precision, including the operational guard.
    e,b,c,crop,cost,forest,meth,gr=raw.astype(np.longdouble)
    chosen={int(r['K']):(float(r['rate']),float(r['beta'])) for r in sel if r['country']==j}
    assert set(chosen)==set(K)
    for s,d in enumerate((0,-crop,crop,-forest,forest,cost,-cost,0,0,gr,-gr,-(crop+cost)/2)):
        E=e+d/10; C=c+({7:1,8:-1}.get(s,0))*meth/100
        g=np.maximum(C-C[:,0:1],0)
        t=np.array([E[:,0].sum(),(19*b[:,0].sum()+b.max(1).sum())/20,C[:,0].sum()])
        t-=np.maximum(1,abs(t))*1.e-8
        for r,z in set(chosen.values()):
            u=E+r*g+z*b
            tol=1e-4*np.maximum(1,abs(E).max(1))+32*2**-52*np.maximum(1,(abs(E)+r*g+z*b).max(1))
            mask=(u.max(1)[:,None]-u)<=tol[:,None]
            vals=[np.where(mask,x,np.inf).min(1).sum() for x in (E,b,C)]
            if np.any(vals<t):
                for k,p in chosen.items():
                    if p==(r,z):fail[k,s].add(j)
assert len(forced)==14
print('Forced:',sorted(forced))
for k in K:
    row=next(r for r in front if int(r['K'])==k)
    assert not fail[k,0]
    out=[len(fail[k,s]) for s in range(1,12)]
    assert out==list(map(int,list(row.values())[-11:]))
    assert max(out[:8])==(2 if k<16 else 1)
    support={r['country'] for r in sel if int(r['K'])==k and float(r['beta'])>0}
    assert len(support)==k and forced<=support
    assert {float(r['rate']) for r in sel if int(r['K'])==k}=={L,H}
    if k==16:
        assert support-forced=={'Czechia','Slovakia'}
        assert set.union(*(fail[k,s] for s in range(1,9)))=={'Belgium','Portugal'}
    print('K',k,out[:8],out[8:])

# Compare the two specified menu selections, including changes in Sweden.
import math
selected={(r['country'],int(r['K'])):r for r in sel}
deltas=[]
for j in countries:
    a,b=selected[j,14],selected[j,16]
    if a['id']==b['id']:continue
    values=[float(b[t])-float(a[t]) for t in ('E','C','T')]
    deltas.append((j,*values))
    print("Selected K16 minus K14 (E, C20, T)",j,values)
assert {x[0] for x in deltas}=={'Czechia','Slovakia','Sweden'}
totals=[math.fsum(r[c] for r in deltas) for c in (1,2,3)]
assert round(totals[0]/1e6,3)==-5.431 and round(totals[2]/1e9,3)==4.971
print("EU23 K16 minus K14",totals)
