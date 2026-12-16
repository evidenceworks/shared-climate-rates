"""Check matrix identities and compare analytical and configuration tie orders."""
from pathlib import Path
import sqlite3,sys,ast,hashlib,csv,io,gzip,json,math
from collections import Counter
from fractions import Fraction
import numpy as np
root=Path(sys.argv[1])
def read(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def sha(d):return hashlib.sha256(d).hexdigest()
b=gzip.decompress(b''.join(p.read_bytes() for p in sorted((root/'inputs').glob('*.part*'))))
assert sha(b)=='f82ee0744c2eb30c6b72f5fbc993a42645ebb09264917f9b940198a02c36497d'
db=sqlite3.connect(':memory:');db.deserialize(b);del b
ids=[x[1] for x in db.execute('select * from scenario order by 1')]
assert ids[0]=='sustainable_current' and len(ids)==13
fields=[x[1] for x in db.execute('pragma table_info(value)')][3:]
assert dict(db.execute('select kind,count(*) from provenance group by kind'))=={'analytical_csv':299,'scenario_summary':23,'config':23}
pol=read(root/'data/fixed_groups/fixed_group_policies.csv')
assert len(pol)==23
tot=0;chg=0;de=dc=0;err=[];orders=set()
for r in pol:
 j=r['country'];l=float(r['lambda_climate']);z=float(r['beta_B'])
 yml=db.execute('select contents from config where country=?',(j,)).fetchone()[0]
 names=[l.strip().lstrip('- ').strip('"') for l in yml.split('optimization_scenarios:')[1].splitlines() if l.strip().startswith('-')]
 assert sorted(names)==sorted(ids) and names!=ids
 order=[ids.index(x) for x in names];orders.add(tuple(order))
 a=np.asarray(db.execute('select sdu,scenario_id,'+','.join(fields)+' from value where country=? order by sdu,scenario_id',(j,)).fetchall()).reshape(-1,13,11)
 assert a.shape[0]==len(set(a[:,0,0])) and np.all(a[:,:,0]==a[:,0,:1]) and np.all(a[:,:,1]==np.arange(13)) and np.isfinite(a).all()
 tot+=len(a)
 b,ca,f,g,m,t,cost,e,c=a[:,:,2:].transpose(2,0,1)
 assert np.allclose(f+g+t-cost,e,rtol=1e-10,atol=1e-5) and np.allclose(ca*(44/12)-m*.001*20,c,rtol=1e-10,atol=1e-5)
 err.append((np.abs(f+g+t-cost-e).max(),np.abs(ca*(44/12)-m*.001*20-c).max()))
 gain=np.maximum(c-c[:,:1],0); u=e+l*gain+z*b
 # Only rows that could have multiple winners require exact products and comparisons.
 tol=np.maximum(1,(abs(e)+l*gain+z*b).max(1))*1e-12
 near=u.max(1)[:,None]-u<=tol[:,None]
 for i in np.flatnonzero(near.sum(1)>1):
    U=[Fraction(float(x))+Fraction(l)*Fraction(float(y))+Fraction(z)*Fraction(float(v)) for x,y,v in zip(e[i],gain[i],b[i])]
    best=max(U); first=U.index(best);alt=next(k for k in order if U[k]==best)
    if first!=alt:
        chg+=1;de+=e[i,alt]-e[i,first];dc+=c[i,alt]-c[i,first]
 if j=='Poland':
    r=next(r for r in read(root/'certificates/policies.csv') if r['country']==j and r['label']=='region_phaseA_robust_carbon' and float(r['lambda_climate'])==1.9611048989664237)
    i=int(np.flatnonzero(a[:,0,0]==5107)[0])
    U=[Fraction(float(x))+Fraction(float(r['lambda_climate']))*Fraction(float(y)) for x,y in zip(e[i],gain[i])]
    assert U.index(max(U))==11 and U[11]>U[5]
    print('Historical Poland, SDU 5107, exact payoff gap 11 vs 5',float(U[11]-U[5]),'difference in E',e[i,11]-e[i,5])
print('Units, rows, max abs identity residuals E and C',tot,tot*13,np.max(err,axis=0))
print('YAML variants',orders,'relabelled at tie, changes E, C',chg,de,dc)
assert tot==87644 and chg==15076 and abs(dc+503092.55)<.01 and de==0
