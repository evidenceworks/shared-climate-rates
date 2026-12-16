"""Four sets of ecological guarantees at two climate rates. Args: path to Reproduction, new output directory, workers (default 2).
Python 3.11+ with NumPy. All comparisons on binary64 inputs use integers.
Retains four thresholds and maximizes both canonical and guaranteed land value.
"""
from fractions import Fraction as F
from pathlib import Path
from collections import defaultdict
import numpy as np, math, csv, sqlite3, sys, gzip, tempfile, shutil, hashlib
from concurrent.futures import ProcessPoolExecutor
R=(.18,.27); modes=('primary','B_only','C_only','strict'); objectives=('canonical','maximin')
S=2**192; D=2**80
def integer(x,n=S):
    a,b=float(x).as_integer_ratio(); assert n%b==0
    return a*(n//b)
BAND=integer(1.e-4,D)
def rational_order(x):
    # Integer buckets accelerate sorting; Fraction breaks ties exactly.
    return (x.numerator<<40)//x.denominator,x
def events(unit,rate):
    # Upper envelope for all beta, retaining only vertices needed to evaluate the maximum.
    E,B,C,A=unit
    U=[e*D+rate*a for e,a in zip(E,A)]
    hs=[]
    for i in sorted(range(13),key=lambda k:(B[k],-U[k])):
        if hs and B[hs[-1]]==B[i]: continue
        while len(hs)>1:
            j,k=hs[-2:]
            if (U[j]-U[k])*(B[i]-B[k])<(U[k]-U[i])*(B[k]-B[j]): break
            hs.pop()
        hs.append(i)
    # Against the envelope, solve for exact-best and within-band membership separately.
    groups=defaultdict(list)
    for i in range(13):groups[U[i],B[i]].append(i)
    allowance=BAND*max(S,*map(abs,E))
    for (intercept,slope0),actions in groups.items():
        for layer,delta in enumerate((0,allowance)):
            lo=0;ld=1;hi=0;hd=0
            for k in hs:
                v=U[k]-intercept-delta; slope=(slope0-B[k])*D
                if slope>0:
                    if v*ld>lo*slope: lo,ld=v,slope
                elif slope<0:
                    if not hd or -v*hd<hi*(-slope): hi,hd=-v,-slope
                elif v>0: break
                if hd and lo*hd>hi*ld:break
            else:
                if not hd or lo*hd<=hi*ld:
                    lower=F(lo,ld);upper=F(hi,hd) if hd else None
                    for i in actions:
                        yield lower,layer,i,True
                        if upper is not None:yield upper,layer,i,False
def guarded(arr,l,beta):
    E,B,C,A=arr
    u=E+l*A+beta*B
    band=1.e-4*np.maximum(1,abs(E).max(1))+32*2**-52*np.maximum(1,(abs(E)+l*A+beta*B).max(1))
    m=u.max(1)[:,None]-u<=band[:,None]
    return [math.fsum(np.where(m,v,np.inf).min(1)) for v in (E,B,C)]
def direct(units,l,b):
    L,P=integer(l,D),integer(b,D)
    total=[0]*5
    for E,B,C,A in units:
        u=[e*D+L*a+P*t for e,a,t in zip(E,A,B)]
        m=max(u); low=m-BAND*max(S,*map(abs,E))
        eligible=[i for i,v in enumerate(u) if v>=low]
        v=[E[u.index(m)],min(E[i] for i in eligible),min(B[i] for i in eligible),min(C[i] for i in eligible),max(E[i] for i in eligible)]
        total=[x+y for x,y in zip(total,v)]
    return total
def solve(arg):
    db,cc,l0,b0=arg; rows=[]
    with sqlite3.connect(Path(db).resolve().as_uri()+'?mode=ro',uri=True) as q:
        raw=np.array(q.execute('select scenario_id, net_econ_value,biodiversity,net_ghg_co2e from value where country=? order by sdu,scenario_id',(cc,)).fetchall()).reshape(-1,13,4)
    assert (raw[:,:,0]==np.arange(13)).all()
    E,B,C=np.moveaxis(raw[:,:,1:],2,0); A=np.maximum(0,C-C[:,:1]); arr=[E,B,C,A]
    units=[tuple([integer(z) for z in v] for v in x) for x in zip(*arr)]
    e,b,c=[math.fsum(x[:,0]) for x in (E,B,C)]
    b+=.05*(math.fsum(B.max(1))-b)
    _,bs,cs=guarded(arr,l0,b0); assert bs>=b and cs>=c
    targets=[[integer(v-1.e-8*max(1,abs(v))) for v in (e,t,u)] for t,u in [(b,c),(bs,c),(b,cs),(bs,cs)]]
    for l in R:
        best={}; count=[0]*4
        def consider(x,rx,point,vals):
            a,v,b,c=vals[:4]
            for k,(E0,B0,C0) in enumerate(targets):
                if v<E0 or b<B0 or c<C0: continue
                count[k]+=1
                for h,obj in enumerate([a,v]):
                    prev=best.get((k,h))
                    if prev is None or obj>prev[0] or (obj==prev[0] and prev[3] and not point):
                        best[k,h]=obj,x,rx,point
        if b0==0:
            consider(F(0),F(0),True,direct(units,l,0))
        else:
            ev=defaultdict(lambda:defaultdict(list))
            for j,unit in enumerate(units):
                for x,layer,i,on in events(unit,integer(l,D)): ev[x][j].append((layer,i,on))
            keys=sorted(ev,key=rational_order); assert keys[0]==0
            states=[[set(),set()] for u in units]; totals=[0]*4; previous=[[0]*4 for u in units]
            for ix,x in enumerate(keys):
                for add in (True,False):
                    for j,updates in ev[x].items():
                        active=states[j]; touched=False
                        for layer,i,on in updates:
                            if on!=add:continue
                            if add:active[layer].add(i)
                            else:active[layer].remove(i)
                            touched=True
                        if touched:
                            ue,ub,uc,_=units[j]; mask=active[1]
                            new=[ue[min(active[0])],min(map(ue.__getitem__,mask)),min(map(ub.__getitem__,mask)),min(map(uc.__getitem__,mask))]
                            old=previous[j]
                            for d in range(4):totals[d]+=new[d]-old[d]
                            previous[j]=new
                    if x or not add:consider(x,keys[ix+1] if ix+1<len(keys) else x+2,add,totals)
            del ev
        witnesses={}
        for k,mode in enumerate(modes):
            for h,m in enumerate(objectives):
                out={'country':cc,'rate':l,'regional':l0,'target':mode,'objective':m,'n_cells':count[k]}
                if count[k]:
                    v,x,rx,point=best[k,h]
                    bc=float(x if point else (x+rx)/2)
                    if bc not in witnesses:witnesses[bc]=direct(units,l,bc),guarded(arr,l,bc)
                    vals,lows=witnesses[bc]
                    assert v==vals[h] and all(w>=t for w,t in zip(vals[1:4],targets[k])),(cc,l,mode,m)
                    ok=all(integer(a)>=t for a,t in zip(lows,targets[k]))
                    assert ok
                    out.update(beta=bc,guarded=int(ok),value=v/S,exact=str(F(v,S)),E=vals[0]/S,Emin=vals[1]/S,Emax=vals[4]/S,B_min=vals[2]/S,C_min=vals[3]/S,
                        B_strict_slack=(vals[2]-targets[3][1])/S,C_strict_slack=(vals[3]-targets[3][2])/S)
                rows.append(out)
    print(cc,flush=True)
    return rows
def save(path,rows):
    with path.open('w',newline='') as f:
        c=csv.DictWriter(f,fieldnames=list(rows[0]));c.writeheader();c.writerows(rows)
if __name__=='__main__':
    root=Path(sys.argv[1]);dest=Path(sys.argv[2]);dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        file=Path(d)/'matrix.sqlite'
        with file.open('wb') as out:
            for p in sorted((root/'inputs').glob('eu23_coefficients.sqlite.gz.part*')):
                if p.name.endswith('01'): acc=p.read_bytes()
                else:acc+=p.read_bytes()
            out.write(gzip.decompress(acc))
        assert hashlib.sha256(file.read_bytes()).hexdigest()=='f82ee0744c2eb30c6b72f5fbc993a42645ebb09264917f9b940198a02c36497d'
        with (root/'data/fixed_groups/fixed_group_policies.csv').open() as f:
            args=[(file,r['country'],float(r['lambda_climate']),float(r['beta_B'])) for r in csv.DictReader(f)]
        assert len(args)==23 and sum(b>0 for _,c,l,b in args)==19
        rows=[]
        with ProcessPoolExecutor(max_workers=int(sys.argv[3]) if len(sys.argv)>3 else 2) as pool:
            for ans in pool.map(solve,args):
                rows+=ans
    save(dest/'national_check.csv',rows)
    sums=[]
    for m in objectives:
        for mode in modes:
            fixed=[];free=[]
            for _,cc,l,b in args:
                rr=[r for r in rows if (r['country'],r['target'],r['objective'])==(cc,mode,m) and r['n_cells']]
                fixed.append(next(r for r in rr if l==r['rate']))
                free.append(max(rr,key=lambda r:F(r['exact'])))
            assert {r['rate'] for r in free}==set(R)
            x,y=[sum(F(r['exact']) for r in sel) for sel in (fixed,free)]
            sums.append(dict(objective=m,target=mode,fixed=float(x),free=float(y),gain=float(y-x),pct=float(100*(y-x)/x),switch='|'.join(r['country'] for r in free if r['rate']!=r['regional'])))
    save(dest/'summary.csv',sums)
