"""Check both value objectives independently using pairwise crossings and local payoff evaluation."""
import csv,math,sqlite3,sys,time,json
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from collections import defaultdict
DB,ROOT,OUT=map(Path,sys.argv[1:4])
OUT.mkdir(exist_ok=True,parents=True)
def read(fn):
    with open(ROOT/fn,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(fn,rows):
    with open(OUT/fn,'w',encoding='utf-8',newline='') as f:
        cw=csv.DictWriter(f,fieldnames=list(rows[0]));cw.writeheader();cw.writerows(rows)
def raw(cc):
    with sqlite3.connect(DB.resolve().as_uri()+'?mode=ro',uri=True) as db:
        data=np.array(db.execute('SELECT sdu,scenario_id,net_econ_value,biodiversity,net_ghg_co2e FROM value WHERE country=? ORDER BY sdu,scenario_id',(cc,)).fetchall()).reshape(-1,13,5)
    assert np.isfinite(data).all() and (data[:,:,1]==np.arange(13)).all() and (data[:,:,3]>=0).all()
    e,b,c=np.moveaxis(data[:,:,2:],2,0)
    return data[:,0,0].astype(int).tolist(),[e,b,c,(c-c[:,:1]).clip(min=0)]
def convert(x,scale):
    a,d=float(x).as_integer_ratio(); assert scale%d==0; return a*(scale//d)
def rational_order(x):
    return (x.numerator<<40)//x.denominator,x
def anchor(cc):
    ids,arr=raw(cc)
    e,b,c,a=arr
    l,bt=regional[cc]
    base=[math.fsum(t[:,0]) for t in (e,b,c)]
    base[1]+=.05*(math.fsum(np.max(b,axis=1))-base[1])
    u=e+l*a+bt*b
    z=u.max(1)[:,None]-u
    g=32*2**-52*np.maximum(1,(abs(e)+l*a+bt*b).max(1))
    adm=z<=(.0001*np.maximum(1,abs(e).max(1))+g)[:,None]
    strict=[base[0]]+[math.fsum(np.where(adm,t,np.inf).min(1)) for t in (b,c)]
    assert all(v>=w for v,w in zip(strict,base)),(cc,strict,base)
    s=max(float(x).as_integer_ratio()[1] for v in arr for x in v.flat)
    blocks=[[[convert(x,s) for x in row] for row in v] for v in arr]
    qa,qb=F(l),F(bt)
    div=max(qa.denominator,qb.denominator)
    ul,ub=int(qa*div),int(qb*div)
    chosen=[]
    for ev,bv,cv,av in zip(*blocks):
        uu=[x*div+y*ul+w*ub for x,y,w in zip(ev,av,bv)]
        chosen.append(uu.index(max(uu)))
    ref=[sum(t[i][j] for i,j in enumerate(chosen)) for t in blocks]
    rawtg={'primary':base,'strict':strict,'B_only':[base[0],strict[1],base[2]],'C_only':[base[0],base[1],strict[2]]}
    effective={k:tuple(math.ceil(F(v-1e-8*max(1.,abs(v)))*s) for v in tt) for k,tt in rawtg.items()}
    return ids,blocks,chosen,ref,s,effective,rawtg
def local(ev,bv,cv,av,rate,scale,act,zero_only=False):
    # For each unordered pair, compute both exact and approximate candidate cutoffs.
    n,d=rate.as_integer_ratio(); rn,rd=(1e-4).as_integer_ratio()
    h=[(v*d+w*n)*rd for v,w in zip(ev,av)]
    b=[v*d*rd for v in bv]
    tol=rn*d*max(scale,*map(abs,ev))
    support=None
    def profile(num,den):
        u=[p*den+q*num for p,q in zip(h,b)]
        um=max(u); a=u.index(um); cut=um-tol*den
        opts=[j for j in range(13) if u[j]>=cut]
        return (ev[a],bv[a],cv[a],av[a],min(ev[j] for j in opts),min(bv[j] for j in opts),min(cv[j] for j in opts),int(a!=act))
    # Zero-payment countries have only beta = 0.
    if zero_only:
        at=profile(0,1)
        return support,[(F(0),at,at)]
    lines=list(dict.fromkeys(zip(h,b)))
    count=len(lines)
    # Bounds for each distinct utility line at widths 0 and tol.
    lo=[(0,1)]*(2*count); hi=[None]*(2*count)
    for j in range(count):
        for k in range(j):
            top,bot=(j,k) if lines[j][1]>=lines[k][1] else (k,j)
            den=lines[top][1]-lines[bot][1]; dif=lines[bot][0]-lines[top][0]
            if not den:
                if dif:
                    bad=top if dif>0 else bot
                    hi[bad]=(-1,1)
                    if abs(dif)>tol:hi[bad+count]=(-1,1)
            else:
                for p,q,lw,up in ((top,bot,dif,dif),(top+count,bot+count,dif-tol,dif+tol)):
                    num,dd=lo[p]
                    if lw*dd>num*den:lo[p]=lw,den
                    u=hi[q]
                    if u is None or up*u[1]<u[0]*den:hi[q]=up,den
    edges={F(0)}
    for ((x,y),z) in zip(lo,hi):
        if z is None or z[0]*y>=x*z[1]:
            edges.add(F(x,y))
            if z is not None: edges.add(F(*z))
    # Recompute the entire utility vector locally at EVERY point and on BOTH
    # sides via interior mediants. No national active set is maintained.
    prev=(0,)*8
    ordered=sorted(edges,key=rational_order); data=[]
    for j,x in enumerate(ordered):
        a,b0=x.numerator,x.denominator
        if j+1<len(ordered):
            nx=ordered[j+1]; c,d0=a+nx.numerator,b0+nx.denominator
        else:c,d0=a+b0,b0
        at=profile(a,b0); right=profile(c,d0)
        data.append((x,tuple(v-u for u,v in zip(prev,at)),tuple(v-u for u,v in zip(prev,right))))
        prev=right
    return support,data
def country(cc,rate,z):
    ids,blocks,chosen,ref,s,targ,rawtg=z

    positive=regional[cc][1]>0
    evs=defaultdict(list)
    for idx,vals in enumerate(zip(*blocks)):
        _,changes=local(*vals,rate,s,chosen[idx],zero_only=not positive)
        for edge,at,after in changes:evs[edge].append((at,after))
    opts={k:[None,None,0] for k in targ}
    pre=[0]*8
    for x in sorted(evs,key=rational_order):
        p=pre.copy()
        for delta,delta2 in evs[x]:
            for j in range(8):
                p[j]+=delta[j]
                pre[j]+=delta2[j]
        for point,total in ((True,p),(False,pre)):
            if positive==(point and x==0):continue
            val,b,c,a,ve,vb,vc,m=total
            for key,tt in targ.items():
                if ve<tt[0] or vb<tt[1] or vc<tt[2]:continue
                best=opts[key]
                best[2]+=1
                for j,v in enumerate((val,ve)):
                    if best[j] is None or v>best[j]:best[j]=v
        if not positive:break
    for key,(a,b,n) in opts.items():
        for v,obj in [(a,'canonical'),(b,'maximin')]:
            r=records[cc,rate,key,obj]
            assert int(r['n_cells'])==n
            assert (F(r['exact'])==F(v,s) if n else r['exact']=='')
regional={r['country']:(float(r['lambda_climate']),float(r['beta_B'])) for r in read('data/fixed_groups/fixed_group_policies.csv')}
records={(r['country'],float(r['rate']),r['target'],r['objective']):r for r in read(OUT/'national_check.csv')}
assert len(records)==368
for cc in sorted(regional):
    z=anchor(cc)
    for rate in (.18,.27):country(cc,rate,z)
print('Verified feasible cell counts and exact maxima for both objectives across all 184 country, rate and target combinations.')
