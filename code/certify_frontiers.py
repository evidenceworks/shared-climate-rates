"""Rational outer supports, exclusion rectangles and direct complete-policy tests.
Run as part of Core. Witness routes contain no bounds or expected optima.
"""
import csv,sys,gzip,sqlite3,hashlib,math,ast,json
from fractions import Fraction as F
from pathlib import Path
from functools import cache
from collections import defaultdict, Counter
R=Path(__file__).resolve().parents[1]
W=R/'certificates/frontiers'
O=Path(sys.argv[1])
O.mkdir(parents=True,exist_ok=True)
def rows(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
src=gzip.decompress(b''.join(p.read_bytes() for p in sorted((R/'inputs').glob('*.sqlite.gz.part*'))))
assert hashlib.sha256(src).hexdigest()=='f82ee0744c2eb30c6b72f5fbc993a42645ebb09264917f9b940198a02c36497d'
db=sqlite3.connect(':memory:');db.deserialize(src);del src
base={r['country']:r for r in rows(R/'certificates/Frozen_Baselines.csv')}
assert len(base)==23
D=2**140
def exact(x):
 a,b=x.as_integer_ratio();assert D%b==0;return (D//b)*a
@cache
def matrix(n):
 m=[]
 for i,(u,s,e,b,c) in enumerate(db.execute('SELECT sdu,scenario_id,net_econ_value,biodiversity,net_ghg_co2e FROM value WHERE country=? ORDER BY sdu,scenario_id',(n,))):
  assert s==i%13
  if s==0:m.append([]);c0=c;u0=u
  assert u==u0
  m[-1].append((exact(e),exact(b),exact(c),exact(max(c-c0,0))))
 assert len(m)==int(base[n]['n_sdu']) and len(m[-1])==13
 return m
a='alpha_0';b='alpha_025';p='primary';w='wide';y='economic_floor_minus_1pct';z='economic_floor_plus_1pct'
sc={a:(0,0,0),b:(.025,0,0),p:(.05,0,0),y:(.05,-.01,0),z:(.05,.01,0),'climate_floor_minus_1pct':(.05,0,-.01),'climate_floor_plus_1pct':(.05,0,.01)}
@cache
def floors(n,t,rel=0.):
 e,m,c,h=[float(base[n][k]) for k in ('E0','B0','C0','Bmax')]
 alpha,d,f=sc[b if t==w else t]
 return tuple(v-1e-8*max(1,abs(v)) for v in (e+abs(e)*(d-(rel if n=='Belgium' else 0)),m+alpha*(h-m),c+abs(c)*f))
# Closed outer supports at zero biodiversity price. Cutoff points never add coverage:
# adjacent open-cell maximizers stay admissible at endpoints. Keep BOTH closures.
def scan(n,eps):
 ev=defaultdict(lambda:[0,0,0])
 for unit in matrix(n):
  tol=eps.numerator*max(D,max(abs(u[0]) for u in unit)); den=eps.denominator
  acts=defaultdict(list)
  for u in unit:
   l,d,r,h=0,1,1,0
   for v in unit:
    slope=(u[3]-v[3])*den; diff=(v[0]-u[0])*den-tol
    if slope>0 and l*slope<d*diff:l,d=diff,slope
    elif slope<0 and r*slope<h*diff:r,h=-diff,-slope
    elif slope==0 and diff>0:break
    if l*h>=d*r:break
   else:
    acts[F(l,d)].append((True,u))
    if h:acts[F(r,h)].append((False,u))
  prev=(0,0,0);live=[]
  for at,updates in sorted(acts.items()):
   for on,u in updates:
    if on:live.append(u)
    else:live.remove(u)
   now=tuple(min(v) for v in zip(*live));assert now
   for j in range(3):ev[at][j]+=now[j]-prev[j]
   prev=now
 pts=sorted(ev);assert pts[0]==0
 g=[0]*3; best=-math.inf
 thr={s:tuple(map(exact,floors(n,s))) for s in ([w] if eps else sc)}
 hits={s:[] for s in thr}
 for at,nxt in zip(pts,pts[1:]+[None]):
  for j in range(3):g[j]+=ev[at][j]
  for t,(e0,b0,c0) in thr.items():
   if g[0]>=e0 and g[2]>=c0:
    if t in (w,p):best=max(best,g[1]/D)
    if g[1]>=b0:
     if hits[t] and hits[t][-1][1]==at:hits[t][-1][1]=nxt
     else:hits[t].append([at,nxt])
  if n=='Belgium' and not eps:assert any(g[j]<v for j,v in enumerate(map(exact,floors(n,p,.05))))
 if n=='Germany' and eps:
  assert len(pts)==31722 and 322.62<floors(n,b)[1]-best<322.64
  (O/'germany.json').write_text(json.dumps(dict(breakpoints_including_zero=len(pts),open_cells_including_tail=len(pts),best_B=best,shortfall=floors(n,b)[1]-best),indent=2))
  print('Germany wide',len(pts),'best B',best,'deficit',floors(n,b)[1]-best)
 return hits
def regions():
 allsets={t:{} for t in [*sc,w]}
 for n in base:
  for v in (F(0),F(1,10000)):
   for t,hits in scan(n,v).items():allsets[t][n]=[[str(i),None if j is None else str(j)] for i,j in hits]
  print(n,flush=True)
 (O/'computed_regions.json').write_text(json.dumps(allsets))

regions()
BE='Belgium';SL='Slovenia'
outer={t:{n:[(F(x),F(u) if u else math.inf) for x,u in h] for n,h in reg.items()} for t,reg in json.loads((O/'computed_regions.json').read_text()).items()}
def rect(n,l,r,v,h,eps):
 # For each hypothetical maximizer, compare each rival to it throughout the box.
 mul=math.lcm(*(x.denominator for x in (l,r,v,h) if x!=math.inf))
 L,R,V,H=[int(x*mul) if x!=math.inf else None for x in (l,r,v,h)]
 mx=my=0
 for unit in matrix(n):
  m1=m2=-10**100; tol=eps.numerator*max(D,max(abs(x[0]) for x in unit))*mul
  for e,b,c,a in unit:
   x,y=e,b
   for d,f,_,g in unit:
    da,db=g-a,f-b
    if (da<0 and R==None) or (db<0 and H==None):continue
    gap=(d-e)*mul+da*(R if da<0 else L)+db*(H if db<0 else V)
    if gap>0:break
    if eps and eps.denominator*gap>=-tol:x,y=min(x,d),min(y,f)
   else:m1,m2=max(m1,x),max(m2,y)
  assert m1>-10**100
  mx+=m1;my+=m2
 return mx,my
def bounds_boxes():
 groups=defaultdict(list)
 for row in rows(W/'rectangles.csv'):
  g={'mid_exact':b,'mid_wide':w,'Eminus1':y}[row['scenario']]
  groups['Belgium',g].append(tuple(F(row[k]) if row[k]!='None' else math.inf for k in ('lambda_left','lambda_right','beta_left','beta_right')))
 assert sum(map(len,groups.values()))==33
 cut={}
 for (name,g),boxes in groups.items():
  gates=sorted({x for box in boxes for x in box[:2]})
  assert gates[-1]==math.inf
  for i,j in zip(gates,gates[1:]):
   high=0
   for lo,hi in sorted((v,r) for l,h,v,r in boxes if l<=i and h>=j):
    assert lo<=high
    high=max(high,hi)
   assert high==math.inf
  for box in boxes:
   mx,my=rect(BE,*box,F(1,10000) if g==w else F(0))
   t=floors(BE,g)
   assert mx<exact(t[0]) or my<exact(t[1]),(box,g,mx/D,my/D,t)
  print('Certificate',name,g,len(boxes),'λ ≥',float(gates[0]),flush=True)
  cut[g]=max(gates[0],cut.get(g,0))
 return cut
def anchor(n,t,l,rel=0.):
 assert rect(n,l,math.inf,0,math.inf,F(0))[0]<exact(floors(n,t,rel)[0])
 return l
@cache
def cover(g,limit,ns):
 # For each possible support some left endpoint covers at least that support
 # on enlarged closed intervals. Count every union, including non-maximal sets.
 states={}
 for rate in {F(0)}|{i for n in ns for i,j in outer[g][n]}:
  k=sum(1<<idx for idx,n in enumerate(ns) if any(i<=rate<=j for i,j in outer[g][n]))
  states[k]=min(states.get(k,math.inf),rate)
 poss={k for k,r in states.items() if r<limit}
 res=[]
 for q in range(7):
  res.append(len(ns)-max(u.bit_count() for u in poss))
  poss={u|v for u in poss for v in states}
 return res
def main():
 global gates
 gates=bounds_boxes()
 assert (gates[b],gates[w],gates[y])==(F(".24658"),F(".23695"),F(".2692"))
 for n in sc:
  if n not in gates:gates[n]=anchor(BE,n,F('.269'))
 for t in [a,b,p]:
  cutoff=anchor(SL,t,outer[t]['Bulgaria' if t==b else 'Romania'][0][0])
  low=cover(t,gates[t],tuple(n for n in base if base[n]['cee11']=='False'))[0]+cover(t,cutoff,tuple(n for n in base if base[n]['cee11']=='True'))[0]
  print(t,'fixed',low)
 for g in outer:
  print(g,cover(g,gates[g],tuple(base)),sum(not x for x in outer[g].values()))
@cache
def score(n,l,v):
 # Common integer scale for stored coefficients and the two interpretations of epsilon.
 assert l>=0 and v>=0
 lx,vx=F(l),F(v)
 ee=[max(F(s),F(float(s))) for s in ('0','1e-6','1e-4')]
 d=math.lcm(*(t.denominator for t in [lx,vx,*ee]))
 lam,be=[int(t*d) for t in [lx,vx]]
 pads=[int(t*d) for t in ee]
 out=[[0]*3 for _ in pads]
 for unit in matrix(n):
  scale=max(D,max(abs(u[0]) for u in unit))
  price=[e*d+be*bb+lam*c for e,bb,_,c in unit]
  m=max(price)
  for o,pad in zip(out,pads):
   accept=[unit[j] for j,val in enumerate(price) if m-val<=scale*pad]
   for k in range(3):o[k]+=min(v[k] for v in accept)
 return out
def policies():
 pol=defaultdict(dict)
 for row in rows(R/'certificates/price_groups.csv'):
  pol['original_alpha_'+row['ambition']+'_'+row['maximum_climate_coefficients']][row['country']]=(float(row['lambda_climate']),float(row['beta_B']))
 for q in (6,7):pol[f"original_alpha_0.0_{q}"]=pol["original_alpha_0.0_5"]
 for row in rows(R/'certificates/safeguard_frontier_policies.csv'):
  pol['Belgium_relaxed_'+row['q']][row['country']]=(float(row['lambda_climate']),float(row['beta_B']))
 for row in rows(R/'data/fixed_groups/fixed_group_policies.csv'):
  pol['CEE_fixed'][row['country']]=(float(row['lambda_climate']),float(row['beta_B']))
 for row in rows(R/'data/sensitivity_v7/search_results/new_policy_witnesses.csv'):
  pol[row['construction']][row['country']]=(float(row['lambda']),float(row['beta']))
 for r in rows(W/'completions.csv'):
  assert r['country'] not in pol[r['label']]
  pol[r['label']][r['country']]=(float(r['rate']),float(r['beta']))
 return pol
BANDS=(0.,1e-6,1e-4)
def verify():
 pol=policies()
 findings=[]
 high=anchor(BE,p,outer[p]['Austria'][0][0],.05)
 for row in rows(W/'routes.csv'):
  group,t,eps,q,omit,rel,label=row.values()
  eps=float(eps)
  q=int(q)
  rel=float(rel)
  g=w if t==b and eps==1e-4 else t
  nset=tuple(n for n in base if n!=omit)
  if group=='fixed_partition_final':
   limit=outer[t]['Bulgaria' if t==b else 'Romania'][0][0]
   lb=sum(cover(t,cap,tuple(n for n in base if base[n]['cee11']==flag))[0] for cap,flag in [(limit,'True'),(gates[t],'False')])
  else:
   cut=gates[g]
   if omit==BE:cut=outer[p]['Romania'][0][0]
   if group=='safeguard_frontier':cut=high if rel>.01 else gates[y]
   lb=cover(g,cut,nset)[q-1]
  def upper(label):
   key=pol[label]
   assert set(nset)<=key.keys(),label
   assert sum(key[n][1]>0 for n in nset)==lb and len({key[n][0] for n in nset})<=q,(label,t,eps,q,lb)
   if group=='fixed_partition_final':
    assert all(len({key[n][0] for n in nset if base[n]['cee11']==cee})==1 for cee in ('True','False'))
   result=math.inf
   for n in nset:
    v=score(n,*key[n])[BANDS.index(eps)]
    targets=floors(n,t,rel)
    assert all(e>=exact(h) for e,h in zip(v,targets)),(n,label,t,eps,q,lb)
    result=min(result,min((e-exact(h))/D/max(1,abs(h)) for e,h in zip(v,targets)))
   return result
  margin=upper(label)
  findings.append(dict(**row,lower=lb,upper=lb,status='exact',slack=margin))
 assert len(findings)==744
 with (O/'frontiers.csv').open('w',newline='') as f:
  ff=csv.DictWriter(f,fieldnames=list(findings[0]));ff.writeheader();ff.writerows(findings)
if __name__=='__main__':
 main()
 verify()
 for t in (a,b,w,p):
  free_at_common={n for n,it in outer[t].items() if any(i<gates[t] for i,j in it)}
  necessary={n for n,it in outer[t].items() if not it}
  k=cover(t,gates[t],tuple(base))
  assert len(base)-len(free_at_common)==k[0] and len(necessary)==k[-1] and k[0]-k[-1]==16
  print(t,"climate only at common",sorted(free_at_common),"national payments",sorted(necessary))
