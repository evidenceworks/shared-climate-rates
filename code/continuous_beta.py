"""Exhaustive exact-rational continuous-beta comparison at two fixed rates.

Every stored binary64 coefficient is treated as an exact dyadic rational. The
mathematical 1e-4 response band is evaluated exactly; original floating-point
safety guards are checked separately for output witnesses. Targets use the
existing (binary64-rounded) relative 1e-8 tolerance. All beta>0 is covered for
positive-status countries; only beta=0 is covered for the four zero-status
countries. Closed endpoints and the unbounded tail are explicit. Transfer
optima can be unattained infima and are not relabeled minima.
"""
import argparse,csv,hashlib,json,math,sqlite3,time,sys
from pathlib import Path
from fractions import Fraction as Q
from collections import defaultdict
from itertools import groupby
import numpy as np
RATES=(.18,.27)
MATRIX_SHA='f82ee0744c2eb30c6b72f5fbc993a42645ebb09264917f9b940198a02c36497d'


def read(path):
 with open(path,newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def qstr(x):return None if x is None else str(x)
def floor_effective(t):return t-1e-8*max(1.,abs(t))
def exact_arrays(raw):
 arrays=[raw[:,:,j] for j in range(3)]
 arrays.append(np.maximum(arrays[2]-arrays[2][:,[0]],0.))
 assert np.all(arrays[1]>=0), "Nonnegative B required for increasing transfers within a response region"
 ratios=[[(float(v).as_integer_ratio()) for v in x.flat] for x in arrays]
 p=max(den.bit_length()-1 for rr in ratios for num,den in rr)
 ints=[[[num<<(p-den.bit_length()+1) for num,den in rr[i*13:(i+1)*13]] for i in range(len(raw))] for rr in ratios]
 return arrays,ints,p


def intervals(ints,scale_p,rate):
 """All closed affine response intervals, with exact comparisons and endpoints."""
 e,b,c,a=ints;lr=Q(rate);br=Q(1e-4);events=defaultdict(list);counts=[0,0];tail=[0,0]
 for i in range(len(e)):
  h=[(e[i][j]*lr.denominator+lr.numerator*a[i][j])*br.denominator for j in range(13)]
  v=[b[i][j]*lr.denominator*br.denominator for j in range(13)]
  pairs=list(zip(h,v));lines=list(dict.fromkeys(pairs))
  band=max(1<<scale_p,max(map(abs,e[i])))*br.numerator*lr.denominator
  for kind,delta in enumerate((0,band)):
   bounds={} if len(lines)<13 else None
   for s,line in enumerate(pairs):
    if bounds is None or line not in bounds:
     hs,vs=line;lo_n,lo_d=0,1;hi_n=hi_d=None;valid=True
     for hj,vj in lines:
      # (vs-vj)*beta >= hj-hs-delta
      den=vs-vj;num=hj-hs-delta
      if den==0:
       if num>0:valid=False;break
      elif den>0:
       if num*lo_d>lo_n*den:lo_n,lo_d=num,den
      else:
       num,den=-num,-den
       if hi_n is None or num*hi_d<hi_n*den:hi_n,hi_d=num,den
      if hi_n is not None and hi_n*lo_d<lo_n*hi_d:valid=False;break
     interval=(Q(lo_n,lo_d),None if hi_n is None else Q(hi_n,hi_d)) if valid else None
     if bounds is not None:bounds[line]=interval
    else:interval=bounds[line]
    if interval is None:continue
    lo,hi=interval
    events[lo].append((i,s,kind,1))
    if hi is not None:events[hi].append((i,s,kind,-1))
    else:tail[kind]+=1
    counts[kind]+=1
 return events,counts,tail


def ordered_events(events):
 """Monotone integer bins, with exact ordering inside each bin."""
 def rank(item):
  q=item[0]
  return (q.numerator<<32)//q.denominator
 ordered=[]
 for _,group in groupby(sorted(events.items(),key=rank),key=rank):
  rows=list(group)
  if len(rows)>1:rows.sort(key=lambda item:item[0])
  ordered.extend(rows)
 return ordered


def solve_country(country,raw,rate,positive,targets,out,prepared=None):
 t0=time.perf_counter();arrays,ints,p=exact_arrays(raw) if prepared is None else prepared;ef,bf,cf,af=arrays;e,b,c,a=ints;scale=1<<p
 events,interval_counts,tail=intervals(ints,p,rate)
 ordered=ordered_events(events);points=[q for q,_ in ordered];assert points and points[0]==0
 pointshash=hashlib.sha256('\n'.join(map(str,points)).encode()).hexdigest()
 masks=[[0]*len(raw),[0]*len(raw)]
 totals=[0,0,0,0,0,0,0] # canonical E B C A; robust E B C
 currents=[[0]*7 for _ in raw]
 empty=[2*len(raw)]
 thresholds={k:[math.ceil(Q(floor_effective(float(x)))*scale) for x in vs] for k,vs in targets.items()}
 best={k:{'maxE':None,'minT':None,'feasible_points':0,'feasible_open_intervals':0} for k in targets}
 lr=Q(rate)
 def apply(changes,sign):
  affected={}
  for i,s,kind,d in changes:
   if d==sign:
    affected.setdefault(i,int(bool(masks[0][i]))+int(bool(masks[1][i])))
    if sign==1:masks[kind][i]|=1<<s
    else:masks[kind][i]&=~(1<<s)
  for i,old_nonempty in affected.items():
   empty[0]+=old_nonempty-int(bool(masks[0][i]))-int(bool(masks[1][i]))
   old=currents[i]
   for j in range(7):totals[j]-=old[j]
   cm,bm=masks[0][i],masks[1][i]
   if not cm or not bm:
    currents[i]=[0]*7
    continue
   s=(cm&-cm).bit_length()-1
   choices=[j for j in range(13) if bm>>j&1]
   new=[e[i][s],b[i][s],c[i][s],a[i][s]]+[min(v[i][j] for j in choices) for v in (e,b,c)]
   currents[i]=new
   for j in range(7):totals[j]+=new[j]
 def consider(lo,hi,point):
  if positive and point and lo==0:return
  if not positive and (not point or lo!=0):return
  if empty[0]:raise AssertionError(('empty',country,rate,lo,hi,point))
  E=totals[0]
  feasible=[key for key,ts in thresholds.items() if totals[4]>=ts[0] and totals[5]>=ts[1] and totals[6]>=ts[2]]
  if not feasible:return
  tn=totals[3]*lr.numerator*lo.denominator+totals[1]*lo.numerator*lr.denominator
  td=scale*lr.denominator*lo.denominator
  new=None
  for key in feasible:
   rr=best[key];rr['feasible_points' if point else 'feasible_open_intervals']+=1
   currentE=rr['maxE'];currentT=rr['minT']
   def compare(record):
    previous=record['transfer_infimum']
    return tn*previous.denominator-td*previous.numerator
   improveE=currentE is None or E>currentE['E_numerator'] or (E==currentE['E_numerator'] and compare(currentE)<0)
   ct=None if currentT is None else compare(currentT)
   improveT=ct is None or ct<0 or (ct==0 and point and not currentT['point'])
   if improveE or improveT:
    if new is None:
     new=dict(beta_lower=lo,beta_upper=hi,point=point,E_numerator=E,denominator=scale,
              B_numerator=totals[1],C_numerator=totals[2],A_numerator=totals[3],
              floors_numerators=list(totals[4:]),transfer_infimum=Q(tn,td),
              transfer_infimum_attained=point or totals[1]==0)
    if improveE:rr['maxE']=dict(new)
    if improveT:rr['minT']=dict(new)
 for idx,(lo,changes) in enumerate(ordered):
  apply(changes,1)
  consider(lo,lo,True)
  apply(changes,-1)
  hi=points[idx+1] if idx+1<len(points) else None
  consider(lo,hi,False)
  if not positive:break
 summary=dict(country=country,rate=rate,positive=positive,units=len(raw),unique_endpoints=len(points),
              exact_endpoint_sha256=pointshash,canonical_intervals=interval_counts[0],band_intervals=interval_counts[1],
              unbounded_canonical_intervals=tail[0],unbounded_band_intervals=tail[1],
              domain_fully_enumerated=True,domain=('beta>0' if positive else 'beta=0'),
              evaluated_closed_points=(len(points)-1 if positive else 1),
              evaluated_open_cells=(len(points) if positive else 0),
              seconds=time.perf_counter()-t0,targets=targets,results=best)
 return summary,arrays,ints,p


def evaluate(arrays,ints,p,rate,beta,targets):
 """Independent direct exact point replay and original safety-guard replay."""
 ef,bf,cf,af=arrays;e,b,c,a=ints;scale=1<<p;lr=Q(rate);betaq=beta if isinstance(beta,Q) else Q(float(beta));dr=Q(1e-4)
 chosen=[];mins=[0,0,0];acc=[0,0,0,0];admitted=0
 ld,ln=lr.denominator,lr.numerator;bd,bn=betaq.denominator,betaq.numerator
 common=ld*bd
 for i in range(len(e)):
  u=[e[i][j]*common+ln*a[i][j]*bd+bn*b[i][j]*ld for j in range(13)]
  um=max(u);s=u.index(um);chosen.append(s)
  band_num=dr.numerator*max(scale,max(map(abs,e[i])))*common
  allow=[j for j in range(13) if (um-u[j])*dr.denominator<=band_num]
  admitted+=len(allow)
  for k,v in enumerate((e,b,c,a)):acc[k]+=v[i][s]
  for k,v in enumerate((e,b,c)):mins[k]+=min(v[i][j] for j in allow)
 exactfloors=[Q(v,scale) for v in mins]
 exactaccounts=dict(zip(('E','B','C','A'),(Q(v,scale) for v in acc)))
 exactaccounts['T']=lr*exactaccounts['A']+betaq*exactaccounts['B']
 exact_pass={k:all(v>=Q(floor_effective(float(t))) for v,t in zip(exactfloors,ts)) for k,ts in targets.items()}
 betaf=float(betaq);pc=rate*af;pb=betaf*bf;u=ef+pc+pb
 guard=32*np.finfo(float).eps*np.maximum(1.,np.max(abs(ef)+abs(pc)+abs(pb),axis=1))
 band=1e-4*np.maximum(1.,abs(ef).max(1))
 mask=u.max(1)[:,None]-u<=(band+guard)[:,None]
 gf=[math.fsum(np.where(mask,v,np.inf).min(1)) for v in (ef,bf,cf)]
 allbands=[]
 for bw in (0.,1e-6,1e-4):
  m=u.max(1)[:,None]-u<=(bw*np.maximum(1.,abs(ef).max(1))+guard)[:,None]
  minima=[math.fsum(np.where(m,v,np.inf).min(1)) for v in (ef,bf,cf)]
  allbands.append(dict(band=bw,floors=minima,passes={k:all(v>=floor_effective(float(t)) for v,t in zip(minima,ts)) for k,ts in targets.items()}))
 guarded_pass={k:all(v>=floor_effective(float(t)) for v,t in zip(gf,ts)) for k,ts in targets.items()}
 # Canonical mathematical allocation for the actual stored binary64 beta.
 if Q(betaf)!=betaq:
  selected=[]
  fb=Q(betaf);bd,bn=fb.denominator,fb.numerator;common=ld*bd
  for i in range(len(e)):
   u=[e[i][j]*common+ln*a[i][j]*bd+bn*b[i][j]*ld for j in range(13)]
   selected.append(u.index(max(u)))
 else:selected=chosen
 sh=hashlib.sha256(np.asarray(chosen,dtype='<i2').tobytes()).hexdigest()
 fh=hashlib.sha256(np.asarray(selected,dtype='<i2').tobytes()).hexdigest()
 return dict(beta_fraction=str(betaq),beta=betaf,accounts={k:float(v) for k,v in exactaccounts.items()},
             accounts_exact={k:str(v) for k,v in exactaccounts.items()},floors_exact=[str(v) for v in exactfloors],
             exact_pass=exact_pass,guarded_floors=gf,guarded_pass=guarded_pass,guarded_all_bands=allbands,assignment_sha256=sh,
             stored_float_assignment_sha256=fh,stored_float_same_allocation=sh==fh,admitted_actions=admitted)


def get_witness(s,arrays,ints,p,rate,targetkey,targets,objective,evaluated=None):
 if s is None:return None
 lo,hi=s['beta_lower'],s['beta_upper'];point=s['point']
 if point:tries=[lo]
 else:
  upper=lo+max(Q(1),abs(lo)) if hi is None else hi
  if objective=='maxE':tries=[(lo+upper)/2,lo+(upper-lo)/4,lo+3*(upper-lo)/4]
  else:
   # Different margins avoid relying on an unresolved float at a rational boundary.
   tries=[Q(float(lo))+Q(max(1,abs(float(lo))))*Q(m) for m in (1e-13,1e-12,1e-11,1e-10,1e-9,1e-8,1e-7,1e-6)]
   tries+=[(lo+upper)/2]
  tries=[Q(float(x)) for x in tries if x>lo and (hi is None or x<hi)]
 for b0 in tries:
  if evaluated is None:r=evaluate(arrays,ints,p,rate,b0,targets)
  else:
   if b0 not in evaluated:evaluated[b0]=evaluate(arrays,ints,p,rate,b0,targets)
   r=dict(evaluated[b0])
  if r['exact_pass'][targetkey] and r['guarded_pass'][targetkey] and r['stored_float_same_allocation'] and Q(r['accounts_exact']['E'])*s['denominator']==s['E_numerator']:
   assert all(Q(r['accounts_exact'][key])*s['denominator']==s[key+'_numerator'] for key in ('E','B','C','A'))
   assert all(x['passes'][targetkey] for x in r['guarded_all_bands'])
   r['transfer_gap_above_infimum']=float(Q(r['accounts_exact']['T'])-s['transfer_infimum'])
   r['objective']=objective
   return r
 return dict(witness_failure=True,reason='No tested safely interior stored-float policy preserves the optimum region and guard feasibility.')


def jsonable(x):
 if isinstance(x,Q):return str(x)
 if isinstance(x,dict):return {k:jsonable(v) for k,v in x.items()}
 if isinstance(x,list):return [jsonable(v) for v in x]
 return x


def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--database',type=Path,required=True);ap.add_argument('--repository',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--countries',nargs='*');ap.add_argument('--reuse-cache',action='store_true',help='Explicitly reuse existing exact national JSONs; default recomputes all cases.');args=ap.parse_args()
 assert hashlib.sha256(args.database.read_bytes()).hexdigest()==MATRIX_SHA
 args.output.mkdir(parents=True,exist_ok=True)
 rows=read(args.repository/'data/controlled/candidate_accounts.csv');anchor={r['country']:r for r in rows if r['id']==r['anchor_id']}
 base={r['country']:r for r in read(args.repository/'certificates/Frozen_Baselines.csv')}
 results=[];t0=time.perf_counter()
 with sqlite3.connect(args.database.resolve().as_uri()+'?mode=ro',uri=True) as db:
  for country,r in sorted(anchor.items()):
   if args.countries and country not in args.countries:continue
   raw=np.asarray(db.execute('SELECT net_econ_value,biodiversity,net_ghg_co2e FROM value WHERE country=? ORDER BY sdu,scenario_id',(country,)).fetchall(),float).reshape(-1,13,3)
   br=base[country];primary=[float(br['E0']),float(br['B0'])+.05*(float(br['Bmax'])-float(br['B0'])),float(br['C0'])]
   targets=dict(primary=primary,strict=[float(br['E0']),float(r['Bmin']),float(r['Cmin'])])
   prepared=exact_arrays(raw)
   for rate in RATES:
    cache=args.output/f'{country}_{rate:.2f}.json'
    if args.reuse_cache and cache.exists():
     results.append(json.loads(cache.read_text()));continue
    summary,arrays,ints,p=solve_country(country,raw,rate,float(r['beta'])>0,targets,args.output,prepared)
    summary['anchor_rate']=float(r['rate']);summary['anchor_beta']=float(r['beta'])
    evaluated={}
    for key,v in summary['results'].items():
     for objective in ('maxE','minT'):
      s=v[objective]
      if s is not None:
       s['witness']=get_witness(s,arrays,ints,p,rate,key,targets,objective,evaluated)
    cache.write_text(json.dumps(jsonable(summary),indent=2)+'\n')
    results.append(jsonable(summary))
    print(json.dumps({k:summary[k] for k in ('country','rate','units','unique_endpoints','seconds')})+' '+json.dumps({k:{o:None if v[o] is None else (float(Q(v[o]['E_numerator'],v[o]['denominator'])) if o=='maxE' else float(v[o]['transfer_infimum'])) for o in ('maxE','minT')} for k,v in summary['results'].items()}),flush=True)
 # Additive exact DP, both distinct rates required; positive status already fixed.
 countries=sorted({x['country'] for x in results});sels={}
 for target in ('primary','strict'):
  for regime in ('fixed','free'):
   for obj in ('maxE','minT'):
    states={0:(Q(0),[])}
    for country in countries:
     ns={}
     for x in results:
      if x['country']!=country or (regime=='fixed' and x['rate']!=x['anchor_rate']):continue
      s=x['results'][target][obj]
      if s is None:continue
      value=Q(s['E_numerator'],s['denominator']) if obj=='maxE' else -Q(s['transfer_infimum'])
      for mask,(v,path) in states.items():
       nm=mask|(1<<RATES.index(x['rate']));nv=v+value
       if nm not in ns or nv>ns[nm][0]:ns[nm]=(nv,path+[dict(country=country,rate=x['rate'],anchor_rate=x['anchor_rate'],**s)])
     states=ns
    selected=states.get(3)
    if selected:
     value,policies=selected
     sels[f'{target}_{regime}_{obj}']=dict(optimum_exact=str(value if obj=='maxE' else -value),optimum=float(value if obj=='maxE' else -value),policies=policies,
                  witness_complete=all(not x['witness'].get('witness_failure') for x in policies),countries_reassigned=sum(x['rate']!=x['anchor_rate'] for x in policies),
                  all_transfer_infima_attained=all(x['transfer_infimum_attained'] for x in policies))
     if sels[f'{target}_{regime}_{obj}']['witness_complete']:
      totals={k:sum(Q(x['witness']['accounts_exact'][k]) for x in policies) for k in ('E','C','T')}
      sels[f'{target}_{regime}_{obj}']['witness_totals']={k:float(v) for k,v in totals.items()}
      sels[f'{target}_{regime}_{obj}']['witness_totals_exact']={k:str(v) for k,v in totals.items()}
      if obj=='minT':sels[f'{target}_{regime}_{obj}']['transfer_gap']=float(totals['T']+value)
 report=dict(source_sha256=MATRIX_SHA,algorithm_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),reused_cache=args.reuse_cache,scope='Exhaustive continuous beta>0 per positive-status country, beta=0 per zero-status country, fixed lambda=.18/.27; both rates used; exact mathematical 1e-4 band and 1e-8 effective floors. Original guarded witnesses independently replayed.',countries=len(countries),rates=RATES,seconds=time.perf_counter()-t0,national_results=results,selections=sels)
 # Portable flat tables mirror the complete rational JSON certificate.
 def csvout(name,records):
  if not records:return
  with (args.output/name).open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
 summary_rows=[];policy_rows=[];coverage=[]
 for name,sel in sels.items():
  target,regime,obj=name.split('_')
  summary_rows.append(dict(target=target,regime=regime,objective=obj,exact_objective=sel['optimum_exact'],objective_value=sel['optimum'],witness_E=sel.get('witness_totals',{}).get('E'),witness_C=sel.get('witness_totals',{}).get('C'),witness_T=sel.get('witness_totals',{}).get('T'),objective_gap=sel.get('transfer_gap',0.0),reassigned_countries=sel['countries_reassigned'],witness_complete=sel['witness_complete'],transfer_infima_attained=sel['all_transfer_infima_attained']))
  for pp in sel['policies']:
   ww=pp['witness'];acct=ww.get('accounts',{})
   policy_rows.append(dict(target=target,regime=regime,objective=obj,country=pp['country'],rate=pp['rate'],anchor_rate=pp['anchor_rate'],beta=ww.get('beta'),beta_exact=ww.get('beta_fraction'),region_lower=pp['beta_lower'],region_upper=pp['beta_upper'],region_is_point=pp['point'],transfer_infimum_attained=pp['transfer_infimum_attained'],E=acct.get('E'),B=acct.get('B'),C=acct.get('C'),T=acct.get('T'),transfer_infimum=pp['transfer_infimum'],transfer_gap=ww.get('transfer_gap_above_infimum'),E_min=ww.get('guarded_floors',[None]*3)[0],B_min=ww.get('guarded_floors',[None]*3)[1],C_min=ww.get('guarded_floors',[None]*3)[2],assignment_sha256=ww.get('assignment_sha256')))
 for rr in results:
  cc={k:rr[k] for k in ('country','rate','positive','units','unique_endpoints','exact_endpoint_sha256','canonical_intervals','band_intervals','unbounded_canonical_intervals','unbounded_band_intervals','domain_fully_enumerated','domain','evaluated_closed_points','evaluated_open_cells')}
  for target in ('primary','strict'):
   cc[target+'_feasible_points']=rr['results'][target]['feasible_points'];cc[target+'_feasible_open_intervals']=rr['results'][target]['feasible_open_intervals']
  coverage.append(cc)
 csvout('continuous_summary.csv',summary_rows);csvout('continuous_policies.csv',policy_rows);csvout('continuous_coverage.csv',coverage)
 (args.output/'continuous_summary.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps({k:{j:v[j] for j in ('optimum','witness_complete','countries_reassigned','witness_totals','transfer_gap') if j in v} for k,v in sels.items()},indent=2),flush=True)
if __name__=='__main__':main()
