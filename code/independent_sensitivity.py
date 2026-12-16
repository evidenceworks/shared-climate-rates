"""Exact scalar support audit and conditional safeguard sensitivity.

Pairwise half-line intersections deliberately provide an independent route
from the original stack-based affine-envelope calculation. Whole-policy
feasibility and coverage lower bounds remain separate objects.
"""

from pathlib import Path
from fractions import Fraction as F
from collections import defaultdict
from itertools import combinations
import argparse, csv, hashlib, json, math, sqlite3, time
import numpy as np

SHA = 'f82ee0744c2eb30c6b72f5fbc993a42645ebb09264917f9b940198a02c36497d'
BANDS = (0., 1e-6, 1e-4)

def dump_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def ff(v):
    return F.from_float(float(v))

def encode(v):
    return None if v is None else str(v)

def pairwise_cells(intercepts, slopes):
    """Positive-length support regions, including persistent affine ties."""
    grouped = {}
    for k, (intercept, slope) in enumerate(zip(intercepts, slopes)):
        if slope not in grouped or intercept > grouped[slope][0]:
            grouped[slope] = (intercept, [k])
        elif intercept == grouped[slope][0]:
            grouped[slope][1].append(k)
    lines = [(slope, intercept, actions) for slope, (intercept, actions) in grouped.items()]
    regions = []
    for a, e, actions in lines:
        lo, hi = F(0), None
        for at, et, _ in lines:
            if a == at:
                continue
            cut = (et-e)/(a-at)
            if a > at:
                lo = max(lo, cut)
            else:
                hi = cut if hi is None else min(hi, cut)
        if hi is None or lo < hi:
            regions.append((lo, hi, actions))
    regions.sort(key=lambda x:x[0])
    assert regions and regions[0][0] == 0 and regions[-1][1] is None
    assert all(x[1] == y[0] for x,y in zip(regions,regions[1:]))
    return regions

def scalar_outcomes(e,b,c,fixed_lambda=None):
    # Use a common dyadic scale; compare rational bounds by cross-products.
    a = np.maximum(c-c[:,[0]], 0.)
    ratios = [[float(v).as_integer_ratio() for v in x.flat] for x in (e,b,c,a)]
    power = max(d.bit_length()-1 for rr in ratios for _,d in rr)
    scale = 1 << power
    blocks = [[n << (power-d.bit_length()+1) for n,d in rr] for rr in ratios]
    lam = None if fixed_lambda is None else ff(fixed_lambda)
    changes = defaultdict(lambda:[0,0,0])
    totals = [0,0,0]
    segments = 0
    for i in range(len(e)):
        er,br,cr,ar = (x[13*i:13*i+13] for x in blocks)
        if lam is None:
            intercepts, slopes = er,ar
        else:
            intercepts = [x*lam.denominator+lam.numerator*y for x,y in zip(er,ar)]
            slopes = [x*lam.denominator for x in br]
        grouped = {}
        for k,(h,m) in enumerate(zip(intercepts,slopes)):
            if m not in grouped or h > grouped[m][0]:
                grouped[m] = (h,[k])
            elif h == grouped[m][0]:
                grouped[m][1].append(k)
        lines = [(m,h,actions) for m,(h,actions) in grouped.items()]
        cells = []
        for m,h,actions in lines:
            ln,ld = 0,1
            hn,hd = None,None
            for mt,ht,_ in lines:
                den,num = m-mt,ht-h
                if den > 0:
                    if num*ld > ln*den:
                        ln,ld = num,den
                elif den < 0:
                    num,den = -num,-den
                    if hn is None or num*hd < hn*den:
                        hn,hd = num,den
                if hn is not None and ln*hd >= hn*ld:
                    break
            else:
                cells.append((F(ln,ld),None if hn is None else F(hn,hd),actions))
        cells.sort(key=lambda x:x[0])
        assert cells and cells[0][0] == 0 and cells[-1][1] is None
        assert all(x[1] == y[0] for x,y in zip(cells,cells[1:]))
        segments += len(cells)
        previous = None
        for left,_,actions in cells:
            vals = [min(x[j] for j in actions) for x in (er,br,cr)]
            if previous is None:
                for j,v in enumerate(vals): totals[j] += v
            else:
                change = changes[left]
                for j,v in enumerate(vals): change[j] += v-previous[j]
            previous = vals
    result=[];left=F(0)
    for right in sorted(changes)+[None]:
        result.append((left,right,tuple(F(v,scale) for v in totals)))
        if right is not None:
            for j,v in enumerate(changes[right]): totals[j] += v
            left=right
    return result,segments

SCENARIOS = [
    ('alpha_0',0.,0.,0.),('alpha_025',.025,0.,0.),('primary',.05,0.,0.),
    ('economic_floor_minus_1pct',.05,-.01,0.),('economic_floor_plus_1pct',.05,.01,0.),
    ('climate_floor_minus_1pct',.05,0.,-.01),('climate_floor_plus_1pct',.05,0.,.01)]

def targets(base,scenario):
    _,alpha,de,dc=scenario
    e0,c0=float(base['E0']),float(base['C0'])
    raw=np.array([e0+de*abs(e0), float(base['B0'])+alpha*(float(base['Bmax'])-float(base['B0'])), c0+dc*abs(c0)])
    # Match the protected source model's effective float64 target convention.
    effective=raw-1e-8*np.maximum(1.,abs(raw))
    return raw,[ff(v) for v in effective]

def compliant_regions(cells,effective):
    spans=[]
    for lo,hi,vals in cells:
        if all(x>=y for x,y in zip(vals,effective)):
            if spans and spans[-1][1]==lo:
                spans[-1]=(spans[-1][0],hi)
            else:
                spans.append((lo,hi))
    return spans

def rate_mask(regions,rate,names):
    return sum(1<<j for j,n in enumerate(names) if any(lo<rate and (hi is None or rate<hi) for lo,hi in regions[n]))

def masks_for(regions,cutoff=None):
    names=sorted(regions)
    cuts={F(0)}|({cutoff} if cutoff is not None else set())|{v for spans in regions.values() for pair in spans for v in pair if v is not None}
    cuts=sorted(cuts); allm={};lowm={}
    for lo,hi in zip(cuts,cuts[1:]+[None]):
        p=(lo+hi)/2 if hi is not None else lo+1
        m=rate_mask(regions,p,names)
        allm.setdefault(m,p)
        if cutoff is None or p<cutoff:
            lowm.setdefault(m,p)
    return names,allm,lowm

def coverage_dp(regions,cutoff,max_q=7):
    names,allm,lowm=masks_for(regions,cutoff)
    states={m:(p,) for m,p in lowm.items()};rows=[]
    for q in range(1,max_q+1):
        if q>1:
            nxt={}
            for m,prices in states.items():
                for add,p in allm.items():
                    nxt.setdefault(m|add,prices+(p,))
            states=nxt
        best=max(states,key=lambda m:(m.bit_count(),-m))
        rows.append({'q':q,'coverage':best.bit_count(),'lower':len(names)-best.bit_count(),'prices':states[best], 'covered':[n for j,n in enumerate(names) if best&(1<<j)],'states':len(states)})
    return rows

def response_minima(arr,lam,beta):
    e,b,c=arr;a=np.maximum(c-c[:,[0]],0.)
    cp,bp=lam*a,beta*b;pay=e+cp+bp
    gap=pay.max(1)[:,None]-pay
    guard=32*np.finfo(float).eps*np.maximum(1.,(abs(e)+abs(cp)+abs(bp)).max(1))
    scale=np.maximum(1.,abs(e).max(1))
    rows=[]
    for band in BANDS:
        admit=gap<=band*scale[:,None]+guard[:,None]
        low=[math.fsum(np.min(np.where(admit,x,np.inf),axis=1)) for x in (e,b,c)]
        rows.append(low)
    return rows

def assess_minima(minima,raw,effective):
    return [{'band':band,'pass':all(x>=float(y) for x,y in zip(low,effective)), 'E_min':low[0],'B_min':low[1],'C20_min':low[2], 'margin':min((x-y)/max(1.,abs(y)) for x,y in zip(low,raw))} for band,low in zip(BANDS,minima)]

def evaluate(arr,lam,beta,raw,effective):
    return assess_minima(response_minima(arr,lam,beta),raw,effective)

def regional_E_upper(arr,cutoff):
    """Exact regional dominance bound, independent of stored witness choices."""
    e,b,c=arr;a=np.maximum(c-c[:,[0]],0.)
    upper=F(0);removed=0;least=None
    for i in range(len(e)):
        er,br,ar=([ff(v) for v in x[i]] for x in (e,b,a))
        keep=[]
        for s in range(13):
            advantage=None
            for t in range(13):
                if ar[t]>=ar[s] and br[t]>=br[s]:
                    d=er[t]-er[s]+cutoff*(ar[t]-ar[s])
                    if d>0:advantage=d;break
            if advantage is None:keep.append(er[s])
            else:
                removed+=1;least=advantage if least is None else min(least,advantage)
        assert keep;upper+=max(keep)
    return {'cutoff':str(cutoff),'upper_E':str(upper),'removed_actions':removed,'minimum_advantage':str(least)}

def exact_cost_envelope(name,K):
    lines={q:F(k) for q,k in enumerate(K,1)}
    cuts={F(0)}|{(lines[p]-lines[q])/F(q-p) for p,q in combinations(lines,2) if (lines[p]-lines[q])/F(q-p)>0}
    rows=[]
    for r in sorted(cuts):
        costs={q:q*r+k for q,k in lines.items()};minimum=min(costs.values())
        ties=[q for q,v in costs.items() if v==minimum]
        if len(ties)>1:
            rows.append({'frontier':name,'region':'breakpoint','left':str(r),'right':str(r),'optimal_q':';'.join(map(str,ties))})
    # Maximal intervals of the actual lower envelope, not every pair intersection.
    relevant=sorted({F(0)}|{F(row['left']) for row in rows})
    for left,right in zip(relevant,relevant[1:]+[None]):
        r=(left+right)/2 if right is not None else left+1
        costs={q:q*r+k for q,k in lines.items()};m=min(costs.values());ties=[q for q,v in costs.items() if v==m]
        rows.append({'frontier':name,'region':'open_interval','left':str(left),'right':'infinity' if right is None else str(right),'optimal_q':';'.join(map(str,ties))})
    return rows

def main(args):
    started=time.perf_counter();repo=args.repository.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    assert hashlib.sha256(args.database.read_bytes()).hexdigest()==SHA
    base={r['country']:r for r in csv.DictReader((repo/'certificates/Frozen_Baselines.csv').open())}
    mats={};regions={s[0]:{} for s in SCENARIOS};source_rows=[]
    with sqlite3.connect(args.database.resolve().as_uri()+'?mode=ro',uri=True) as db:
        schema=[r[1] for r in db.execute('pragma table_info(value)')]
        for country,row in base.items():
            x=np.array(db.execute('select net_econ_value,biodiversity,net_ghg_co2e from value where country=? order by sdu,scenario_id',(country,)).fetchall()).reshape(-1,13,3)
            arr=tuple(x[:,:,k] for k in range(3));mats[country]=arr
            cells,n=scalar_outcomes(*arr)
            for scenario in SCENARIOS:
                regions[scenario[0]][country]=compliant_regions(cells,targets(row,scenario)[1])
            source_rows.append({'country':country,'units':len(x),'positive_length_unit_segments':n,'country_open_cells':len(cells)})
            print('PAIRWISE',country,'cells',len(cells),'elapsed',round(time.perf_counter()-started,2),flush=True)
    dump_csv(out/'independent_envelope_counts.csv',source_rows)
    (out/'exact_scenario_intervals.json').write_text(json.dumps({s:{n:[[encode(a),encode(b)] for a,b in spans] for n,spans in reg.items()} for s,reg in regions.items()},indent=2))
    # Compare complete independently generated regions with baseline replay.
    comparisons=[]
    if args.baseline_intervals:
        old=json.loads(args.baseline_intervals.read_text())['regions_by_ambition']
        for alpha,sname in [('0.0','alpha_0'),('0.025','alpha_025'),('0.05','primary')]:
            for n,pairs in old[alpha].items():
                original=[tuple(None if v is None else F(int(v['numerator']),int(v['denominator'])) for v in pair) for pair in pairs]
                comparisons.append({'scenario':sname,'country':n,'identical_regions':original==regions[sname][n]})
        assert all(r['identical_regions'] for r in comparisons)
        dump_csv(out/'independent_interval_comparison.csv',comparisons)
    # All-beta regional certificates: Belgium for all countries, Slovenia when Belgium is removed.
    romania=regions['primary']['Romania'][0][0]
    austria=regions['primary']['Austria'][0][0]
    anchors={
        'Belgium_primary':{'country':'Belgium',**regional_E_upper(mats['Belgium'],F(269,1000))},
        'Belgium_relaxed':{'country':'Belgium',**regional_E_upper(mats['Belgium'],austria)},
        'Slovenia':{'country':'Slovenia',**regional_E_upper(mats['Slovenia'],romania)}}
    (out/'independent_anchor_certificates.json').write_text(json.dumps(anchors,indent=2))
    frontier=[];dp_cache={}
    for scenario in SCENARIOS:
        name=scenario[0];anchor=anchors['Belgium_relaxed' if scenario[2]<0 else 'Belgium_primary']
        assert F(anchor['upper_E'])<targets(base['Belgium'],scenario)[1][0]
        dp=coverage_dp(regions[name],F(anchor['cutoff']));dp_cache[name]=dp
        for row in dp:
            frontier.append({'scenario':name,'q':row['q'],'climate_only_coverage_bound':row['coverage'],'complement_lower_bound':row['lower'],'coverage_witness_prices':';'.join(str(float(v)) for v in row['prices']),'dp_states':row['states'],'anchor_country':'Belgium','anchor_cutoff':anchor['cutoff']})
    dump_csv(out/'independent_coverage_lower_bounds.csv',frontier)
    # Candidate whole policies, with coefficients preserved, are independently rechecked.
    policies=defaultdict(list)
    for r in csv.DictReader((repo/'certificates/price_groups.csv').open()):
        policies[('original_alpha_'+r['ambition'],int(r['maximum_climate_coefficients']))].append((r['country'],float(r['lambda_climate']),float(r['beta_B'])))
    for r in csv.DictReader((repo/'certificates/safeguard_frontier_policies.csv').open()):
        policies[('Belgium_relaxed',int(r['q']))].append((r['country'],float(r['lambda_climate']),float(r['beta_B'])))
    fixed=[(r['country'],float(r['lambda_climate']),float(r['beta_B'])) for r in csv.DictReader((repo/'data/fixed_groups/fixed_group_policies.csv').open())]
    policies[('CEE_fixed',2)]=fixed
    policy_checks=[];policy_summaries=[];minima_cache={}
    def evaluate_policy(country,lam,beta,raw,eff):
        key=country,lam,beta
        if key not in minima_cache:
            minima_cache[key]=response_minima(mats[country],lam,beta)
        return assess_minima(minima_cache[key],raw,eff)
    for scenario in SCENARIOS:
        for (tag,q),pol in policies.items():
            passes=[]
            for country,lam,beta in pol:
                raw,eff=targets(base[country],scenario)
                tests=evaluate_policy(country,lam,beta,raw,eff)
                for t in tests:
                    policy_checks.append({'scenario':scenario[0],'construction':tag,'q':q,'country':country,'lambda':lam,'beta':beta,**t})
                passes.append(all(t['pass'] for t in tests))
            policy_summaries.append({'scenario':scenario[0],'construction':tag,'q':q,'actual_distinct_rates':len({p[1] for p in pol}),'positive_B':sum(p[2]>0 for p in pol),'complete_23':len(pol)==23 and len({p[0] for p in pol})==23,'all_bands_pass':all(passes)})
    dump_csv(out/'existing_policy_scenario_checks.csv',policy_checks)
    dump_csv(out/'existing_policy_scenario_summary.csv',policy_summaries)
    bounds=[]
    for row in frontier:
        candidates=[r['positive_B'] for r in policy_summaries if r['scenario']==row['scenario'] and r['q']<=row['q'] and r['complete_23'] and r['all_bands_pass']]
        upper=min(candidates) if candidates else None
        assert upper is None or upper>=row['complement_lower_bound']
        bounds.append({**row,'complement_upper_bound':upper,'status':'exact' if upper==row['complement_lower_bound'] else 'bounded' if upper is not None else 'lower_bound_only'})
    dump_csv(out/'scenario_frontier_initial_bounds.csv',bounds)
    # Fixed-group necessary bounds at each ambition. Regional anchors are economic, not alpha-dependent.
    groups={'CEE-11':[n for n,b in base.items() if b['cee11']=='True'],'Other twelve countries':[n for n,b in base.items() if b['cee11']=='False']}
    fixed_lower=[]
    for name in ['alpha_0','alpha_025','primary']:
        count=0
        for group,names in groups.items():
            anchor=anchors['Slovenia' if group=='CEE-11' else 'Belgium_primary']
            _,_,low=masks_for({n:regions[name][n] for n in names},F(anchor['cutoff']))
            m=max(low,key=int.bit_count);covered=m.bit_count();count+=len(names)-covered
            fixed_lower.append({'scenario':name,'group':group,'n':len(names),'maximum_climate_only_coverage':covered,'complement_lower_bound':len(names)-covered,'climate_price_witness':float(low[m]),'anchor':anchor['country'],'cutoff':anchor['cutoff']})
        fixed_lower.append({'scenario':name,'group':'Total','n':23,'maximum_climate_only_coverage':23-count,'complement_lower_bound':count,'climate_price_witness':'','anchor':'both','cutoff':''})
    dump_csv(out/'fixed_partition_lower_bounds.csv',fixed_lower)
    # LOCO: retain only verified whole-policy country rows, and recompute interval coverage.
    loco=[]
    checked={}
    for (tag,q),pol in policies.items():
        checked[(tag,q)]={n:(lam,beta,all(t['pass'] for t in evaluate_policy(n,lam,beta,*targets(base[n],SCENARIOS[2])))) for n,lam,beta in pol}
    for omitted in sorted(base):
        reg={n:sp for n,sp in regions['primary'].items() if n!=omitted}
        anchor=anchors['Slovenia' if omitted=='Belgium' else 'Belgium_primary']
        dp=coverage_dp(reg,F(anchor['cutoff']))
        for row in dp:
            candidates=[]
            for key,pol in checked.items():
                selected={n:v for n,v in pol.items() if n!=omitted}
                if len(selected)==22 and len({v[0] for v in selected.values()})<=row['q'] and all(v[2] for v in selected.values()):
                    candidates.append((sum(v[1]>0 for v in selected.values()),key))
            upper,key=min(candidates) if candidates else (None,None)
            assert upper is None or upper>=row['lower']
            loco.append({'omitted_country':omitted,'q':row['q'],'remaining_countries':22,'lower':row['lower'],'upper':upper,'status':'exact' if upper==row['lower'] else 'bounded','anchor_country':anchor['country'],'witness':str(key)})
    dump_csv(out/'leave_one_country_out.csv',loco)
    costs=[]
    for name,K in [('primary',[20,14,11,9,7,5,4]),('Belgium_3_or_5pct_relaxed',[19,13,10,8,6,5,4]),('alpha_0',[18,10,5,3,2])]:
        costs+=exact_cost_envelope(name,K)
    dump_csv(out/'administrative_cost_envelopes.csv',costs)
    report={'source_sha256':SHA,'source_unchanged':hashlib.sha256(args.database.read_bytes()).hexdigest()==SHA,'seconds':time.perf_counter()-started,'countries':len(base),'units':sum(len(v[0]) for v in mats.values()),'scenarios':SCENARIOS,'independent_interval_comparisons':len(comparisons),'all_comparisons_equal':all(r['identical_regions'] for r in comparisons),'source_components':schema,'loco_exact':sum(r['status']=='exact' for r in loco),'loco_cases':len(loco),'policy_checks':len(policy_checks),'interpretation':'Lower bounds use exact intervals plus regional impossibility. Initial upper bounds only reuse complete verified released constructions. They are not unrestricted optimizations.'}
    (out/'independent_summary.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repository',type=Path,required=True);p.add_argument('--database',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--baseline-intervals',type=Path)
    main(p.parse_args())
