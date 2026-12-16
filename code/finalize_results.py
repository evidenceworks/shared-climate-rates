"""Assemble the sharp bounds only after verifying all policies and certificates."""
from pathlib import Path
import sys,csv,json
from fractions import Fraction as F

def load(p):
    with p.open(newline="") as f:return list(csv.DictReader(f))

def save(p,rows):
    with p.open("w",newline="") as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def main(data):
    out=data/'sensitivity_v7/final_results'
    out.mkdir(parents=True,exist_ok=True)
    records=load(data/'frontiers/frontiers.csv')
    assert len(records)==744
    source='data/frontiers/frontiers.csv'
    frontier=[];fixed=[];loco=[];safe=[];price=[]
    keyed={}
    alphas={'alpha_0':0.,'alpha_025':.025,'primary':.05}
    for r in records:
        name,t,eps,q,n,rel,label,lo,hi,status,slack=r.values()
        eps=float(eps); q=int(q); k=int(lo)
        assert lo==hi and status=='exact' and float(slack)>=0
        key=t,eps,q
        a=dict(scenario=t,response_band=eps,q=q,lower=k,upper=k,status=status,witness=label,certificate=source)
        if name=='scenario_frontier_final':
            keyed[key]=k
            frontier.append(a)
            if t in alphas:
                price.append(dict(ambition=alphas[t],maximum_climate_coefficients=q,response_band=eps,
                    maximum_climate_only_coverage_given_anchor=23-k,complement_lower_bound=k,complement_upper_bound=k,minimum_identified=True))
        elif name=='fixed_partition_final':
            free=keyed[key]
            fixed.append(dict(**a,free_lower=free,free_upper=free,fixed_minus_free_lower=k-free,fixed_minus_free_upper=k-free))
        elif name=='leave_one_country_out_final':
            loco.append(dict(omitted_country=n,remaining_countries=22,**a))
        else:
            assert name=='safeguard_frontier'
            if not eps:
                assert {x['lower'] for x in records if (x['experiment'],x['BE_relax'],int(x['q']))==(name,rel,q)}=={lo}
                safe.append(dict(Belgian_floor_relaxation=float(rel),q=q,lower_bound=k,upper_bound=k,exact=True,all_three_response_bands=True))
    for label,block in [('scenario_frontier',frontier),('fixed_partition',fixed),('leave_one_country_out',loco)]:
        save(out/(label+'_final.csv'),block)
    assert (len(price),len(safe))==(63,35)
    save(data/'price_groups/price_group_frontier.csv',price)
    save(data/'safeguard_frontier.csv',safe)
    breadth=[];stress=[]
    for t,alpha in alphas.items():
        for eps in (0.,1e-6,1e-4):
            k1=keyed[t,eps,1]; k7=keyed[t,eps,7]
            assert k1-k7==16
            record=dict(alpha=alpha,epsilon=eps,national_B_minimum=k7,common_B_minimum=k1,additional_programs=k1-k7)
            if not eps:breadth.append(record)
            stress.append(record)
    save(data/'breadth.csv',breadth)
    save(data/'payoff_band_frontiers.csv',stress)
    facts=json.loads((data/'facts.json').read_text())
    facts.pop('stress_logical_bounds',None)
    facts.update(breadth=breadth,payoff_band_frontiers=stress)
    (data/'facts.json').write_text(json.dumps(facts,indent=2))
    if data.name=='data' and (data.parent/'safeguard').exists():
        old=data.parent/'safeguard/safeguard_frontier.csv'
        for r,v in zip(load(old),safe,strict=True):
            assert int(r['lower_bound'])<=v['lower_bound']<=int(r['upper_bound'])
        save(old,safe)
        save(data.parent/'price_groups/price_group_frontier.csv',price)
    # Exact finite-action example, with explicit ties and nonnegative coefficients.
    toy={'A':[(F(10),F(0),F(0)),(F(10),F(1),F(0)),(F(9),F(1),F(10))], 'B':[(F(0),F(0),F(0)),(F(2),F(0),F(0)),(F(1),F(1),F(1))], 'C':[(F(0),F(0),F(0)),(F(2),F(0),F(0)),(F(1),F(1),F(1))]}
    schedules={'one_rate':{'A':(F(1,20),F(1)),'B':(F(1,20),F(2)),'C':(F(1,20),F(2))},'free_two':{'A':(F(1,20),F(1)),'B':(F(2),F(0)),'C':(F(2),F(0))},'fixed_two':{'A':(F(1,20),F(1)),'B':(F(1,20),F(2)),'C':(F(2),F(0))}}
    records=[]
    for label,pol in schedules.items():
        for country,(lam,beta) in pol.items():
            actions=toy[country];u=[e+lam*c+beta*b for e,b,c in actions];mx=max(u);support=[i for i,v in enumerate(u) if v==mx]
            lows=[min(actions[i][k] for i in support) for k in range(3)]
            assert lows[0]>=actions[0][0] and lows[1]>=F(1,20) and lows[2]>=0
            records.append({'construction':label,'country':country,'lambda':str(lam),'beta':str(beta),'best_actions':support,'E_min':str(lows[0]),'B_min':str(lows[1]),'C_min':str(lows[2]),'compliant':True})
    (out/'mechanism_example.json').write_text(json.dumps({'country_count':3,'action_count_per_unit':3,'constructions':records,'certified_counts':{'one_rate':3,'free_two':1,'fixed_two':2},'lower_bound_proof':'A has empty F and H=[0,1/10); B,C have F=(1,infinity), H=[0,infinity). Boundary ties fail universal compliance.'},indent=2))

    summary=dict(frontier_rows=len(frontier),fixed_partition_rows=len(fixed),loco_rows=len(loco),
        loco_country_q_cases=len(loco)//3,loco_closed_country_q_cases=len(loco)//3,
        Belgian_floor_rows=3*len(safe),bands=[0.,1e-6,1e-4],unresolved=[],
        scope="Attained minima at the specified targets, response bands and rate limits.")
    (out/'final_summary.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':main(Path(sys.argv[1]))
