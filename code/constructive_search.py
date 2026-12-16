"""Finite, explicitly bounded searches for complete sensitivity witnesses."""
from independent_sensitivity import *

def main(args):
    t0=time.perf_counter();repo=args.repository.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    bases={r['country']:r for r in csv.DictReader((repo/'certificates/Frozen_Baselines.csv').open())}
    regions=json.loads((args.previous/'exact_scenario_intervals.json').read_text())
    regions={name:{n:[(F(a),None if b is None else F(b)) for a,b in sp] for n,sp in reg.items()} for name,reg in regions.items()}
    mats={}
    with sqlite3.connect(args.database.resolve().as_uri()+'?mode=ro',uri=True) as db:
        for n in bases:
            x=np.array(db.execute('select net_econ_value,biodiversity,net_ghg_co2e from value where country=? order by sdu,scenario_id',(n,)).fetchall()).reshape(-1,13,3)
            mats[n]=tuple(x[:,:,k] for k in range(3))
    from functools import lru_cache
    @lru_cache(maxsize=4)
    def rate_cells(country,lam):
        return scalar_outcomes(*mats[country],fixed_lambda=lam)[0]
    cache={};searches=[];certs=[]
    def pick(country,lam,scenario):
        key=(country,lam,scenario[0])
        if key in cache:return cache[key]
        arr=mats[country];raw,eff=targets(bases[country],scenario)
        zero=evaluate(arr,lam,0.,raw,eff)
        if all(r['pass'] for r in zero):
            answer=(0.,zero);searches.append({'country':country,'lambda':lam,'scenario':scenario[0],'exact_feasible_cells':'not_needed','status':'zero_complement'});cache[key]=answer;return answer
        cells=rate_cells(country,lam)
        feasible=[(lo,hi,vals) for lo,hi,vals in cells if all(v>=bound for v,bound in zip(vals,eff))]
        feasible.sort(key=lambda r:min((float(v)-x)/max(1.,abs(x)) for v,x in zip(r[2],raw)),reverse=True)
        found=None
        for lo,hi,vals in feasible:
            for weight in [F(1,2),F(1,4),F(3,4)]:
                beta=float(lo+weight*(hi-lo) if hi is not None else lo+max(F(1),abs(lo))/2)
                checks=evaluate(arr,lam,beta,raw,eff)
                if all(r['pass'] for r in checks):found=(beta,checks);break
            if found:break
        searches.append({'country':country,'lambda':lam,'scenario':scenario[0],'exact_feasible_cells':len(feasible),'status':'robust_witness' if found else 'unresolved_band' if feasible else 'fixed_rate_impossible_exact'})
        print('SEARCH',country,scenario[0],lam,searches[-1]['status'],len(feasible),'time',round(time.perf_counter()-t0,1),flush=True)
        cache[key]=found;return found
    tasks=[]
    # Rates chosen from independent climate-only cells, not by inspecting monetary outcomes.
    primary=SCENARIOS[2];zero=SCENARIOS[0];mid=SCENARIOS[1]
    low_mid=float((regions['alpha_025']['Austria'][0][0]+F(269,1000))/2)
    _,masks,low=masks_for(regions['alpha_025'],F(269,1000))
    high_mid=float(coverage_dp(regions['alpha_025'],F(269,1000),2)[1]['prices'][1])
    tasks += [('alpha025_common',mid,{n:[low_mid] for n in bases})]
    tasks += [('alpha025_free2',mid,{n:[low_mid,high_mid] for n in bases})]
    cee0=float((regions['alpha_0']['Bulgaria'][0][0]+regions['alpha_0']['Slovenia'][0][1])/2)
    tasks += [('alpha0_CEE_fixed',zero,{n:[cee0 if r['cee11']=='True' else .18] for n,r in bases.items()})]
    tasks += [('alpha025_CEE_fixed',mid,{n:[.27 if r['cee11']=='True' else low_mid] for n,r in bases.items()})]
    # Economic tightening: search beta at the protected common coefficient.
    tasks += [('Eplus1_common',SCENARIOS[4],{n:[.18] for n in bases})]
    # A low common rate from the primary Austrian interval tests the no-Belgium case.
    lo_no=float((regions['primary']['Austria'][0][0]+regions['primary']['Slovenia'][0][1])/2)
    tasks += [('without_Belgium_common',primary,{n:[lo_no] for n in bases if n!='Belgium'})]
    allpol=[];allchecks=[];summary=[]
    for label,scenario,choices in tasks:
        pol=[];failed=[]
        for n,lams in choices.items():
            chosen=None
            raw,eff=targets(bases[n],scenario)
            for lam in lams:
                tests=evaluate(mats[n],lam,0.,raw,eff)
                if all(r['pass'] for r in tests):chosen=(lam,0.,tests);break
            if chosen is None:
                for lam in lams:
                    result=pick(n,lam,scenario)
                    if result is not None:chosen=(lam,*result);break
            if chosen is None:failed.append(n);continue
            lam,beta,tests=chosen
            pol.append({'construction':label,'scenario':scenario[0],'country':n,'lambda':lam,'beta':beta})
            allchecks.extend({'construction':label,'scenario':scenario[0],'country':n,'lambda':lam,'beta':beta,**r} for r in tests)
        allpol.extend(pol)
        summary.append({'construction':label,'scenario':scenario[0],'expected_countries':len(choices),'verified_countries':len(pol),'complete':not failed,'failed_countries':';'.join(failed),'distinct_rates':len({r['lambda'] for r in pol}),'positive_B':sum(r['beta']>0 for r in pol)})
        print('CONSTRUCTION',summary[-1],flush=True)
        dump_csv(out/'search_log.csv',searches);dump_csv(out/'new_policy_witnesses.csv',allpol);dump_csv(out/'new_policy_checks.csv',allchecks);dump_csv(out/'new_policy_summary.csv',summary)
    # Sharper all-beta Slovenian cutoffs tied to the first excluded coverage gain.
    for scenario,country in [(zero,'Romania'),(mid,'Bulgaria')]:
        cutoff=regions[scenario[0]][country][0][0]
        cert=regional_E_upper(mats['Slovenia'],cutoff)
        assert F(cert['upper_E'])<targets(bases['Slovenia'],scenario)[1][0]
        names=[n for n,b in bases.items() if b['cee11']=='True']
        _,_,low=masks_for({n:regions[scenario[0]][n] for n in names},cutoff)
        certs.append({'scenario':scenario[0],'country':'Slovenia','boundary_country':country,**cert,'fixed_CEE_coverage':max(m.bit_count() for m in low)})
    (out/'stronger_fixed_group_anchors.json').write_text(json.dumps(certs,indent=2))
    (out/'search_summary.json').write_text(json.dumps({'seconds':time.perf_counter()-t0,'source_sha256':SHA,'source_unchanged':hashlib.sha256(args.database.read_bytes()).hexdigest()==SHA,'construction_summary':summary,'scope':'Exhaustive exact beta cells at the declared fixed climate rates. Whole-policy witnesses provide upper bounds; global exactness requires independent coverage and exclusion lower bounds.'},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repository',type=Path,required=True);p.add_argument('--database',type=Path,required=True);p.add_argument('--previous',type=Path,required=True);p.add_argument('--output',type=Path,required=True);main(p.parse_args())
