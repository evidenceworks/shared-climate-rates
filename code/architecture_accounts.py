"""Evaluate minimum-reach architectures and a finite-menu secondary choice.

Every payoff and account is recomputed from all original source actions.
The secondary optimization holds the two baseline climate rates fixed.
"""
from pathlib import Path
from fractions import Fraction
import argparse, csv, hashlib, json, math, sqlite3, time
from collections import defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SHA = 'f82ee0744c2eb30c6b72f5fbc993a42645ebb09264917f9b940198a02c36497d'
BANDS = (0., 1e-6, 1e-4)

def read_csv(path):
    with Path(path).open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def write_csv(path, rows):
    if not rows:return
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def total(a):return math.fsum(np.asarray(a).ravel().tolist())
def digest(a):return hashlib.sha256(np.asarray(a,dtype='<i2').tobytes()).hexdigest()

def load(database):
    if hashlib.sha256(Path(database).read_bytes()).hexdigest()!=SHA:raise ValueError('Source digest differs')
    base={r['country']:r for r in read_csv(ROOT/'certificates/Frozen_Baselines.csv')}
    data={}
    with sqlite3.connect(Path(database).resolve().as_uri()+'?mode=ro',uri=True) as db:
        for country,r in base.items():
            v=np.asarray(db.execute('SELECT sdu,scenario_id,net_econ_value,biodiversity,net_ghg_co2e,carbon,forestry_value,grazing_value,grazing_methane,cropland_value,transition_cost FROM value WHERE country=? ORDER BY sdu,scenario_id',(country,)).fetchall(),dtype=float).reshape(-1,13,11)
            assert len(v)==int(r['n_sdu'])
            assert np.array_equal(v[:,:,1],np.tile(np.arange(13),(len(v),1)))
            e,b,c=v[:,:,2],v[:,:,3],v[:,:,4]
            head=float(r['Bmax'])-float(r['B0'])
            data[country]={'E':e,'B':b,'C':c,'A':np.maximum(c-c[:,[0]],0.),'ids':v[:,0,0].astype(int),'head':head,
                           'E0':float(r['E0']),'B0':float(r['B0']),'C0':float(r['C0']),
                           'Btarget':float(r['B0'])+.05*head,'Emax':total(e.max(axis=1)),
                           'scale':np.maximum(1.,np.max(np.abs(e),axis=1)),
                           'raw':v[:,:,5:],'CEE11':r['cee11']=='True'}
    return base,data

def utilities(d,lam,beta):
    pc=lam*d['A'];pb=beta*d['B'];u=d['E']+pc+pb
    guard=16*np.finfo(float).eps*np.maximum(1.,np.max(abs(d['E'])+abs(pc)+abs(pb),axis=1))
    return pc,pb,u,guard

def canonical(d,lam,beta):
    pc,pb,u,guard=utilities(d,lam,beta)
    near=u.max(axis=1)[:,None]-u<=2*guard[:,None]
    selected=np.argmax(u,axis=1).astype(np.int16)
    multiple=near.sum(axis=1)>1
    multi=int(multiple.sum())
    first=np.argmax(near,axis=1)
    identical=multiple.copy()
    ix=np.arange(len(selected))
    for key in ('E','A','B'):
        v=d[key]
        identical &= np.all(~near | (v==v[ix,first][:,None]),axis=1)
    selected[identical]=first[identical]
    refined=0;ties=int(identical.sum())
    lf,bf=Fraction(float(lam)),Fraction(float(beta))
    for i in np.flatnonzero(multiple & ~identical):
        opts=np.flatnonzero(near[i]);es,az,bs=d['E'][i],d['A'][i],d['B'][i]
        vals=[Fraction(float(es[s]))+lf*Fraction(float(az[s]))+bf*Fraction(float(bs[s])) for s in opts]
        best=max(vals);ix=[s for s,v in zip(opts,vals) if v==best]
        selected[i]=min(ix);refined+=1;ties+=len(ix)>1
    ix=np.arange(len(selected));s=selected
    E=total(d['E'][ix,s]);B=total(d['B'][ix,s]);C=total(d['C'][ix,s]);cl=pc[ix,s];bi=pb[ix,s]
    gross=total(np.maximum(cl,0))+total(np.maximum(bi,0))
    receipts=total(np.maximum(-cl,0))+total(np.maximum(-bi,0))
    net=total(cl+bi)
    raw=d['raw'][ix,s]
    out={'E_canonical':E,'B_canonical':B,'C20_canonical':C,
         'B_headroom_fraction':(B-d['B0'])/d['head'] if d['head']>0 else None,
         'zero_B_headroom':d['head']==0,'B_slack':B-d['Btarget'],
         'E_slack':E-d['E0'],'C20_slack':C-d['C0'],
         'climate_payment':total(cl),'biodiversity_payment':total(bi),
         'gross_disbursements':gross,'component_receipts':receipts,'net_transfer':net,
         'resource_opportunity_cost':d['Emax']-E,'unassisted_E_max':d['Emax'],
         'canonical_assignment_sha256':digest(s),'rationally_refined_units':refined,
         'exact_tied_units':ties,'near_tied_units':multi,
         'carbon_stock':total(raw[:,0]),'forestry_value':total(raw[:,1]),
         'grazing_value':total(raw[:,2]),'grazing_methane':total(raw[:,3]),
         'cropland_value':total(raw[:,4]),'transition_cost':total(raw[:,5])}
    assert math.isclose(gross-receipts,net,abs_tol=.01,rel_tol=1e-12)
    return out,selected

def bands(d,lam,beta):
    pc,pb,u,guard=utilities(d,lam,beta)
    target=np.asarray([d['E0'],d['Btarget'],d['C0']]);eff=target-1e-8*np.maximum(1.,abs(target))
    gap=u.max(axis=1)[:,None]-u
    values=[('E',d['E']),('B',d['B']),('C20',d['C']),('climate_payment',pc),('biodiversity_payment',pb),('net_transfer',pc+pb),('gross_disbursements',np.maximum(pc,0)+np.maximum(pb,0)),('component_receipts',np.maximum(-pc,0)+np.maximum(-pb,0))]
    minima={};maxima={};previous=None;result=[]
    for band in BANDS:
        mask=gap<=band*d['scale'][:,None]+2*guard[:,None]
        changed=None if previous is None else np.flatnonzero(np.any(mask!=previous,axis=1))
        r={'response_band':band,'admitted_actions':int(mask.sum())}
        for tag,v in values:
            if previous is None:
                minima[tag]=np.min(np.where(mask,v,np.inf),axis=1)
                maxima[tag]=np.max(np.where(mask,v,-np.inf),axis=1)
            elif len(changed):
                minima[tag][changed]=np.min(np.where(mask[changed],v[changed],np.inf),axis=1)
                maxima[tag][changed]=np.max(np.where(mask[changed],v[changed],-np.inf),axis=1)
            r[tag+'_min']=total(minima[tag])
            r[tag+'_max']=total(maxima[tag])
        lo=np.asarray([r['E_min'],r['B_min'],r['C20_min']])
        r['compliant']=bool(np.all(lo>=eff));r['minimum_normalized_margin']=float(np.min((lo-target)/np.maximum(1.,abs(target))))
        r['B_headroom_fraction_min']=(r['B_min']-d['B0'])/d['head'] if d['head']>0 else None
        r['B_headroom_fraction_max']=(r['B_max']-d['B0'])/d['head'] if d['head']>0 else None
        r['B_slack_min']=r['B_min']-d['Btarget'];r['E_slack_min']=r['E_min']-d['E0'];r['C20_slack_min']=r['C20_min']-d['C0']
        result.append(r)
        previous=mask
    return result


def policy_rows():
    free=[r for r in read_csv(ROOT/'certificates/price_groups.csv') if float(r['ambition'])==.05]
    out=[{'architecture':'free_q'+r['maximum_climate_coefficients'],'q':int(r['maximum_climate_coefficients']),'country':r['country'],'lambda_climate':float(r['lambda_climate']),'beta_B':float(r['beta_B'])} for r in free]
    for r in read_csv(ROOT/'data/fixed_groups/fixed_group_policies.csv'):
        out.append({'architecture':'fixed_q2','q':2,'country':r['country'],'lambda_climate':float(r['lambda_climate']),'beta_B':float(r['beta_B'])})
    return out

def summarize(rows, response):
    result=[];grouped=defaultdict(list)
    for r in rows:grouped[r['architecture']].append(r)
    sums=['E_canonical','C20_canonical','climate_payment','biodiversity_payment','gross_disbursements','component_receipts','net_transfer','resource_opportunity_cost','unassisted_E_max','carbon_stock','forestry_value','grazing_value','grazing_methane','cropland_value','transition_cost']
    for arch,rr in grouped.items():
        h=[r['B_headroom_fraction'] for r in rr if r['B_headroom_fraction'] is not None]
        result.append({'architecture':arch,'q':rr[0]['q'],'actual_climate_rates':len({r['lambda_climate'] for r in rr}),'K':sum(r['beta_B']>0 for r in rr),'countries':len(rr),
                       **{k:total([r[k] for r in rr]) for k in sums},
                       'B_headroom_fraction_min':min(h),'B_headroom_fraction_median':float(np.median(h)),
                       'B_headroom_fraction_max':max(h),'countries_zero_headroom':sum(r['zero_B_headroom'] for r in rr),
                       'countries_positive_B':'|'.join(r['country'] for r in rr if r['beta_B']>0),
                       'canonical_exact_tied_units':sum(r['exact_tied_units'] for r in rr),
                       'rationally_refined_units':sum(r['rationally_refined_units'] for r in rr)})
    rrgroup=defaultdict(list)
    for r in response:rrgroup[(r['architecture'],r['response_band'])].append(r)
    bounds=[]
    for (arch,band),rr in rrgroup.items():
        h=[r['B_headroom_fraction_min'] for r in rr if r['B_headroom_fraction_min'] is not None]
        keys=[k for k in rr[0] if k.endswith(('_min','_max')) and k.split('_')[0] not in ['B'] and k!='E_slack_min' and k!='C20_slack_min']
        bounds.append({'architecture':arch,'response_band':band,'countries':len(rr),'all_compliant':all(r['compliant'] for r in rr),
                       **{k:total([r[k] for r in rr]) for k in keys},
                       'B_headroom_fraction_min':min(h),'B_headroom_fraction_median':float(np.median(h)),
                       'minimum_normalized_margin':min(r['minimum_normalized_margin'] for r in rr)})
    return result,bounds

def finite_menu(data,policies,accounts=None,responses=None):
    accounts=canonical if accounts is None else accounts
    responses=bands if responses is None else responses
    rates=sorted({r['lambda_climate'] for r in policies if r['architecture']=='free_q2'})
    betas=defaultdict(set)
    for name in ['price_groups.csv','policies.csv','safeguard_frontier_policies.csv']:
        for r in read_csv(ROOT/'certificates'/name):
            if name=='policies.csv' and (r['climate']!='positive' or r['bio']!='level'):continue
            betas[r['country']].add(float(r['beta_B']))
    candidates=[];choices=defaultdict(list);counts=[]
    for country,d in data.items():
        attempted=0
        for rid,lam in enumerate(rates):
            for beta in sorted({0.}|betas[country]):
                attempted+=1;checks=responses(d,lam,beta)
                if not checks[-1]['compliant']:continue
                acct,assignment=accounts(d,lam,beta)
                rec={'candidate_id':len(candidates),'country':country,'rate_index':rid,'lambda_climate':lam,'beta_B':beta,'positive_B':int(beta>0),**acct}
                candidates.append(rec);choices[country].append(rec)
        counts.append({'country':country,'attempted':attempted,'feasible':len(choices[country]),'climate_only_options':sum(r['positive_B']==0 for r in choices[country])})
        assert choices[country], country
    winners=[];certs=[]
    for metric,direction in [('E_canonical',1),('C20_canonical',1),('net_transfer',-1)]:
        states={(0,0):(0.,[])}
        layer_sizes=[]
        for country in sorted(data):
            nxt={}
            for (k,used),(v,path) in states.items():
                for r in choices[country]:
                    newk=k+r['positive_B'];newused=used|(1<<r['rate_index'])
                    if newk>14:continue
                    key=(newk,newused);nv=v+direction*r[metric]
                    if key not in nxt or nv>nxt[key][0]:nxt[key]=(nv,path+[r['candidate_id']])
            states=nxt;layer_sizes.append(len(states))
        if (14,3) not in states:raise AssertionError('No complete K=14 policy in the prespecified menu')
        v,ids=states[(14,3)]
        tag={'E_canonical':'secondary_E','C20_canonical':'secondary_C','net_transfer':'secondary_transfer'}[metric]
        for cid in ids:
            r=candidates[cid]
            winners.append({'architecture':tag,'q':2,'country':r['country'],'lambda_climate':r['lambda_climate'],'beta_B':r['beta_B']})
        certs.append({'architecture':tag,'objective':metric,'direction':direction,'optimum_in_menu':direction*v,'K':14,'actual_rates':2,'country_order':sorted(data),'states_per_layer':layer_sizes,'selected_candidate_ids':ids,
                      'scope':'Exact dynamic-programming choice from the prespecified finite candidate menu at the two baseline climate rates; not a continuous global optimum'})
    return winners,candidates,counts,certs,rates

def run(database,output,secondary=True):
    start=time.perf_counter();output=Path(output);output.mkdir(parents=True,exist_ok=True)
    base,data=load(database);policies=policy_rows();rows=[];response=[];assignments={};audit=[]
    archived={}
    for r in read_csv(ROOT/'data/price_groups/price_group_policy_checks.csv'):
        if float(r['ambition'])==.05:archived[('free_q'+r['maximum_climate_coefficients'],r['country'],float(r['response_band']))]=r
    for r in read_csv(ROOT/'data/fixed_groups/fixed_group_response_checks.csv'):
        archived[('fixed_q2',r['country'],float(r['response_band']))]=r
    canonical_cache={};band_cache={}
    def accounts(d,lam,beta):
        key=id(d),lam,beta
        if key not in canonical_cache: canonical_cache[key]=canonical(d,lam,beta)
        return canonical_cache[key]
    def responses(d,lam,beta):
        key=id(d),lam,beta
        if key not in band_cache: band_cache[key]=bands(d,lam,beta)
        return band_cache[key]
    def evaluate(items):
        for p in items:
            d=data[p['country']];acct,s=accounts(d,p['lambda_climate'],p['beta_B'])
            rows.append({**p,'CEE11':d['CEE11'],'E_floor':d['E0'],'B_floor':d['Btarget'],'C20_floor':d['C0'],'B0':d['B0'],'B_headroom':d['head'],**acct})
            assignments[p['architecture']+'__'+p['country']]=s
            for check in responses(d,p['lambda_climate'],p['beta_B']):
                response.append({**p,**check})
                assert check['compliant'],(p,check)
                key=(p['architecture'],p['country'],check['response_band'])
                if key in archived:
                    old=archived[key]
                    delta=max(abs(check[k]-float(old[k])) for k in ['E_min','B_min','C20_min'])
                    assert all(math.isclose(check[k],float(old[k]),rel_tol=5e-12,abs_tol=.02) for k in ['E_min','B_min','C20_min'])
                    audit.append({'architecture':key[0],'country':key[1],'band':key[2],'maximum_absolute_floor_difference':delta,'passed':True})
    evaluate(policies)
    if secondary:
        extra,candidates,counts,certs,rates=finite_menu(data,policies,accounts,responses)
        write_csv(output/'secondary_candidates.csv',candidates);write_csv(output/'secondary_menu_counts.csv',counts)
        (output/'secondary_certificates.json').write_text(json.dumps({'rates':rates,'candidates':len(candidates),'certificates':certs},indent=2))
        evaluate(extra);policies+=extra
    summary,bounds=summarize(rows,response)
    write_csv(output/'country_accounts.csv',rows);write_csv(output/'response_accounts.csv',response)
    write_csv(output/'architecture_summary.csv',summary);write_csv(output/'architecture_response_summary.csv',bounds)
    write_csv(output/'policies.csv',policies);write_csv(output/'archived_floor_comparison.csv',audit)
    np.savez_compressed(output/'canonical_assignments.npz',**assignments)
    scenario=[]
    for r in rows:
        s=assignments[r['architecture']+'__'+r['country']]
        for k in range(13):scenario.append({'architecture':r['architecture'],'country':r['country'],'scenario_id':k,'units':int((s==k).sum())})
    write_csv(output/'canonical_land_use_counts.csv',scenario)
    differences=[]
    pmap={(p['architecture'],p['country']):p for p in policies}
    for a,b in [('free_q1','free_q2'),('free_q2','fixed_q2'),('free_q2','free_q7')]+([('free_q2','secondary_E'),('free_q2','secondary_C'),('free_q2','secondary_transfer')] if secondary else []):
        for c in sorted(data):
            x,y=pmap[(a,c)],pmap[(b,c)]
            differences.append({'from':a,'to':b,'country':c,'from_climate_rate':x['lambda_climate'],'to_climate_rate':y['lambda_climate'],'from_positive_B':x['beta_B']>0,'to_positive_B':y['beta_B']>0,'units_changed':int(np.sum(assignments[a+'__'+c]!=assignments[b+'__'+c]))})
    write_csv(output/'architecture_transitions.csv',differences)
    report={'source_sha256':SHA,'source_unchanged':hashlib.sha256(Path(database).read_bytes()).hexdigest()==SHA,'countries':len(data),'units':sum(len(d['E']) for d in data.values()),'action_rows':sum(d['E'].size for d in data.values()),'baseline_architectures':8,'baseline_country_accounts':184,'baseline_band_checks':552,'all_response_checks':len(response),'all_pass':all(r['compliant'] for r in response),'archived_floor_checks':len(audit),'maximum_floor_difference':max(r['maximum_absolute_floor_difference'] for r in audit),'canonical_rule':'Smallest scenario_id among exact rational maximizers of the stored float64 E, positive-gain climate feature and B coefficients and stored float64 policy rates; conservative floating candidate screening','guaranteed_floor_rule':'Coordinatewise minimum over the conservatively enlarged response set, not a simultaneous allocation','seconds':time.perf_counter()-start,'global_continuous_secondary_optimality_claimed':False,'summary':summary}
    (output/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
    return report

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--database',type=Path,required=True);ap.add_argument('--output',type=Path,default=ROOT/'outputs/architecture');ap.add_argument('--no-secondary',action='store_true');args=ap.parse_args();run(args.database,args.output,not args.no_secondary)
