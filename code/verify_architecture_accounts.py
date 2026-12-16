"""Independent source-row and mixed-integer checks for architecture accounts.

This verifier does not import architecture_accounts. Source arithmetic uses
long double. The candidate-menu optimum is checked with a binary MILP.
"""
from pathlib import Path
import argparse,csv,hashlib,json,math,sqlite3,time
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint

SHA='f82ee0744c2eb30c6b72f5fbc993a42645ebb09264917f9b940198a02c36497d'

def rows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def close(a,b,abs_tol=.05):
    if not math.isclose(float(a),float(b),rel_tol=1e-11,abs_tol=abs_tol):raise AssertionError((a,b))
def run(database,results,output):
    start=time.perf_counter();results=Path(results);out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
    assert hashlib.sha256(Path(database).read_bytes()).hexdigest()==SHA
    account=rows(results/'country_accounts.csv');responses=rows(results/'response_accounts.csv')
    policy={(r['architecture'],r['country']):r for r in account}
    assign=dict(np.load(results/'canonical_assignments.npz'))
    data={}
    with sqlite3.connect(Path(database).resolve().as_uri()+'?mode=ro',uri=True) as db:
        for country in {r['country'] for r in account}:
            x=np.asarray(db.execute('SELECT net_econ_value,biodiversity,net_ghg_co2e FROM value WHERE country=? ORDER BY sdu,scenario_id',(country,)).fetchall(),dtype=np.float64).reshape(-1,13,3)
            # Positive climate feature is part of the stored technology convention.
            az=np.maximum(x[:,:,2]-x[:,[0],2],0).astype(np.longdouble)
            data[country]=(x.astype(np.longdouble),az)
    maximum_relative_payoff_gap=0.;maximum_bound_difference=0.
    for r in account:
        x,a=data[r['country']];e,b,c=(x[:,:,i] for i in range(3));lam=np.longdouble(float(r['lambda_climate']));beta=np.longdouble(float(r['beta_B']))
        pc=lam*a;pb=beta*b;pay=e+pc+pb;s=assign[r['architecture']+'__'+r['country']];ii=np.arange(len(s))
        gap=pay.max(axis=1)-pay[ii,s];maximum_relative_payoff_gap=max(maximum_relative_payoff_gap,float(np.max(gap/np.maximum(1,abs(pay.max(axis=1))))))
        assert np.all(gap <= 64*np.finfo(np.longdouble).eps*np.maximum(1,abs(pay.max(axis=1)))),r['country']
        for key,v in [('E_canonical',e),('B_canonical',b),('C20_canonical',c),('climate_payment',pc),('biodiversity_payment',pb),('net_transfer',pc+pb),('gross_disbursements',np.maximum(pc,0)+np.maximum(pb,0)),('component_receipts',np.maximum(-pc,0)+np.maximum(-pb,0))]:
            close(v[ii,s].sum(dtype=np.longdouble),r[key])
        close(e.max(axis=1).sum(dtype=np.longdouble)-e[ii,s].sum(dtype=np.longdouble),r['resource_opportunity_cost'])
        assert hashlib.sha256(np.asarray(s,dtype='<i2').tobytes()).hexdigest()==r['canonical_assignment_sha256']
        assert int(r['zero_B_headroom']=='True')==int(float(r['B_headroom'])==0)
        if float(r['B_headroom'])>0:close((float(r['B_canonical'])-float(r['B0']))/float(r['B_headroom']),r['B_headroom_fraction'],1e-12)
    for r in responses:
        x,a=data[r['country']];e,b,c=(x[:,:,i] for i in range(3));lam=np.longdouble(float(r['lambda_climate']));beta=np.longdouble(float(r['beta_B']));pay=e+lam*a+beta*b
        scale=np.maximum(1,abs(e).max(axis=1));band=np.longdouble(float(r['response_band']))
        # A long-double set without the double-rounding enlargement is a subset
        # of the published conservative response set. Its floors must be no lower.
        guard=64*np.finfo(np.longdouble).eps*np.maximum(1,np.max(abs(e)+abs(lam*a)+abs(beta*b),axis=1))
        mask=pay.max(axis=1)[:,None]-pay <= band*scale[:,None]+guard[:,None]
        ref=policy[(r['architecture'],r['country'])]
        for key,v,floor in [('E_min',e,float(ref['E_floor'])),('B_min',b,float(ref['B_floor'])),('C20_min',c,float(ref['C20_floor']))]:
            z=np.min(np.where(mask,v,np.inf),axis=1).sum(dtype=np.longdouble)
            assert float(z)>=float(r[key])-.05
            assert float(z)>=floor-1e-8*max(1,abs(floor))
            maximum_bound_difference=max(maximum_bound_difference,abs(float(z)-float(r[key])))
    cand=rows(results/'secondary_candidates.csv');countries=sorted({r['country'] for r in cand});n=len(cand)
    matrix=np.zeros((len(countries)+3,n))
    for j,r in enumerate(cand):
        matrix[countries.index(r['country']),j]=1
        matrix[len(countries),j]=int(r['positive_B'])
        matrix[len(countries)+1+int(r['rate_index']),j]=1
    lower=np.r_[np.ones(len(countries)),14,1,1];upper=np.r_[np.ones(len(countries)),14,np.inf,np.inf]
    cert=json.loads((results/'secondary_certificates.json').read_text());solves=[]
    for record in cert['certificates']:
        direction=int(record['direction']);metric=record['objective']
        objectives=np.array([float(r[metric]) for r in cand]);scale=max(abs(objectives).max(),1.)
        sol=milp(-direction*objectives/scale,integrality=np.ones(n),bounds=Bounds(np.zeros(n),np.ones(n)),constraints=LinearConstraint(matrix,lower,upper),options={'mip_rel_gap':0.0,'time_limit':60})
        assert sol.success,(metric,sol.message)
        selected=np.flatnonzero(sol.x>.5);value=math.fsum(objectives[selected])
        close(value,record['optimum_in_menu'])
        gap=float(sol.mip_gap);assert gap<1e-10
        solves.append({'objective':metric,'success':bool(sol.success),'mip_gap':gap,'primal_objective':value,'scaled_dual_bound':float(sol.mip_dual_bound),'objective_scale':scale,'matches_dynamic_programming':True,'selected_policies':len(selected),'complements':int(sum(int(cand[i]['positive_B']) for i in selected))})
    report={'status':'PASS','source_sha256':SHA,'source_unchanged':hashlib.sha256(Path(database).read_bytes()).hexdigest()==SHA,'independent_country_accounts':len(account),'independent_response_checks':len(responses),'maximum_relative_canonical_payoff_gap':maximum_relative_payoff_gap,'largest_difference_of_conservative_and_longdouble_floors':maximum_bound_difference,'independent_milp_checks':solves,'seconds':time.perf_counter()-start,'scope':'Independent long-double verification against original actions and independent binary MILP over the declared candidate menu. No claim of global continuous price optimality.'}
    out.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));return report
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--database',type=Path,required=True);p.add_argument('--results',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.database,a.results,a.output)
