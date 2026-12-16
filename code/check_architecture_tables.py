"""Check released architecture accounts without replaying source coefficients."""
from pathlib import Path
import argparse,csv,hashlib,json,math
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def read(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))
def close(a,b):
    assert math.isclose(float(a),float(b),rel_tol=1e-11,abs_tol=.05),(a,b)
def run(results,output):
    results=Path(results);out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
    countries=read(results/'country_accounts.csv');summaries=read(results/'architecture_summary.csv');bands=read(results/'response_accounts.csv');assign=dict(np.load(results/'canonical_assignments.npz'))
    expected={f'free_q{q}':k for q,k in enumerate([20,14,11,9,7,5,4],1)}|{'fixed_q2':19,'secondary_E':14,'secondary_C':14,'secondary_transfer':14}
    for r in summaries:
        group=[x for x in countries if x['architecture']==r['architecture']]
        assert len(group)==23 and len({x['country'] for x in group})==23
        assert sum(float(x['beta_B'])>0 for x in group)==expected[r['architecture']]==int(r['K'])
        assert len({x['lambda_climate'] for x in group})==int(r['actual_climate_rates'])
        for k in ['E_canonical','C20_canonical','climate_payment','biodiversity_payment','net_transfer','gross_disbursements','component_receipts','resource_opportunity_cost']:
            close(math.fsum(float(x[k]) for x in group),r[k])
    for r in countries:
        s=assign[r['architecture']+'__'+r['country']]
        assert hashlib.sha256(np.asarray(s,dtype='<i2').tobytes()).hexdigest()==r['canonical_assignment_sha256']
        close(float(r['gross_disbursements'])-float(r['component_receipts']),r['net_transfer'])
    assert len(bands)==759 and all(r['compliant']=='True' for r in bands)
    for r in bands:
        p=next(x for x in countries if x['architecture']==r['architecture'] and x['country']==r['country'])
        for k,fl in [('E_min','E_floor'),('B_min','B_floor'),('C20_min','C20_floor')]:
            target=float(p[fl]);assert float(r[k])>=target-1e-8*max(1,abs(target))
    report={'status':'PASS','architectures':len(summaries),'country_accounts':len(countries),'response_checks':len(bands),'source_coefficients_replayed':False,'scope':'Arithmetic and assignment identities of released architecture results; not a new optimization or source-matrix replay'}
    out.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));return report
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',type=Path,default=ROOT/'data/architecture');p.add_argument('--output',type=Path,default=ROOT/'outputs/checks/architecture_quick.json');a=p.parse_args();run(a.results,a.output)
