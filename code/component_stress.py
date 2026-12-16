"""Conditional portability of fixed policy coefficients under component changes.

No coefficient search or claim about perturbed minimum reach is made here.
"""
from pathlib import Path
import argparse, csv, hashlib, json, sqlite3, time
from collections import defaultdict
import numpy as np

SOURCE_SHA256 = 'f82ee0744c2eb30c6b72f5fbc993a42645ebb09264917f9b940198a02c36497d'

def rows(path):
    with Path(path).open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def write(path, records):
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f, fieldnames=list(records[0]));w.writeheader();w.writerows(records)

def run(database,policies,output):
    started=time.perf_counter();out=Path(output);out.mkdir(parents=True,exist_ok=True)
    assert hashlib.sha256(Path(database).read_bytes()).hexdigest()==SOURCE_SHA256
    policies=rows(policies);bycountry=defaultdict(list)
    for r in policies:bycountry[r['country']].append(r)
    scenarios=[('baseline','none',0.0,20)]
    for component in ['crop','forest','transition']:
        for change in [-.1,.1]:scenarios.append((f'{component}_{"minus" if change<0 else "plus"}10pct',component,change,20))
    scenarios.extend([('climate_h10','none',0.,10),('climate_h30','none',0.,30)])
    results=[];identities=[]
    with sqlite3.connect(Path(database).resolve().as_uri()+'?mode=ro',uri=True) as db:
        for country,pp in sorted(bycountry.items()):
            data=np.array(db.execute('SELECT sdu,scenario_id,net_econ_value,biodiversity,net_ghg_co2e,carbon,forestry_value,grazing_value,grazing_methane,cropland_value,transition_cost FROM value WHERE country=? ORDER BY sdu,scenario_id',(country,)).fetchall(),dtype=np.longdouble).reshape(-1,13,11)
            e,b,c=data[:,:,2],data[:,:,3],data[:,:,4]
            co,fo,gr,me,cr,tc=(data[:,:,i] for i in [5,6,7,8,9,10])
            reconstructed_e=cr+gr+fo-tc
            reconstructed_c=np.longdouble(44)/12*co-np.longdouble('.02')*me
            eerr=np.max(np.abs(e-reconstructed_e)/np.maximum(1,np.abs(e)))
            cerr=np.max(np.abs(c-reconstructed_c)/np.maximum(1,np.abs(c)))
            identities.append({'country':country,'source_E_max_relative_identity_error':float(eerr),'source_C20_max_relative_identity_error':float(cerr),'units':len(data)})
            assert eerr<1e-9 and cerr<1e-9,(country,eerr,cerr)
            e0=e[:,0].sum(dtype=np.longdouble);c0=c[:,0].sum(dtype=np.longdouble)
            b0=b[:,0].sum(dtype=np.longdouble);bmax=b.max(axis=1).sum(dtype=np.longdouble)
            btarget=b0+np.longdouble('.05')*(bmax-b0)
            for name,component,change,horizon in scenarios:
                # Incrementing the stored net values avoids changing their rounding
                # convention while making exactly one component adjustment.
                en=e.copy()
                if component=='crop':en=en+np.longdouble(str(change))*cr
                if component=='forest':en=en+np.longdouble(str(change))*fo
                if component=='transition':en=en-np.longdouble(str(change))*tc
                cn=c+np.longdouble(str((20-horizon)*.001))*me
                climate_gain=np.maximum(cn-cn[:,[0]],0)
                scale=np.maximum(1,np.max(np.abs(en),axis=1))
                target_modes=['original'] if name=='baseline' else ['original','recalculated']
                response_cache={}
                target_cache={mode: (np.array([e0,btarget,c0]) if mode=='original' else np.array([en[:,0].sum(dtype=np.longdouble),btarget,cn[:,0].sum(dtype=np.longdouble)])) for mode in target_modes}
                for policy in pp:
                    lam=np.longdouble(policy['lambda_climate']);beta=np.longdouble(policy['beta_B'])
                    key=(lam,beta)
                    if key not in response_cache:
                        pc=lam*climate_gain;pb=beta*b;payoff=en+pc+pb
                        gap=payoff.max(axis=1)[:,None]-payoff
                        guard=128*np.finfo(np.longdouble).eps*np.maximum(1,np.max(np.abs(en)+np.abs(pc)+np.abs(pb),axis=1))
                        evaluated=[]
                        for band in [0.,1e-6,1e-4]:
                            allowed=gap<=np.longdouble(str(band))*scale[:,None]+guard[:,None]
                            minima=np.array([np.where(allowed,g,np.inf).min(axis=1).sum(dtype=np.longdouble) for g in [en,b,cn]])
                            evaluated.append((band,minima,int(allowed.sum())))
                        response_cache[key]=evaluated
                    for band,minima,allowed_count in response_cache[key]:
                        for mode in target_modes:
                            targets=target_cache[mode]
                            effective=targets-np.longdouble('1e-8')*np.maximum(1,np.abs(targets))
                            margins=(minima-targets)/np.maximum(1,np.abs(targets));fails=minima<effective
                            results.append({'scenario':name,'floor_mode':mode,'architecture':policy['architecture'],'country':country,'q':int(policy['q']),'lambda_climate':float(lam),'beta_B':float(beta),'response_band':band,'E_floor':float(targets[0]),'B_floor':float(targets[1]),'C_floor':float(targets[2]),'E_min':float(minima[0]),'B_min':float(minima[1]),'C_min':float(minima[2]),'E_margin_fraction':float(margins[0]),'B_margin_fraction':float(margins[1]),'C_margin_fraction':float(margins[2]),'E_failed':bool(fails[0]),'B_failed':bool(fails[1]),'C_failed':bool(fails[2]),'all_guarantees_pass':not bool(fails.any()),'allowed_actions':allowed_count})
    grouped=defaultdict(list)
    for r in results:grouped[(r['scenario'],r['floor_mode'],r['architecture'],r['response_band'])].append(r)
    summary=[]
    for (scenario,mode,arch,band),rr in grouped.items():
        failed=[r['country'] for r in rr if not r['all_guarantees_pass']]
        summary.append({'scenario':scenario,'floor_mode':mode,'architecture':arch,'response_band':band,'countries':len(rr),'countries_failed':len(failed),'all_guarantees_pass':not failed,'E_failed':sum(r['E_failed'] for r in rr),'B_failed':sum(r['B_failed'] for r in rr),'C_failed':sum(r['C_failed'] for r in rr),'failed_countries':'|'.join(failed),'minimum_E_margin':min(r['E_margin_fraction'] for r in rr),'minimum_B_margin':min(r['B_margin_fraction'] for r in rr),'minimum_C_margin':min(r['C_margin_fraction'] for r in rr)})
    baseline=[r for r in summary if r['scenario']=='baseline'];assert all(r['all_guarantees_pass'] for r in baseline)
    write(out/'country_stress.csv',results);write(out/'stress_summary.csv',summary);write(out/'component_identity.csv',identities)
    metadata={'source_sha256':SOURCE_SHA256,'countries':len(bycountry),'units':sum(r['units'] for r in identities),'architectures':len(set(r['architecture'] for r in policies)),'technologies_including_baseline':len(scenarios),'technology_floor_combinations':17,'country_response_checks':len(results),'summary_records':len(summary),'baseline_all_compliant':True,'longdouble_epsilon':str(np.finfo(np.longdouble).eps),'runtime_seconds':time.perf_counter()-started,'scope':'Unchanged-coefficient portability; no reoptimization or perturbed optimum claim.'}
    (out/'verification.json').write_text(json.dumps(metadata,indent=2));print(json.dumps(metadata,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--database',required=True);p.add_argument('--policies',required=True);p.add_argument('--output',required=True);a=p.parse_args();run(a.database,a.policies,a.output)
