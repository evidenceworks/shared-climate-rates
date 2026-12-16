"""Check supplied continuous-optimization certificates and their flat tables.

This is a Quick consistency check of PRECOMPUTED rational endpoint/optimum and
independent-replay certificates. It does not read the coefficient matrix,
reconstruct intervals, or freshly prove optimality. Core performs those tasks
with continuous_beta.py and verify_continuous.py before invoking this checker.
"""
import argparse
import csv
import hashlib
import json
import math
from fractions import Fraction as Q
from pathlib import Path

SHA='f82ee0744c2eb30c6b72f5fbc993a42645ebb09264917f9b940198a02c36497d'
RATES=(.18,.27)
TARGETS=('primary','strict')
OBJECTIVES=('maxE','minT')


def read_csv(p):
    with Path(p).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def read_json(p):return json.loads(Path(p).read_text())
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def effective(x):return float(x)-1e-8*max(1.,abs(float(x)))
def same_float(x,y):
    assert float(x)==float(y), (x,y)
def hexsha(x):
    assert len(x)==64 and all(c in '0123456789abcdef' for c in x)
def key_of(x):return x['country'],float(x['rate'])
def objective(x,obj):
    return Q(x['E_numerator'],x['denominator']) if obj=='maxE' else Q(x['transfer_infimum'])
def without_time(x):
    if isinstance(x,dict):return {k:without_time(v) for k,v in x.items() if k!='seconds'}
    if isinstance(x,list):return [without_time(v) for v in x]
    return x


def check_witness(option,national,target,obj):
    d=option['denominator'];assert isinstance(d,int) and d>0
    low=Q(option['beta_lower']);high=None if option['beta_upper'] is None else Q(option['beta_upper'])
    assert low>=0 and (high is None or high>=low)
    if option['point']:assert high==low
    else:assert high is None or high>low
    w=option['witness'];assert not w.get('witness_failure',False)
    beta=Q(w['beta_fraction']);assert beta==Q(float(w['beta']))
    assert math.isfinite(float(beta)) and (beta>0)==national['positive']
    if option['point']:assert beta==low
    else:assert beta>low and (high is None or beta<high)
    accounts={k:Q(v) for k,v in w['accounts_exact'].items()}
    assert set(accounts)=={'E','B','C','A','T'}
    assert accounts['B']>=0
    for k in ('E','B','C','A'):
        assert accounts[k]==Q(option[k+'_numerator'],d)
    assert accounts['T']==Q(national['rate'])*accounts['A']+beta*accounts['B']
    lower=Q(national['rate'])*accounts['A']+low*accounts['B']
    assert lower==Q(option['transfer_infimum'])
    assert option['transfer_infimum_attained']==bool(option['point'] or accounts['B']==0)
    assert accounts['T']>=lower
    same_float(w['transfer_gap_above_infimum'],float(accounts['T']-lower))
    for k,v in accounts.items():same_float(w['accounts'][k],float(v))
    floors=[Q(v,d) for v in option['floors_numerators']]
    assert floors==[Q(v) for v in w['floors_exact']]
    for condition,targets in national['targets'].items():
        exact_pass=all(v>=Q(effective(t)) for v,t in zip(floors,targets))
        assert exact_pass==w['exact_pass'][condition]
        if condition==target:assert exact_pass
    bands=w['guarded_all_bands'];assert [v['band'] for v in bands]==[0.,1e-6,1e-4]
    for band in bands:
        assert len(band['floors'])==3 and all(math.isfinite(v) for v in band['floors'])
        for condition,targets in national['targets'].items():
            good=all(v>=effective(t) for v,t in zip(band['floors'],targets))
            assert good==band['passes'][condition]
            if condition==target:assert good
    assert all(x>=y for a,b in zip(bands,bands[1:]) for x,y in zip(a['floors'],b['floors']))
    assert w['guarded_floors']==bands[-1]['floors']
    assert w['guarded_pass']==bands[-1]['passes']
    assert w['stored_float_same_allocation']
    assert w['assignment_sha256']==w['stored_float_assignment_sha256']
    hexsha(w['assignment_sha256'])
    assert w['objective']==obj
    return accounts


def csv_match(path,expected,keys):
    rows=read_csv(path)
    def key(r):return tuple(str(r[k]) for k in keys)
    have={key(r):r for r in rows};want={key(r):r for r in expected}
    assert len(rows)==len(have)==len(want)
    assert set(have)==set(want)
    cells=0
    for k,r in want.items():
        assert set(have[k])==set(r), (path.name,'columns')
        for field,v in r.items():
            expected_value='' if v is None else str(v)
            assert have[k][field]==expected_value,(path.name,k,field,have[k][field],expected_value)
            cells+=1
    return {'rows':len(rows),'cells':cells,'pass':True}


def run(data,repository,verification):
    report=read_json(data/'continuous_summary.json')
    assert report['source_sha256']==SHA and report['rates']==list(RATES) and report['countries']==23
    assert report['algorithm_sha256']==digest(repository/'code/continuous_beta.py')
    expected_labels={f'{t}_{r}_{o}' for t in TARGETS for r in ('fixed','free') for o in OBJECTIVES}
    assert set(report['selections'])==expected_labels
    anchors={r['country']:r for r in read_csv(repository/'data/controlled/candidate_accounts.csv') if r['id']==r['anchor_id']}
    baselines={r['country']:r for r in read_csv(repository/'certificates/Frozen_Baselines.csv')}
    assert len(anchors)==23 and set(anchors)==set(baselines)
    assert sum(float(r['beta'])>0 for r in anchors.values())==19
    expected_cases={(c,r) for c in anchors for r in RATES}
    national={key_of(r):r for r in report['national_results']}
    assert len(report['national_results'])==len(national)==46 and set(national)==expected_cases
    proof=read_json(verification)
    assert proof['passed'] and proof['matrix_sha256']==SHA and not proof['production_imports']
    assert proof['country_rate_cases']==46
    independent={key_of(r):r for r in proof['records']}
    assert len(proof['records'])==len(independent)==46 and set(independent)==expected_cases
    if proof.get('interval_checks_reused',False):
        original=read_json(repository/'certificates/continuous/continuous_full_verification.json')
        assert original['passed'] and original['matrix_sha256']==SHA and original['country_rate_cases']==46
        assert not original.get('interval_checks_reused',False)
        origin={key_of(r):r for r in original['records']}
        assert set(origin)==set(independent)
        assert all(without_time(v)==without_time(origin[k]) for k,v in independent.items())
    replay=proof['aggregation_and_replay']
    assert replay['pass'] and replay['witnesses_bound_to_proven_optima']
    assert replay['selected_national_policies']==184 and replay['country_band_checks']==552
    assert replay['original_units']==sum(int(v['n_sdu']) for v in baselines.values())==87644
    verified_aggs={r['comparison']:r for r in replay['aggregate_optima']}
    assert len(replay['aggregate_optima'])==len(verified_aggs)==8 and set(verified_aggs)==expected_labels
    verified_policies={(r['comparison'],r['country']):r for r in replay['policy_checks']}
    assert len(replay['policy_checks'])==len(verified_policies)==184
    national_witnesses=0
    for (country,rate),n in national.items():
        assert without_time(n)==without_time(read_json(data/f'{country}_{rate:.2f}.json'))
        anchor,base=anchors[country],baselines[country]
        assert n['units']==int(base['n_sdu'])
        assert n['anchor_rate']==float(anchor['rate']) and n['anchor_beta']==float(anchor['beta'])
        assert n['positive']==(float(anchor['beta'])>0)
        assert n['domain_fully_enumerated'] and n['domain']==('beta>0' if n['positive'] else 'beta=0')
        assert n['evaluated_closed_points']==(n['unique_endpoints']-1 if n['positive'] else 1)
        assert n['evaluated_open_cells']==(n['unique_endpoints'] if n['positive'] else 0)
        primary=[float(base['E0']),float(base['B0'])+.05*(float(base['Bmax'])-float(base['B0'])),float(base['C0'])]
        strict=[float(base['E0']),float(anchor['Bmin']),float(anchor['Cmin'])]
        assert n['targets']=={'primary':primary,'strict':strict}
        ip=independent[country,rate]
        assert ip['pass_all'] and ip['exact_endpoints']==n['unique_endpoints']
        assert ip['endpoint_sha256']==n['exact_endpoint_sha256'];hexsha(n['exact_endpoint_sha256'])
        assert ip['action_intervals']==[n['canonical_intervals'],n['band_intervals']]
        assert ip['unbounded_intervals']==[n['unbounded_canonical_intervals'],n['unbounded_band_intervals']]
        assert ip['original_lines']==13*n['units']
        for target in TARGETS:
            nr=n['results'][target];ir=ip['optima'][target]
            for k in ('feasible_points','feasible_open_intervals'):assert nr[k]==ir[k]
            for obj in OBJECTIVES:
                x=nr[obj];expected=ir[obj]
                assert (x is None)==(expected is None)
                if x is None:continue
                assert objective(x,obj)==Q(expected)
                check_witness(x,n,target,obj);national_witnesses+=1
    # Recombine supplied national exact optima.
    summary_rows=[];policy_rows=[];aggregate_checks=[]
    for label,sel in report['selections'].items():
        target,regime,obj=label.split('_');direction=1 if obj=='maxE' else -1
        states={0:Q(0)}
        for c in sorted(anchors):
            next_states={}
            for rate in RATES:
                if regime=='fixed' and rate!=float(anchors[c]['rate']):continue
                option=national[c,rate]['results'][target][obj]
                if option is None:continue
                value=direction*objective(option,obj)
                for mask,total in states.items():
                    new=mask|(1<<RATES.index(rate));newtotal=total+value
                    if new not in next_states or newtotal>next_states[new]:next_states[new]=newtotal
            states=next_states
        optimum=direction*states[3]
        assert optimum==Q(sel['optimum_exact'])==Q(verified_aggs[label]['optimum_exact'])
        assert verified_aggs[label]['pass'] and sel['witness_complete']
        same_float(sel['optimum'],float(optimum))
        policies=sel['policies'];assert len(policies)==len({p['country'] for p in policies})==23
        assert {p['country'] for p in policies}==set(anchors) and {p['rate'] for p in policies}==set(RATES)
        assert sum(p['witness']['beta']>0 for p in policies)==19
        assert sel['countries_reassigned']==sum(p['rate']!=float(anchors[p['country']]['rate']) for p in policies)
        assert sel['all_transfer_infima_attained']==all(p['transfer_infimum_attained'] for p in policies)
        totals={k:Q(0) for k in ('E','C','T')};selected_value=Q(0)
        for p in policies:
            n=national[p['country'],p['rate']];chosen=n['results'][target][obj]
            assert p['anchor_rate']==n['anchor_rate']
            if regime=='fixed':assert p['rate']==n['anchor_rate']
            assert {k:v for k,v in p.items() if k not in ('country','rate','anchor_rate')}==chosen
            w=p['witness'];a={k:Q(v) for k,v in w['accounts_exact'].items()}
            for k in totals:totals[k]+=a[k]
            selected_value+=objective(p,obj)
            vr=verified_policies[label,p['country']]
            assert vr['pass'] and vr['all_three_bands_pass'] and vr['rate']==p['rate'] and vr['beta']==w['beta']
            assert vr['assignment_sha256']==w['assignment_sha256']
            ac=w['accounts']
            policy_rows.append(dict(target=target,regime=regime,objective=obj,country=p['country'],rate=p['rate'],anchor_rate=p['anchor_rate'],beta=w['beta'],beta_exact=w['beta_fraction'],region_lower=p['beta_lower'],region_upper=p['beta_upper'],region_is_point=p['point'],transfer_infimum_attained=p['transfer_infimum_attained'],E=ac['E'],B=ac['B'],C=ac['C'],T=ac['T'],transfer_infimum=p['transfer_infimum'],transfer_gap=w['transfer_gap_above_infimum'],E_min=w['guarded_floors'][0],B_min=w['guarded_floors'][1],C_min=w['guarded_floors'][2],assignment_sha256=w['assignment_sha256']))
        assert selected_value==optimum
        assert all(v==Q(sel['witness_totals_exact'][k]) for k,v in totals.items())
        for k,v in totals.items():same_float(sel['witness_totals'][k],float(v))
        if obj=='maxE':assert totals['E']==optimum;gap=0.
        else:
            assert totals['T']>=optimum;gap=float(totals['T']-optimum)
            same_float(sel['transfer_gap'],gap)
        summary_rows.append(dict(target=target,regime=regime,objective=obj,exact_objective=sel['optimum_exact'],objective_value=sel['optimum'],witness_E=sel['witness_totals']['E'],witness_C=sel['witness_totals']['C'],witness_T=sel['witness_totals']['T'],objective_gap=gap,reassigned_countries=sel['countries_reassigned'],witness_complete=sel['witness_complete'],transfer_infima_attained=sel['all_transfer_infima_attained']))
        aggregate_checks.append({'comparison':label,'optimum_exact':str(optimum),'witness_gap':gap,'pass':True})
    coverage=[]
    for n in national.values():
        row={k:n[k] for k in ('country','rate','positive','units','unique_endpoints','exact_endpoint_sha256','canonical_intervals','band_intervals','unbounded_canonical_intervals','unbounded_band_intervals','domain_fully_enumerated','domain','evaluated_closed_points','evaluated_open_cells')}
        for target in TARGETS:
            row[target+'_feasible_points']=n['results'][target]['feasible_points']
            row[target+'_feasible_open_intervals']=n['results'][target]['feasible_open_intervals']
        coverage.append(row)
    checks={
        'continuous_summary.csv':csv_match(data/'continuous_summary.csv',summary_rows,('target','regime','objective')),
        'continuous_policies.csv':csv_match(data/'continuous_policies.csv',policy_rows,('target','regime','objective','country')),
        'continuous_coverage.csv':csv_match(data/'continuous_coverage.csv',coverage,('country','rate'))}
    return dict(passed=True,scope='Consistency of supplied precomputed exact interval/optimum and independent matrix-replay certificates; this checker does not reconstruct the matrix, enumerate intervals or freshly prove optimality.',fresh_matrix_replay=False,fresh_interval_enumeration=False,precomputed_certificates_used=True,
                source_sha256=SHA,production_code_sha256=report['algorithm_sha256'],independent_certificate_sha256=digest(verification),independent_interval_checks_reused=proof.get('interval_checks_reused',False),
                country_rate_cases=46,national_objective_witnesses=national_witnesses,selected_national_policies=184,guarded_band_checks_in_supplied_independent_certificate=552,
                assessed_closed_points=sum(n['evaluated_closed_points'] for n in national.values()),assessed_open_cells=sum(n['evaluated_open_cells'] for n in national.values()),
                aggregates=aggregate_checks,flat_tables=checks)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--repository',type=Path,required=True)
    parser.add_argument('--verification',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    verification=args.verification or args.repository/'certificates/continuous/continuous_complete_verification.json'
    result=run(args.data,args.repository,verification)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('aggregates','flat_tables')},indent=2))
