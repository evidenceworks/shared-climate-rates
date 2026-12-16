"""Independent upper-envelope verification of continuous biodiversity prices.

No production modules are imported. For each unit the verifier first builds the
upper envelope of its affine payoffs, then intersects each action's zero-band
and wide-band conditions against that envelope. It sweeps every resulting open
cell, endpoint and unbounded tail and independently recomputes national optima.
Stored binary64 coefficients, rates, the wide-band constant and effective
thresholds have exactly the conventions stated in the production certificate.
"""
import argparse
import csv
import hashlib
import json
import math
import sqlite3
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from pathlib import Path

import numpy as np

MATRIX_SHA = 'f82ee0744c2eb30c6b72f5fbc993a42645ebb09264917f9b940198a02c36497d'


def load_csv(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def integer_data(raw):
    e, b, c = (raw[:, :, j] for j in range(3))
    gain = np.maximum(c - c[:, [0]], 0.0)
    ratios = [[float(v).as_integer_ratio() for v in x.flat] for x in (e, b, c, gain)]
    power = max(d.bit_length() - 1 for rr in ratios for _, d in rr)
    scale = 2 ** power
    blocks = []
    for rr in ratios:
        values = [n * (scale // d) for n, d in rr]
        blocks.append([values[i:i+13] for i in range(0, len(values), 13)])
    return blocks, scale


def upper_hull(intercepts, slopes):
    # Equal-slope lines contribute only their greatest intercept to the envelope.
    highest = {}
    for h, m in zip(intercepts, slopes):
        highest[m] = max(h, highest.get(m, h))
    hull, starts = [], []
    for m, h in sorted(highest.items()):
        crossing = None
        while hull:
            old_m, old_h = hull[-1]
            crossing = (old_h - h, m - old_m)
            if len(hull) == 1 or crossing[0] * starts[-1][1] > starts[-1][0] * crossing[1]:
                break
            hull.pop()
            starts.pop()
        hull.append((m, h))
        starts.append(crossing if len(hull) > 1 else None)
    return hull


def reconstruct_events(blocks, scale, rate):
    e, b, c, gain = blocks
    lam, epsilon = F(rate), F(1e-4)
    changes = defaultdict(list)
    counts, tails = [0, 0], [0, 0]
    hull_sizes = []
    for i in range(len(e)):
        hs = [(x * lam.denominator + lam.numerator * a) * epsilon.denominator
              for x, a in zip(e[i], gain[i])]
        bs = [x * lam.denominator * epsilon.denominator for x in b[i]]
        envelope = upper_hull(hs, bs)
        hull_sizes.append(len(envelope))
        delta = max(scale, *map(abs, e[i])) * epsilon.numerator * lam.denominator
        for kind, width in enumerate((0, delta)):
            for action, (h, m) in enumerate(zip(hs, bs)):
                ln,ld = 0,1
                hn,hd = None,None
                possible = True
                for env_m, env_h in envelope:
                    slope, rhs = m - env_m, env_h - h - width
                    if slope == 0:
                        if rhs > 0:
                            possible = False
                            break
                    elif slope > 0:
                        if rhs*ld > ln*slope:
                            ln,ld = rhs,slope
                    else:
                        num,den = -rhs,-slope
                        if hn is None or num*hd < hn*den:
                            hn,hd = num,den
                    if hn is not None and ln*hd > hn*ld:
                        possible = False
                        break
                if not possible:
                    continue
                lower = F(ln,ld)
                changes[lower].append((i, action, kind, True))
                if hn is None:
                    tails[kind] += 1
                else:
                    changes[F(hn,hd)].append((i, action, kind, False))
                counts[kind] += 1
    return changes, counts, tails, hull_sizes


def sorted_endpoints(values):
    """Use integer bins to order separated endpoints; resolve each bin exactly."""
    keyed = sorted((((x.numerator << 32) // x.denominator, x) for x in values),
                   key=lambda row: row[0])
    ordered, start = [], 0
    while start < len(keyed):
        end = start + 1
        while end < len(keyed) and keyed[end][0] == keyed[start][0]:
            end += 1
        group = [x for _, x in keyed[start:end]]
        if len(group) > 1:
            group.sort()
        ordered.extend(group)
        start = end
    return ordered


def exact_sweep(blocks, scale, rate, positive, events, targets, points=None):
    e, b, c, gain = blocks
    n = len(e)
    active = [[set() for _ in range(n)] for _ in range(2)]
    current = [(0,) * 7 for _ in range(n)]
    sums = [0] * 7
    bounds = {k: [math.ceil(F(float(t) - 1e-8 * max(1.0, abs(float(t)))) * scale) for t in values]
              for k, values in targets.items()}
    lam = F(rate)
    answer = {k: {'maxE': None, 'minT': None, 'feasible_points': 0,
                  'feasible_open_intervals': 0} for k in targets}
    def update(entries, entering):
        changed = set()
        for i, action, kind, enters in entries:
            if enters == entering:
                changed.add(i)
                if entering:
                    active[kind][i].add(action)
                else:
                    active[kind][i].remove(action)
        for i in changed:
            for k, v in enumerate(current[i]):
                sums[k] -= v
            assert active[0][i] and active[1][i], ('empty', i)
            action = min(active[0][i])
            value = tuple(x[i][action] for x in (e, b, c, gain)) + tuple(
                min(x[i][j] for j in active[1][i]) for x in (e, b, c))
            current[i] = value
            for k, v in enumerate(value):
                sums[k] += v
    def inspect(beta, point):
        if (positive and point and beta == 0) or (not positive and (not point or beta != 0)):
            return
        feasible = [key for key,floor in bounds.items()
                    if sums[4]>=floor[0] and sums[5]>=floor[1] and sums[6]>=floor[2]]
        if not feasible: return
        transfer_n = lam.numerator*sums[3]*beta.denominator + beta.numerator*sums[1]*lam.denominator
        transfer_d = scale*lam.denominator*beta.denominator
        for key in feasible:
            r = answer[key]
            r['feasible_points' if point else 'feasible_open_intervals'] += 1
            previous_e, previous_t = r['maxE'], r['minT']
            if previous_e is None or sums[0]*previous_e.denominator > previous_e.numerator*scale:
                r['maxE'] = F(sums[0], scale)
            if previous_t is None or transfer_n*previous_t.denominator < previous_t.numerator*transfer_d:
                r['minT'] = F(transfer_n, transfer_d)
    for point in (sorted_endpoints(events) if points is None else points):
        # A closed endpoint first adds entering actions; only then do leaving
        # actions disappear, giving the following open cell (or infinite tail).
        entries = events[point]
        update(entries, True)
        inspect(point, True)
        if not positive:
            break
        update(entries, False)
        inspect(point, False)
    return answer


def verify_one(task):
    database, output, country, rate, targets, positive = task
    start = time.perf_counter()
    with sqlite3.connect(Path(database).resolve().as_uri() + '?mode=ro', uri=True) as db:
        raw = np.asarray(db.execute(
            'SELECT net_econ_value,biodiversity,net_ghg_co2e FROM value '
            'WHERE country=? ORDER BY sdu,scenario_id', (country,)).fetchall()).reshape(-1, 13, 3)
    blocks, scale = integer_data(raw)
    events, counts, tails, hull_sizes = reconstruct_events(blocks, scale, rate)
    production = json.loads((Path(output) / f'{country}_{rate:.2f}.json').read_text())
    points = sorted_endpoints(events)
    endpoint_hash = hashlib.sha256('\n'.join(map(str, points)).encode()).hexdigest()
    assert endpoint_hash == production['exact_endpoint_sha256'], (country, rate, 'endpoint hash')
    assert counts == [production['canonical_intervals'], production['band_intervals']]
    assert tails == [production['unbounded_canonical_intervals'], production['unbounded_band_intervals']]
    assert targets == production['targets']
    assert positive == production['positive']
    optima = exact_sweep(blocks, scale, rate, positive, events, targets, points)
    for target, result in optima.items():
        old = production['results'][target]
        for objective in ('maxE', 'minT'):
            got, expected = result[objective], old[objective]
            if expected is not None:
                expected = F(expected['E_numerator'], expected['denominator']) if objective == 'maxE' else F(expected['transfer_infimum'])
            assert got == expected, (country, rate, target, objective, str(got), str(expected))
        for key in ('feasible_points', 'feasible_open_intervals'):
            assert result[key] == old[key], (country, rate, target, key)
    return dict(country=country, rate=rate, pass_all=True, exact_endpoints=len(events),
                endpoint_sha256=endpoint_hash, action_intervals=counts, unbounded_intervals=tails,
                upper_hull_line_count=sum(hull_sizes), original_lines=len(raw)*13,
                optima={k:{o:str(v) if isinstance(v,F) else v for o,v in r.items()} for k,r in optima.items()},
                seconds=time.perf_counter()-start)


def verify_aggregation_and_witnesses(database, repository, production_path, records):
    report = json.loads((production_path/'continuous_summary.json').read_text())
    anchor = {r['country']:r for r in load_csv(repository/'data/controlled/candidate_accounts.csv') if r['id']==r['anchor_id']}
    base = {r['country']:r for r in load_csv(repository/'certificates/Frozen_Baselines.csv')}
    independent = {(r['country'],r['rate']):r for r in records}
    aggregates = []
    # Separate direct assignment argument: take each country's best value. If
    # this uses one rate only, force the cheapest possible move to the other.
    # This is not the production two-bit dynamic-program implementation.
    for label, selection in report['selections'].items():
        target, regime, objective = label.split('_')
        sign = 1 if objective == 'maxE' else -1
        choices = {}
        for country, row in sorted(anchor.items()):
            candidates = []
            for rate in (.18,.27):
                if regime == 'fixed' and rate != float(row['rate']):
                    continue
                value = independent[country,rate]['optima'][target][objective]
                if value is not None:
                    candidates.append((sign*F(value),rate))
            assert candidates, (label,country)
            choices[country] = candidates
        best = {c:max(v) for c,v in choices.items()}
        total = sum(v[0] for v in best.values())
        used = {v[1] for v in best.values()}
        if len(used) == 1:
            other = .27 if .18 in used else .18
            penalties = [best[c][0]-v for c,cs in choices.items() for v,rate in cs if rate==other]
            assert penalties, (label,'cannot use both rates')
            total -= min(penalties)
        assert sign*total == F(selection['optimum_exact']), label
        assert len(selection['policies']) == 23
        assert {p['rate'] for p in selection['policies']} == {.18,.27}
        assert {p['country'] for p in selection['policies']} == set(anchor)
        for selected in selection['policies']:
            country,rate=selected['country'],selected['rate']
            if regime=='fixed':
                assert rate==float(anchor[country]['rate'])
            independently_optimal=F(independent[country,rate]['optima'][target][objective])
            selected_optimum=(F(selected['E_numerator'],selected['denominator']) if objective=='maxE'
                              else F(selected['transfer_infimum']))
            assert selected_optimum==independently_optimal, (label,country,'selected national optimum')
        if objective=='minT':
            assert sum(F(p['transfer_infimum']) for p in selection['policies'])==F(selection['optimum_exact'])
        aggregates.append({'comparison':label,'optimum_exact':str(sign*total),'pass':True})
    # Direct integer utility evaluation at every stored-float selected policy.
    # Cache identical national policies, but count all 184 selections.
    policy_checks, cache, database_units = [], {}, 0
    witnessed_totals={label:{k:F(0) for k in ('E','C','T')} for label in report['selections']}
    with sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True) as db:
        for country, old in sorted(anchor.items()):
            raw = np.asarray(db.execute('SELECT net_econ_value,biodiversity,net_ghg_co2e FROM value WHERE country=? ORDER BY sdu,scenario_id',(country,)).fetchall()).reshape(-1,13,3)
            blocks,scale = integer_data(raw)
            e,b,c,a = blocks
            assert all(v>=0 for row in b for v in row)
            assert np.isfinite(raw).all()
            ef,bf,cf = (raw[:,:,j] for j in range(3))
            af = np.maximum(cf-cf[:,[0]],0.0)
            database_units += len(raw)
            for label, selection in report['selections'].items():
                target = label.split('_')[0]
                row = next(p for p in selection['policies'] if p['country']==country)
                witness = row['witness']
                rate,beta = row['rate'],float(witness['beta'])
                assert (beta>0)==(float(old['beta'])>0)
                key = country,rate,beta
                if key not in cache:
                    lr,br = F(rate),F(beta)
                    le,la,lb = lr.denominator*br.denominator,lr.numerator*br.denominator,br.numerator*lr.denominator
                    chosen,totals = [],[0]*4
                    for i in range(len(raw)):
                        payoff = [le*e[i][s]+la*a[i][s]+lb*b[i][s] for s in range(13)]
                        action = payoff.index(max(payoff))
                        chosen.append(action)
                        for k,values in enumerate((e,b,c,a)):
                            totals[k] += values[i][action]
                    accounts = {k:F(v,scale) for k,v in zip(('E','B','C','A'),totals)}
                    accounts['T'] = lr*accounts['A']+br*accounts['B']
                    pc,pb = rate*af,beta*bf
                    u=ef+pc+pb
                    guard=32*np.finfo(float).eps*np.maximum(1,(abs(ef)+abs(pc)+abs(pb)).max(1))
                    q=np.maximum(1,abs(ef).max(1))
                    floors=[]
                    for band in (0.,1e-6,1e-4):
                        admitted=u.max(1)[:,None]-u<=(band*q+guard)[:,None]
                        floors.append([math.fsum(np.where(admitted,v,np.inf).min(1)) for v in (ef,bf,cf)])
                    cache[key]={'accounts':accounts,'floors':floors,'assignment':hashlib.sha256(np.asarray(chosen,dtype='<i2').tobytes()).hexdigest()}
                checked=cache[key]
                assert checked['assignment']==witness['assignment_sha256'], (label,country,'allocation')
                assert all(checked['accounts'][k]==F(v) for k,v in witness['accounts_exact'].items()), (label,country,'accounts')
                for k in ('E','C','T'):
                    witnessed_totals[label][k]+=checked['accounts'][k]
                reference=base[country]
                thresholds=([float(reference['E0']),float(reference['B0'])+.05*(float(reference['Bmax'])-float(reference['B0'])),float(reference['C0'])]
                            if target=='primary' else [float(reference['E0']),float(old['Bmin']),float(old['Cmin'])])
                effective=[v-1e-8*max(1,abs(v)) for v in thresholds]
                assert all(all(v>=t for v,t in zip(floors,effective)) for floors in checked['floors']), (label,country,'floors')
                policy_checks.append({'comparison':label,'country':country,'rate':rate,'beta':beta,'pass':True,
                                      'assignment_sha256':checked['assignment'],'all_three_bands_pass':True})
    for label,totals in witnessed_totals.items():
        selection=report['selections'][label]
        for k,value in totals.items():
            assert value==F(selection['witness_totals_exact'][k]), (label,k,'exact aggregate witness')
            assert float(value)==selection['witness_totals'][k], (label,k,'rounded aggregate witness')
        if label.endswith('maxE'):
            assert totals['E']==F(selection['optimum_exact']), (label,'attained maxE')
        else:
            gap=totals['T']-F(selection['optimum_exact'])
            assert gap>=0 and float(gap)==selection['transfer_gap'], (label,'certified transfer gap')
    return {'aggregation_method':'Independent national scalar selection with necessary other-rate correction; no production DP imports',
            'aggregate_optima':aggregates,'selected_national_policies':len(policy_checks),
            'distinct_national_policies':len(cache),'country_band_checks':len(policy_checks)*3,
            'witnesses_bound_to_proven_optima':True,
            'original_units':database_units,'policy_checks':policy_checks,'pass':True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, required=True)
    parser.add_argument('--repository', type=Path, required=True)
    parser.add_argument('--production', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--countries', nargs='*')
    parser.add_argument('--reuse-interval-checks', type=Path,
                        help='Reuse this verifier own full interval certificate for a later witness/schema-only check; explicit, never a cold run')
    args = parser.parse_args()
    assert hashlib.sha256(args.database.read_bytes()).hexdigest() == MATRIX_SHA
    anchor = {r['country']:r for r in load_csv(args.repository/'data/controlled/candidate_accounts.csv') if r['id']==r['anchor_id']}
    baselines = {r['country']:r for r in load_csv(args.repository/'certificates/Frozen_Baselines.csv')}
    tasks = []
    for country, row in sorted(anchor.items()):
        if args.countries and country not in args.countries:
            continue
        base = baselines[country]
        targets = {'primary':[float(base['E0']),float(base['B0'])+.05*(float(base['Bmax'])-float(base['B0'])),float(base['C0'])],
                   'strict':[float(base['E0']),float(row['Bmin']),float(row['Cmin'])]}
        for rate in (.18,.27):
            tasks.append((str(args.database),str(args.production),country,rate,targets,float(row['beta'])>0))
    begin = time.perf_counter()
    if args.reuse_interval_checks:
        records=json.loads(args.reuse_interval_checks.read_text())['records']
        assert len(records)==len(tasks)
        for r in records:
            latest=json.loads((args.production/f"{r['country']}_{r['rate']:.2f}.json").read_text())
            assert r['endpoint_sha256']==latest['exact_endpoint_sha256']
            for target,values in r['optima'].items():
                for objective in ('maxE','minT'):
                    s=latest['results'][target][objective]
                    expected=None if s is None else (F(s['E_numerator'],s['denominator']) if objective=='maxE' else F(s['transfer_infimum']))
                    assert (None if values[objective] is None else F(values[objective]))==expected
    else:
      with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = []
        for result in pool.map(verify_one,tasks):
            records.append(result)
            print(json.dumps({k:result[k] for k in ('country','rate','pass_all','seconds')}),flush=True)
    report = dict(passed=True,matrix_sha256=MATRIX_SHA,method='Independent exact upper envelopes plus separate event-set sweep',
                  production_imports=False,country_rate_cases=len(records),seconds=time.perf_counter()-begin,records=records)
    if not args.countries:
        report['aggregation_and_replay']=verify_aggregation_and_witnesses(args.database,args.repository,args.production,records)
    report['seconds']=time.perf_counter()-begin
    report['interval_checks_reused']=bool(args.reuse_interval_checks)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('records','aggregation_and_replay')},indent=2))


if __name__ == '__main__':
    main()
