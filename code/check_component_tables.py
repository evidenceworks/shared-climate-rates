"""Verify grouping and failure counts of released conditional stress results."""
from pathlib import Path
from collections import defaultdict
import csv,json,argparse

def run(results,output):
    p=Path(results);out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
    def read(name):
        with (p/name).open(newline='') as f:return list(csv.DictReader(f))
    countries=read('country_stress.csv');summary=read('stress_summary.csv');groups=defaultdict(list)
    for r in countries:
        groups[(r['scenario'],r['floor_mode'],r['architecture'],r['response_band'])].append(r)
        failures=[]
        for k in ['E','B','C']:
            floor=float(r[k+'_floor']);failed=float(r[k+'_min'])<floor-1e-8*max(1,abs(floor))
            assert failed==(r[k+'_failed']=='True');failures.append(failed)
        assert (r['all_guarantees_pass']=='True')==(not any(failures))
    for r in summary:
        group=groups[(r['scenario'],r['floor_mode'],r['architecture'],r['response_band'])]
        assert len(group)==23
        failed=[x['country'] for x in group if x['all_guarantees_pass']=='False']
        assert len(failed)==int(r['countries_failed'])
        assert set(failed)==set(r['failed_countries'].split('|'))-set([''])
    report={'status':'PASS','country_response_checks':len(countries),'summary_groups':len(summary),'source_coefficients_replayed':False,'scope':'Arithmetic and completeness of released conditional stress records; no new source response calculation'}
    out.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',required=True);p.add_argument('--output',required=True);a=p.parse_args();run(a.results,a.output)
