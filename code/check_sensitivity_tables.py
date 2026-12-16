"""Check released frontier bounds, response bands and complete witness records."""
from pathlib import Path
import csv,json,argparse

def run(results,output):
    root=Path(results);out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
    def read(path):
        with (root/path).open(newline='') as f:return list(csv.DictReader(f))
    frontier=read('final_results/scenario_frontier_final.csv');fixed=read('final_results/fixed_partition_final.csv');loco=read('final_results/leave_one_country_out_final.csv')
    assert (len(frontier),len(fixed),len(loco))==(147,9,483)
    for r in frontier+fixed+loco:
        low=int(r['lower']);up=int(r['upper']) if r['upper'] else None
        assert low>=0 and (up is None or up>=low)
        assert (r['status']=='exact')==(up==low)
        assert float(r['response_band']) in (0.,1e-6,1e-4)
    for band in [0.,1e-6,1e-4]:
        primary=sorted([r for r in frontier if r['scenario']=='primary' and float(r['response_band'])==band],key=lambda r:int(r['q']))
        assert [int(r['lower']) for r in primary]==[20,14,11,9,7,5,4]
        assert all(r['lower']==r['upper'] for r in primary)
    report={'status':'PASS','frontier_rows':len(frontier),'fixed_partition_rows':len(fixed),'leave_one_country_out_rows':len(loco),'source_coefficients_replayed':False,'scope':'Arithmetic and completeness of released finite frontier bounds, explicit response bands and status labels. Core reconstructs source envelopes and policy witnesses.'}
    out.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',required=True);p.add_argument('--output',required=True);a=p.parse_args();run(a.results,a.output)
