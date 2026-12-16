"""Optional reconstruction. Supply a directory of original batches and a NEW output folder.
Run with no arguments for the separate synthetic parser check.
"""
from pathlib import Path
import sys, gzip, hashlib, io, sqlite3, zipfile, shutil, tempfile
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
FIELDS='biodiversity carbon forestry_value grazing_value grazing_methane cropland_value transition_cost net_econ_value net_ghg_co2e'.split()
SCENARIOS='sustainable_current restoration forestry_expansion grazing_expansion extensification_current_practices extensification_intensified_rainfed extensification_intensified_irrigated extensification_bmps_rainfed extensification_bmps_irrigated fixedarea_intensified_rainfed fixedarea_intensified_irrigated fixedarea_bmps_rainfed fixedarea_bmps_irrigated'.split()
def parse(raw,summary,scenario,keys=None):
    tab=pd.read_csv(io.BytesIO(raw)).sort_values("SDUID")
    ids=tab.SDUID.to_numpy()
    values=tab[FIELDS].to_numpy(dtype="float64")
    assert len(set(ids))==len(ids)>0 and np.isfinite(values).all()
    assert np.array_equal(ids,ids.astype('int64')) and (keys is None or np.array_equal(ids,keys))
    production=tab.forestry_value+tab.grazing_value+tab.cropland_value
    for a,b in [(production,tab.production_value),(production-tab.transition_cost,tab.net_econ_value),
                (tab.carbon*(44/12)-tab.grazing_methane*.001*20,tab.net_ghg_co2e)]:
        assert np.allclose(a,b,rtol=1e-10,atol=1e-5)
    name,=[q for q in summary.index if str(q).split('/')[-1].removesuffix('.csv')==scenario]
    for f in FIELDS:
        t=summary.loc[name,f]
        assert abs(tab[f].sum()-t)<1e-7*max(1,abs(t))
    return ids,values

def rebuild(src,dest):
    dest.mkdir(parents=True,exist_ok=False)
    ref=sqlite3.connect(':memory:')
    ref.deserialize(gzip.decompress(b''.join(p.read_bytes() for p in sorted((ROOT/'inputs').glob('*.part*')))))
    assert list(enumerate(SCENARIOS))==ref.execute("select * from scenario order by 1").fetchall()
    db=sqlite3.connect(dest/'rebuilt.sqlite')
    for sql, in ref.execute("select sql from sqlite_master where type='table'"):db.execute(sql)
    db.executemany('insert into scenario values (?,?)',enumerate(SCENARIOS))
    for j,cee,batch,member,n in ref.execute('select * from country order by 1'):
        with zipfile.ZipFile(src/batch) as outer,tempfile.TemporaryFile() as temp:
            assert outer.namelist().count(member)==1
            with outer.open(member) as f:shutil.copyfileobj(f,temp)
            with zipfile.ZipFile(temp) as z:
                def load(name):
                    assert z.namelist().count(name)==1
                    raw=z.read(name)
                    size,crc,sha,kind=ref.execute("select bytes,crc32,sha256,kind from provenance where country=? and path=?",(j,name)).fetchone()
                    assert (size,crc,sha)==(len(raw),format(z.getinfo(name).CRC,'08x'),hashlib.sha256(raw).hexdigest())
                    db.execute('insert into provenance values (?,?,?,?,?,?)',(j,name,size,crc,sha,kind))
                    return raw
                summary=pd.read_csv(io.BytesIO(load(j+'/value_table_summary.csv')),index_col=0)
                keys=None
                for sid,action in enumerate(SCENARIOS):
                    keys,vals=parse(load(f'{j}/ValueTables/{action}.csv'),summary,action,keys)
                    assert len(keys)==n
                    db.executemany('insert into value values (?,?,?,?,?,?,?,?,?,?,?,?)',
                        ((j,int(i),sid,*map(float,v)) for i,v in zip(keys,vals,strict=True)))
                path,=[name for name in z.namelist() if name.endswith(('.yaml','.yml'))]
                db.execute("insert into config values (?,?,?)",(j,path,load(path).decode('utf-8-sig')))
                db.execute('insert into country values (?,?,?,?,?)',(j,cee,batch,member,n))
        print(j,n,flush=True)
    for name in ['config','value','scenario','country','provenance']:
        q=f'select * from {name} order by 1,2'+(',3' if name=='value' else '')
        for left,right in zip(ref.execute(q),db.execute(q),strict=True):assert left==right
    assert db.execute('select count(*) from value').fetchone()==(1139372,)
    db.commit()
    db.close()
    print("All 1,139,372 keys and nine fields match the analytical database.")

def example():
    s=SCENARIOS[0]
    t=pd.DataFrame([[2,2,3,1,1,0,2,0,4,11,4],[1,1,3,1,1,0,2,0,4,11,4]],columns=['SDUID']+FIELDS+['production_value'])
    summary=pd.DataFrame([t[FIELDS].sum().values],index=[s],columns=FIELDS)
    ids,v=parse(t.to_csv(index=False).encode(),summary,s)
    assert list(ids)==[1,2] and list(v[:,0])==[1,2]
    for field in ['SDUID','net_econ_value','net_ghg_co2e','biodiversity']:
        bad=t.copy()
        bad.loc[0,field]=1 if field=='SDUID' else 77
        try:parse(bad.to_csv(index=False).encode(),summary,s,ids)
        except AssertionError:continue
        raise AssertionError(field)
    print("Synthetic parser checks passed including duplicate keys, identities and summaries.")
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    if len(sys.argv)==1:example()
    else:rebuild(*map(Path,sys.argv[1:]))

