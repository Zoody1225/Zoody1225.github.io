from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess, hashlib, csv
root=Path(__file__).resolve().parents[1]
raw=root/'data/raw'
urls={f'{k}_D.xpt':f'https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2005/DataFiles/{k}_D.xpt' for k in ['DEMO','SMQ','BMX','BPX','CBC']}
lmf='NHANES_2005_2006_MORT_2019_PUBLIC.dat'
urls[lmf]='https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/'+lmf
def fetch(name):
    path=raw/name
    tmp=path.with_suffix('.part')
    if not path.exists():
        subprocess.run(['curl','-fsSL','--retry','3','--max-time','180',urls[name],'-o',str(tmp)],check=True)
        b=tmp.read_bytes()
        assert b.startswith(b'HEADER RECORD') if name!=lmf else len(b)==506774 and all(46<=len(x)<=48 for x in b.splitlines())
        tmp.replace(path)
    b=path.read_bytes()
    print(name,len(b),flush=True)
    return [name,urls[name],len(b),hashlib.sha256(b).hexdigest()]
def download():
    raw.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(6) as pool:
        rows=list(pool.map(fetch,urls))
    with (raw.parent/'sources.csv').open('w',newline='',encoding='utf-8-sig') as f:
        csv.writer(f).writerows([['file','url','bytes','sha256']]+rows)
if __name__=='__main__': download()

