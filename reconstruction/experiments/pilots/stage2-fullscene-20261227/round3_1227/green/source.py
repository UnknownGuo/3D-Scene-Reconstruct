"""Only public names go to Poly Haven. Freeze exact acquired bytes; no scene data in requests."""
from pathlib import Path
import sys,json
G=Path(__file__).resolve().parent
sys.path.insert(0,str(G.parents[1]/'assets'))
import polyhaven_cache as ph

def acquire(key,fmt,cache,online):
    target=cache/key/fmt/'1k'
    if not target.exists() and online:
        found=ph.search(key.replace('_',' '),None,5)
        if not any(x['id']==key for x in found):raise ValueError(('provider catalog mismatch',key,found))
        (G/(key+'.search.json')).write_text(json.dumps(found,indent=1))
    rec=ph.download(key,cache,fmt,'1k',online)
    if rec['id']!=key or rec['license']!='CC0-1.0' or rec['provider']!='Poly Haven':raise ValueError('unverified provenance')
    print(key,rec['entry'],rec['license'],rec['files'][rec['entry']]['sha256'],flush=True)
    return rec,target/ph.safe_path(rec['entry'])
if __name__=='__main__':acquire(sys.argv[1],sys.argv[2],G/'cc0',True)
