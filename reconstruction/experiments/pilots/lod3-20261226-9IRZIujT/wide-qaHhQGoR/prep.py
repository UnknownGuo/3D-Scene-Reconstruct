"""Precompute registered survey + elevations in reverse order, atomically stage only successful caches."""
import os,sys,subprocess,json,datetime,time,shutil
from pathlib import Path
W=Path(__file__).resolve().parent;A=W.parent;B=A/'jobs'/W.name
items=json.loads((W/'manifest.json').read_text())['rows']
subprocess.run(['sha256sum','--quiet','-c',str(W/'frozen.sha256')],cwd=A,check=True)
def main():
    for x in items[::-1][int(sys.argv[1])::int(sys.argv[2])]:
        k=x['key'];q=B/k;pending=(W/'states'/(k.replace('/','-')+'.json'))
        if q.exists() or pending.exists():continue
        while int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])<9*1048576 or (W/'holdprep').is_file():time.sleep(5)
        tmp=W/'staging'/k;tmp.mkdir(exist_ok=True,parents=True)
        print(datetime.datetime.now().isoformat(),k,'preparing',flush=True)
        with (W/'log'/(k.replace('/','-')+'.prep')).open('a') as log:
            for mod,argv in [('survey',k.split('/')),('elevations',[])]:
                run=subprocess.run([sys.executable,'-u','src/'+mod+'.py',*argv,str(tmp)],cwd=A,stdout=log,stderr=subprocess.STDOUT)
                if run.returncode:break
        if not run.returncode and not q.exists() and not pending.exists():
            q.parent.mkdir(exist_ok=True,parents=True)
            (tmp/'prepared.txt').write_text('survey.py and elevations.py from frozen run. Modeling views only.\\n')
            subprocess.run(['mv','-nT',str(tmp),str(q)],check=True)
        print(datetime.datetime.now().isoformat(),k,'prepared' if (q/'prepared.txt').exists() else 'skipped',run.returncode,flush=True)
if __name__=='__main__':main()
