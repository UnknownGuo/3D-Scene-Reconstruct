"""Read immutable tail ranges of the same public archive. Feed only complete not-yet-requested pieces."""
from pathlib import Path
import subprocess,re,os,time,json,concurrent.futures
root=Path(os.environ['W'])/'incoming/zenodo-7360996/Flug_100.zip.pieces'
d=json.loads((root/'source.json').read_text())
out=Path(os.environ['U'])/'api_parts';out.mkdir(exist_ok=True)
def one(i):
    left=i*d['partsize'];right=min(left+d['partsize'],d['length'])-1
    name='%012d'%left;file=root/(name+'.bin');frag=out/(name+'.part')
    if file.exists() or (root/(name+'.headers')).exists() or (Path(os.environ['U'])/'download'/(name+'.info')).exists():return
    head=out/(name+'.info')
    r=subprocess.run(['curl','-4','-fsSL','--connect-timeout','12','--max-time','260','--max-filesize',str(right-left+1),'-D',str(head),'-r',f'{left}-{right}','-o',str(frag),'https://zenodo.org/api/records/7360996/files/Flug_100.zip/content'])
    if r.returncode:return
    if frag.stat().st_size!=right-left+1:return
    if not re.search('content-range: bytes %d-%d/%d'%(left,right,d['length']),head.read_text(),re.I):return
    if not file.exists() and not (root/(name+'.headers')).exists():
        try:os.link(frag,file)
        except FileExistsError:return
    print(i,frag.stat().st_size,time.strftime('%T'))
with concurrent.futures.ThreadPoolExecutor(3)as t:
    list(t.map(one,list(range(159,181))+list(range(158,133,-1))))
