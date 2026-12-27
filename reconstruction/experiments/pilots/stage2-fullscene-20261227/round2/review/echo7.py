"""Independent single-thread replay of native and reference. Observe kwargs at PathSolver, not inferred from early returns. The facewise arm remains imported from serial6, never counted as fresh."""
from core import *
import os,sys,json,time
import control7 as ctl
from edges2 import write
base=Path('audit/echo7'); original=ctl.scenario

def output(*parts):
    if parts and str(parts[0])=='control7': return base.joinpath(*parts[1:])
    return Path(*parts)

def run(site,slot,total):
    root=base/site;root.mkdir(parents=True,exist_ok=True)
    rows=[a for a in load(Path('assembled_d5',site,'eaves/plan.json'))['edges'] if 'probe'in a][slot::total]
    stream=root/('arguments%d.jsonl'%slot); args=[]
    with stream.open('x',buffering=1)as log:
        def scenario(path):
            scene,solver,tx,rx=original(path);mode='parent' if path.parent.name=='welded'else'split'
            def audited(sc,**kw):
                seq=len(args);name=rows[seq//4]['name'];expect=('parent','split')[seq%2];req(mode==expect,'wrong order');info=dict(**kw,freq_hz=float(sc.frequency[0]),nthreads=int(ctl.dr.thread_count()),mode=mode,station=name,seq=seq);req(info['nthreads']==1 and info['seed']==[42,42,73,73][seq%4] and info['edge_diffraction']and info['diffraction'] and info['samples_per_src']==262144,'drift');log.write(json.dumps(info,sort_keys=True)+'\n');val=solver(sc,**kw);info['empty']=val.valid.numpy().size==0;args.append(info);return val
            return scene,audited,tx,rx
        ctl.scenario=scenario;ctl.Path=output;ctl.solve(site,slot,total)
    req(len(args)==4*len(rows),'missing arm');meta=dict(controller=sha('review/control7.py'),producer=sha(__file__),cold=sha(root/'cold.json'),slot=slot,shards=total,raw=sha(stream),receipts={});
    for j,t in enumerate(rows):
        k=t['name'];p=root/(k+'.json');meta['receipts'][k]=dict(first=sha(Path('control7',site,p.name)),second=sha(p),args=args[4*j:4*j+4]);
    write(root/('receipt%d.json'%slot),meta)

def join():
    for s in sites:
        root=base/s;d=load(root/'receipt0.json');n=d['shards'];data=dict(producer=sha(__file__),controller=sha('review/control7.py'),cold=sha(root/'cold.json'),receipts={},shards=n,logs=[]);names={p.stem for p in Path('control7',s).glob('B*.json')}
        for slot in range(n):
            p=root/('receipt%d.json'%slot);a=load(p);stream=root/('arguments%d.jsonl'%slot);req(a['slot']==slot and a['raw']==sha(stream) and all(a[i]==data[i] for i in ['producer','controller','cold','shards']),'log mismatch');data['logs'].append([sha(p),sha(stream)]);req(not(set(a['receipts']) & set(data['receipts'])),'overlap');data['receipts'].update(a['receipts']);logged=[json.loads(l) for l in stream.read_text().splitlines()];req(len(logged)==len(a['receipts'])*4,'invoke count')
            for record in a['receipts'].values():
                for val in record['args']:req(logged[val['seq']]=={k:v for k,v in val.items()if k!='empty'},'unexpected change')
        req(set(data['receipts'])==names,'selection');write(root/'trace.json',data);print(s,len(names),sum(r['first']!=r['second']for r in data['receipts'].values()))
if __name__=='__main__':
    if sys.argv[1]=='join':join()
    else:
        for site in sys.argv[3:]:run(site,int(sys.argv[1]),int(sys.argv[2]))
