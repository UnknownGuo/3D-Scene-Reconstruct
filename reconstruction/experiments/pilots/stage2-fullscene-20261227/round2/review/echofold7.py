"""Bind independent native & reference replays to the read-only D5 evidence. Do not rerun or upgrade the held geometry."""
from core import *
from collections import Counter
from dossier6 import table

def proof(q):
    R=Path('audit/echo7'); checks=Path.home()/'logs'; codes={p.name:p.read_text().strip() for p in sorted(checks.glob('s2r2_echo7*.rc'))};expected={'s'}|{'i'+str(i) for i in range(6)}|{'v'+str(i)for i in range(7)}
    req(set(codes)=={'s2r2_echo7'+k+'.rc'for k in expected} and set(codes.values())=={'0'},'incomplete jobs')
    fields=dict(diffraction=True,edge_diffraction=True,diffraction_lit_region=True,los=True,diffuse_reflection=False,max_depth=1,refraction=False,specular_reflection=True,synthetic_array=True,nthreads=1,freq_hz=3500000000.,max_num_paths_per_src=1000000,samples_per_src=262144)
    H=dict(checker=sha(__file__),echo_code=sha('review/echo7.py'),base_code=sha('review/control7.py'),exit=codes,sites={},differences=[],stations=0,calls=0,empty=0,flags=fields,source_verification=False)
    req(H['base_code']==q['controller'],'unexpected controller');rows=[];records={(x['site'],x['name']):x for x in q['readout']['per_station']};req(len(records)==939,'source columns')
    for s in sites:
        p=R/s;o=Path('control7',s);g=Path('assembled_d5',s);td=load(p/'trace.json');m=load(p/'cold.json');plan=g/'eaves/plan.json';names=[x['name']for x in load(plan)['edges']if 'probe'in x]
        req(m['site']==s and m['producer']==td['controller']==H['base_code'] and td['producer']==H['echo_code'] and td['cold']==sha(p/'cold.json')==sha(o/'cold.json')==q['sites'][s]['receipt'],'wrong script/cold '+s)
        req(m['adapter']==sha('src/rf.py') and m['script']==sha(P/'src/rtlinks.py') and m['native']==sha(g/'rt/scene.xml') and m['reference']==sha(g/'welded/rt/scene.xml') and m['map']==sha(g/'rt/topology/split_membership.npz') and m['plan']==sha(plan) and m['bridge']==sha(Path('bridge_5b',s,'binding.json')),'not D5')
        req(m['version']=='2.2.0' and m['freq']==[fields['freq_hz']]*2 and m['threads']==1 and m['seeds']==[42,73] and m['n']==fields['samples_per_src'],'run configuration')
        target=set(names);n=len(names);count=td['shards'];req(n==len(target)==q['sites'][s]['n'] and target==set(td['receipts'])=={j.stem for j in p.glob('B*.json')}=={j.stem for j in o.glob('B*.json')},'coverage')
        req(len(td['logs'])==count==len(list(p.glob('receipt*.json')))==len(list(p.glob('arguments*.jsonl'))),'log count');ok=0;calls=0;empty=Counter()
        for i in range(count):
            path=p/f'receipt{i}.json';f=p/f'arguments{i}.jsonl';meta=load(path);req(td['logs'][i]==[sha(path),sha(f)]and meta['raw']==sha(f) and meta['slot']==i and all(meta[k]==td[k] for k in ('controller','producer','cold','shards')),'raw logs')
            batch=names[i::count];log=[json.loads(l) for l in f.read_text().splitlines()];req(len(log)==len(batch)*4 and set(batch)==set(meta['receipts']),'log slices')
            for j,key in enumerate(batch):
                rec=td['receipts'][key];a=o/(key+'.json');b=p/a.name;x=records[s,key];trial=load(b);req(rec==meta['receipts'][key] and rec['first']==sha(a)==x['sha'] and rec['second']==sha(b) and len(rec['args'])==4,'station id')
                if rec['first']!=rec['second']: H['differences'].append([s,key])
                else: ok+=1
                req(trial['binding']==td['cold'] and trial['probe']==x['probe'] and trial['serial']==x['serial']==sha(Path('serial6/a',s,a.name))==sha(Path('serial6/b',s,a.name)),'probe mutation')
                for t,(arm,seed) in enumerate([('parent',42),('split',42),('parent',73),('split',73)]):
                    k=j*4+t;z=rec['args'][t];val=trial['trials'][str(seed)][arm];raw=dict(**fields,mode=arm,seed=seed,station=key,seq=k);req(log[k]==raw and z==dict(**raw,empty=(val.get('reason')=='no_path')),'missing or changed invocation '+key);calls+=1
                    if z['empty']:empty[arm+str(seed)]+=1
                x['echo']={'raw':td['logs'][i][1],'slot':i,'seq0':j*4,'file':rec['second'],'empty':[v['empty']for v in rec['args']]}
        small=sum(empty.values());H['stations']+=n;H['calls']+=calls;H['empty']+=small;H['sites'][s]=dict(n=n,fresh=calls,equal=ok,empty=dict(empty),trace=sha(p/'trace.json'),native=m['native'],parent=m['reference'],cold=td['cold'],logs=td['logs']);rows.append([s,n,calls,small,ok if n else '—',n-ok if n else '—'])
    req((H['stations'],H['calls'],H['empty'])==(939,3756,22)and not H['differences'],'different echo');H['source_verification']=True;q['echo']=H
    grid=table('场景|站位|新调用|空返回|相同回执|差异',rows,'echoTable7')
    return f"""<div id="echo7"><h3>另起进程复算，939 份逐站记录完全相同</h3><p>焊接参照和原生分体分别以种子 42、73 重算。读取求解器入口的实参，逐一核实 3.5 GHz、单线程、262,144 样本和两个绕射开关。14 个作业正常结束，3,756 次调用中 22 次没有可用路径，均留在原分母。两种方案的复算都重现了分体丢边。</p>{grid}<p>逐站 JSON 按字节比较，不包含计时；空返回指求解器返回空路径数组，并非所有目标边未命中。按面方案沿用另两次单线程结果，没有计入这 3,756 次。重复计算得到相同结果，不等于物理验证通过，也不抵消旧双线程的差异。<a href="#examine7">查看每站判定与调用凭据</a></p></div>"""
