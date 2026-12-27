"""Independent tight crops for disambiguating additional rows, tanks and isolated collectors."""
from secondlook import *
def assemble(q):
    if (q/'sweep.json').exists():
        m=load(q/'rows.json')['model'];s=load(q/'sweep.json')
        need(s['old']==digest(q/'rows.json'),'outdated sweep')
        return [dict(key='gap'+str(i),xy=t['xy'],u=m['u'],v=m['v'],w=m['w'],z=m['z'],frames=t['frames']) for i,t in enumerate(s['raw']) if t['status']!='matched']
    p=critiques(q)
    survey=[(tag+str(j),a)for tag in ('roof','second','discover')for j,a in enumerate(load(q/(tag+'.json'))['objects'])if a['kind']in ('solar_thermal','tank')and len(a['box'])==4]
    if not survey and not any(o['kind'] in ('solar_thermal','tank') for o in p.values()):return []
    r=Roof(q)
    targets=[];recovered=load(q/'questions.json')['blocks']if(q/'questions.json').exists()else []
    existing={s['key']for b in recovered for s in b['rows']}
    pairs=tracks(q);seeds=load(q/'probes.json')['rows']
    def add(name,point,z,U,w,frames):
        if name in existing or not (.01<min(w,10) and r.distance(point)<.11 and -.2<z-r.roof(point)<3.4):return
        if any(length(np.asarray(t['xy'])-point)<.57 for t in targets):return
        targets.append(dict(key=name,xy=point,u=U,v=left(U),w=float(np.clip(w,1.02,2.65)),z=z,frames=list(frames)))
    for t in pairs:
        key='ray'+str(t['index']);v=p.get(key,{})
        if key in existing:continue
        if t['rms']<.145 and t['n']>=2 and t['baseline']>.14 and .81<t['w']<3:
            near=any(dbox(t['xy'],r.denorm(a['box']))<.32 for _,a in survey)
            if near or v.get('kind')in ('solar_thermal','tank'):
                add(key,t['xy'],t['z'],t['u'],t['w'],[f['frame']for f in t['support']])
    for t in seeds:
        v=p.get(t['link'][0],{})
        if not (v.get('kind')in ('solar_thermal','tank') or any(j.startswith('old')and any(a['id']==j[3:]and a['kind']in('solar_thermal','tank')for a in v3(q)) for j in t['link'])):continue
        if not set(t['link']) & existing:add(t['link'][0],np.array(t['xy']),t['z'],np.array(t['u']),t['w'],t['frames'])
    for k,o in survey:
        x,y,b,h=r.denorm(o['box'])
        if not .24<min(b-x,h-y)<3.75 or max(b-x,h-y)>6.5:continue
        c=np.array([(x+b)/2,(y+h)/2])
        if any(length(c-t['xy'])<1.0 and 'ray'+str(t['index'])in existing for t in pairs):continue
        U=np.eye(2)[int(o.get('edge') in ('left','right'))];p0=c.copy()
        widths=np.array([b-x,h-y]);w=U@widths
        if o.get('edge')=='top':c[1]=y+.20*(h-y)
        if o.get('edge')=='bottom':c[1]=h-.20*(h-y)
        if o.get('edge')=='left':c[0]=x+.20*(b-x)
        if o.get('edge')=='right':c[0]=b-.20*(b-x)
        a,d=np.maximum([0,0],r.pixels([x-.15,y-.15]));e,f=r.pixels([b+.15,h+.15])
        data=r.d['depth'][d:f,a:e]
        if not np.isfinite(data).any():continue
        top=float(np.nanpercentile(data,94))
        z=max(r.roof(c)+.24,top-.15)
        add(k,c,z,U,w,[])
    return targets[:9]
def run(keys):
    pending=set(keys);tasks=[]
    with concurrent.futures.ThreadPoolExecutor(2)as pool:
        while pending:
            before=len(pending)
            for k in sorted(pending):
                q=DATA/k;file=q/'rescue.json'
                if not (q/'discover.json').exists()or not (q/'questions.json').exists():continue
                if load(q/'probes.json')['rows']and not (q/'verdict.json').exists():continue
                if not file.exists():
                    queries=assemble(q);blocks=build(q,queries,'extra')
                    commit(file,dict(primary=digest(q/'primary.json'),blocks=blocks))
                    if queries:print(now(),k,[o['key']for o in queries])
                for b in load(file)['blocks']:tasks.append(pool.submit(work,q,b))
                pending.remove(k)
            if before==len(pending) and pending:
                if all((D/'logs'/(t+'.exit')).exists()for t in ('probes','second','discover')):
                    raise RuntimeError('Missing data: '+str(pending))
                time.sleep(12)
        ok=[f.result()for f in tasks]
    print(now(),len(keys),'finished',sum(ok),len(ok));need(all(ok),'incomplete')
if __name__=='__main__':run(sys.argv[1:]or readlist())
