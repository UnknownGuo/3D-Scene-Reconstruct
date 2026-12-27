"""Derive direction votes for isolated collectors and platform clearances from the same modeling site only."""
from secondlook import *
from deck4 import level
def answers(q):
    first=answer(q);second=answer(q,'rescue.json')
    return dict(first,**second)
def checked(v):
    return v.get('kind')=='solar_thermal' and v.get('confidence',0)>=69 and len(v['barrel_columns'])>=1 and len(v['collector_columns'])>=1
def result(q):
    return (load(q/'rows.json')if(q/'rows.json').exists()else dict(machines=[]))
def priors(site):
    roofz=[];directions=[]
    for k in readlist():
        if not k.startswith(site+'/'):continue
        q=DATA/k;s=result(q)
        if len(s['machines'])>=4:
            c=answers(q);good=[t['xy']for i,t in enumerate(s['machines'])if checked(c.get('row'+str(i),{}))]
            if len(good)>=3:
                r=Roof(q);d=level(r,np.array(good),s['model']['z'])
                if d:roofz.append(dict(key=k,delta=d['barrel_clearance'],z=d['z'],n=len(good)))
            continue
        verdict=critiques(q)
        if not verdict:continue
        aa=answers(q);seen=[]
        for t in tracks(q):
            n='ray'+str(t['index']);v=verdict.get(n,{});o=aa.get(n,{})
            if not (certain(v) and v['toward'] in ('up','down') and t['n']>=3 and t['rms']<.147 and t['above']>.26):continue
            if o and (not checked(o) or (v['toward']=='down' and o['rack']=='above') or (v['toward']=='up' and o['rack']=='below')):continue
            if len(seen)==0:r=Roof(q)
            sign=1 if v['toward']=='down'else -1
            vec=sign*r.R@left(t['u']);seen.append(vec)
        if seen:directions.append(dict(key=k,V=unit(np.mean(seen,0))))
    d=dict(clearance=None,deck_sources=roofz,orientations=directions,sense=None)
    if len(roofz)>=3:d['clearance']=np.median([o['delta']for o in roofz])
    if len(directions)>=3:
        A=np.array([o['V']for o in directions]);B=unit(np.median(A,0))
        if np.mean(A@B>.75)>=.65:d['sense']=B
    return d
if __name__=='__main__':
    for site in (sys.argv[1:] or sorted(set(k.split('/')[0]for k in readlist()))):
        p=priors(site);commit(R/(site+'_priors.json'),p)
        print(now(),site,len(p['deck_sources']),p['clearance'],len(p['orientations']),p['sense'])
