"""Recover a rejected bank layout without relaxing the original primary loss or moving the ray anchors."""
from terrace4 import *
def banks(units):
    centers=np.array([u['evidence']['axis'][:2]for u in units])
    V=np.array(units[0]['evidence']['facing_vector'])[:2];U=-left(V)
    d=centers[:,None]-centers[None,:]
    # Adjacent units share one strip; air shafts may legitimately separate banks.
    mask=(abs(d@V)<.47)&(abs(d@U)<3.26)
    n,ids=connected_components(mask,directed=False)
    return [[units[j]for j in np.flatnonzero(ids==i)]for i in range(n)]
def fitted(h,deck,units,behind,ahead,side):
    plane,_,higher=plane_parts(h,deck['top']);safe=plane.difference(higher).buffer(-.085,join_style=2)
    boxes=[]
    for row in banks(units):
        V=np.array(row[0]['evidence']['facing_vector'])[:2];U=-left(V);R=np.stack([U,V],1)
        vertices0=np.vstack([np.array(body(o).exterior.coords) for o in row])
        lo=(vertices0@R).min(0)-[side,behind]
        hi=(vertices0@R).max(0)+[side,ahead]
        a,b=lo;x,y=hi
        boxes.append(Polygon(np.array([[a,b],[x,b],[x,y],[a,y]])@R.T))
    shape=sh.union_all(boxes).buffer(.065,join_style=2).buffer(-.065,join_style=2).intersection(safe)
    shape=sh.set_precision(shape,.001).simplify(.008,preserve_topology=True)
    shape=sh.union_all([p for p in sh.get_parts(shape)if p.area>.36])
    need(shape.is_valid and plane.contains(shape)and higher.disjoint(shape)and .9<shape.area<.75*plane.area,'unsafe repair')
    # End ports and support shoes must fit with the same physical load constraints as the first trial.
    for o in units:
        g=body(o);need(g.difference(shape).area<.019*g.area,'overhang into old top')
    cut=dict(deck,cut=sh.to_geojson(shape),area=shape.area,layout='individually bounded banks',sides=[behind,ahead,side],
             source_frames=sorted({i for o in units for i in o['evidence']['frame_ids']}))
    h1=change(h,cut);s=Surface(h1)
    for o in units:
        audit_contacts(o,s);need(clearance(o,s,False)>-.016,'new intersection')
    return cut
def assess(cams,before,scenes):
    rates=Sums(1,1+len(scenes))
    for (_,C),old in zip(cams,before):
        z=C['z'];dep=[old]+[render(C,v)[0]for v in scenes];sel=np.logical_or.reduce([altered(old,d)for d in dep[1:]]) & hits(z)
        if np.any(sel):rates.add(np.zeros(sel.sum(),int),[err(z[sel],d[sel])for d in dep])
    decision=int(np.argmin(rates.cost(0)))if rates.pix[0]>=220 and rates.views[0]>=2 else 0
    return decision,rates.measures(0)
def attempt(k):
    q=DATA/k;source=load(q/'heating.json')
    if not source['comparison'] or source['comparison']['selected']>0:return
    h=base(k);denied=[]
    items,orig,_=collect(Roof(q),h,denied)
    need(items and orig,'cannot replay')
    cams=list(primary(q,False));before=[render(C,make(h,[]))[0]for _,C in cams]
    plans=[];cycles=[];supported=[]
    def consider(heaters,profiles=None):
        options=[]
        for arg in (profiles or [(.115,.115,.16),(.12,.46,.22),(.49,.13,.24),(.36,.37,.43)]):
            try:
                d=fitted(h,orig,heaters,*arg)
                options.append((heaters,d,make(change(h,d),heaters)))
            except ValueError as error:cycles.append(dict(invalid=arg,reason=str(error)))
        return options
    plans=consider(items)
    initial,msg=assess(cams,before,[t[2]for t in plans])if plans else(0,None)
    cycles.append(dict(step='tight bounds',choice=initial,metrics=msg))
    # Also search disconnected physical banks. No independent or review frame enters this search.
    if not initial:
        for row in banks(items):
            if len(row)<2:continue
            alts=consider(row,[(.15,.17,.21),(.32,.46,.34),(.135,.32,.18)])
            if not alts:continue
            ix,rec=assess(cams,before,[o[2]for o in alts])
            cycles.append(dict(step='bank',units=[t['candidate']for t in row],choice=ix,metrics=rec))
            if ix:
                supported.extend(row)
                if len(row)>=3:plans.append(alts[ix-1])
        if len(supported)>=3 and len(supported)<len(items):plans.extend(consider(supported))
    if plans:
        scenes=[t[2]for t in plans]+[make(change(h,t[1]),[])for t in plans]
        ix,rec=assess(cams,before,scenes)
        # A bare terrace has no physical justification on its own. It is a diagnostic comparison only.
        ix=int(np.argmin(rec['cost'][:len(plans)+1])) if rec['views']>=2 and rec['pixels']>=220 else 0
        cycles.append(dict(step='common primary comparison',metrics=rec,choice=ix,order='base then assembled then bare',
                layouts=[dict(sides=d['sides'],area=d['area'],machines=[u['candidate']for u in g])for g,d,_ in plans]))
    else:ix=0
    correction=plans[ix-1][:2]if ix else([],None)
    models,deck=correction
    missing=set(o['candidate']for o in items)-set(o['candidate']for o in models)
    if missing:
        commit(q/'optional_terrace.json',dict(models=items,deck=orig,reason='primary depth regression, excluded from main assembly and counts'))
        for key in sorted(missing):decline(denied,key,'primary regression after narrowing terrace')
    out=dict(models=models,deck=deck,denied=denied,comparison=source['comparison'],repairs=cycles,first_pass=digest(q/'heating.json'))
    commit(q/'recovered.json',out)
    print(now(),k,len(items),'->',len(models),'cycles',len(cycles),'choice',ix,'cost',np.round(cycles[-1]['metrics']['cost'],4)if ix else '-')
if __name__=='__main__':
    for k in (sys.argv[1:]or readlist()):
        if result(DATA/k)['machines']:attempt(k)
