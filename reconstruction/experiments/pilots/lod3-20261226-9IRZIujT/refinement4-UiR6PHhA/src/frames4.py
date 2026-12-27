"""Aperture and balcony generator, using actual anchor planes from the delivered LoD2.2 walls."""
from facets4 import *
def shutter(a,p,q,H,n):
    x=unit(q-p);w=length(q-p)
    for d in (.04,w-.04):a.box('guide','steel',p+Z*H*.5+x*d+n*.048,x,Z,.08,H,.096)
    a.box('casing','metal',(p+q)*.5+Z*(H-.095)+n*.093,x,Z,w,.19,.186)
    a.box('door_leaf','steel',(p+q)*.5+Z*(H-.19)*.5+n*.031,x,Z,w-.14,H-.19,.058)
    for y in np.linspace(.055,H-.22,max(2,round(H/.175))):
        a.box('slat','dark',(p+q)*.5+y*Z+n*.063,x,Z,w-.15,.01,.006,True)
def guard(a,p,q,H,n):
    # Projecting protective railing for a recessed bay. No invented balcony floor or room.
    u=unit(q-p);w=length(q-p);h=min(1.02,H*.54)
    if h<.4:return
    p=p+Z*.045;q=q+Z*.045
    for y in (.023,h):
        a.beam('guardrail','steel',p+n*.261+y*Z,q+n*.261+y*Z,.046)
        for z in (p,q):a.beam('bracket','steel',z+y*Z,z+n*.26+y*Z,.039)
    for y in np.linspace(.04,w-.04,max(2,int(w/.165))):
        start=p+u*y+n*.261
        a.beam('baluster','steel',start,start+h*Z,.022)
    a.evidence['rail_model']='inferred exterior guard only'
def group_model(face,rect,desc,o,name):
    try:p,q,H,n,bind=face.host(rect,desc['quality']=='pattern_completion')
    except ValueError as e:
        from refit4 import adjust
        (p,q,H,n,bind),desc=adjust(face,rect,desc,str(e))
    w=length(q-p)
    need(min(w,H)>.315 and max(w,H)<11.5,'aperture size')
    need(.14<w/H<8,'disproportionate opening')
    k=o['kind']
    if k in ('garage','shutter'):
        need(1.75<w<9 and 1.4<H<5.6,'shutter dimensions')
        typ='shutter'
    elif k=='door':
        need(.60<w<4.7 and 1.15<H<4.85 and H/w>.55,'door dimensions')
        typ='door'
    elif k=='balcony':
        need(w>.78 and H>.58 and desc.get('matched',0)>=3,'balcony requires repeated evidence')
        typ='guarded_bay'
    else:typ='window'
    count=max(1,min(int(o.get('panes',max(1,round(w/.91)))),14))
    if w/count>1.63 or w/count<.43:count=max(1,int(round(w/1.08)))
    if typ=='door':count=max(1,round(w/.97))
    ev=dict(bind,phase='facade_refit',proposal=o,aperture=desc,width=w,height=H,panes=count,anchors=[p,q],recess='external frame only')
    a=Assembly(typ,ev)
    if typ=='shutter':shutter(a,p,q,H,n)
    else:
        window(a,p,q,H,n,count,typ=='door')
        if typ=='guarded_bay':guard(a,p,q,H,n)
    score=84+(.20*o['confidence'])+min(7,desc['contrast']*.052)+5*float(bind['visible'])+min(5,desc.get('matched',0)*.43)
    if desc['quality']=='pattern_completion':score-=11
    return to_object(a,desc['quality'],name,score)
def rect_xywh(o):
    x,y,w,h=o['evidence']['rect'];return np.array([x,y,x+w,y+h],float)
def duplicate(o,b):
    if o['evidence']['side']!=b['evidence']['side']:return False
    a=rect_xywh(o);other=rect_xywh(b)
    overlap=np.minimum(a[2:],other[2:])-np.maximum(a[:2],other[:2])
    return bool(np.all(overlap>-.6))
def compose(q,h,denied,complete=True,visual=False):
    data=q/'openings.json'
    if not data.exists()and not complete:return []
    source=load(data)
    need(digest(q/'fronts.json')==source['source'],'front receipt')
    orig=load(q/'fit3.json')['objects'];options=[]
    # V3 suggestions must also pass the actual visible-host check.
    old=[o for o in orig if o['kind']in ('door','window')]
    for side in range(4):
        groups=[(j,t)for j,t in enumerate(source['groups'])if t.get('side')==side]
        siblings=[o for o in old if o['evidence']['side']==side]
        if not groups and not siblings:continue
        face=Wall(q,side,h)
        for j,t in groups:
            id='face%d_%d'%(side,j)
            try:
                rects=face.group(t);need(rects,'no trustworthy frame edges')
            except ValueError as e:decline(denied,id,e);continue
            for ix,(rect,desc) in enumerate(rects):
                name=id+'_'+str(ix)
                try:options.append(group_model(face,rect,desc,t,name))
                except ValueError as e:decline(denied,name,e)
        for s in siblings:
            name='old'+s['id'];t=s['evidence']['proposal']
            rect=list(map(int,rect_xywh(s)))
            try:
                a=group_model(face,rect,dict(quality='primary_aperture',contrast=0.),t,name)
                a['priority']-=6;options.append(a)
            except ValueError as e:decline(denied,name,e)
        if visual:cv2.imwrite(str(q/('before_face%d.jpg'%side)),face.photo)
    out=[]
    for o in sorted(options,key=lambda p:-p['priority']):
        if any(duplicate(o,other)for other in out):decline(denied,o['candidate'],'same opening');continue
        out.append(o)
    if visual:
        for i in range(4):
            t=[o for o in out if o['evidence']['side']==i]
            if not t:continue
            mat=cv2.imread(str(q/('side%d.png'%i)))
            for o in t:
                xy=rect_xywh(o).round().astype(int)
                cv2.rectangle(mat,tuple(xy[:2]),tuple(xy[2:]),(235,190,33)if o['kind']=='guarded_bay'else (46,231,125),2)
            cv2.imwrite(str(q/('after_face%d.jpg'%i)),mat)
    return out
def inspect(keys):
    for k in keys:
        q=DATA/k;denied=[]
        if not(q/'openings.json').exists():continue
        fitted=compose(q,base(k),denied,visual=True)
        print(k,len(fitted),Counter(o['kind'] for o in fitted),Counter(j['reason']for j in denied).most_common(5))
        stats={}
        for o in fitted:
            e=o['evidence'];v=e['aperture']
            if 'period_m'in v:stats[str(e['side'])+'_'+str(e['proposal']['box'][0])]=(float(round(v['period_m'],2)),v['slots'],v['matched'],e['proposal']['rows'])
        if stats:print('  [period, slots, matched, initial]',stats)
if __name__=='__main__':inspect(sys.argv[1:])
