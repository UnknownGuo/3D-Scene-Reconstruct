"""Rigid surface-mounted closures with a mesh-matched return on a nonplanar facade.
Local X is the facade tangent, local Y is vertical, local Z points out of the building.
The liner follows every retained host triangle. The leaf, frame and glazing remain planar.
"""
from bay_fit4 import *
from coping4 import conform,geometry,footprint
from physical4 import Surface,vertices
from parts import Assembly
import copy,shapely as sh
X,Y,N=np.eye(3)
def local_surface(host,origin,matrix):
    wall=host['f'][:int(host['wall_count'])]
    return Surface(dict(v=(np.asarray(host['v'])-origin)@matrix,f=wall))
def admissible(a,fit):
    if 'deny'in fit:raise ValueError(fit['deny'])
    need(len(set(fit['frame_ids']))>=2 and fit['baseline']>.105,'pairs without parallax')
    need(fit['minimum']>.245 and fit['score']>1.34,'inconsistent edge strength')
    good=np.array(fit['depth_fraction'])[fit['positions']]
    need(np.median(good)>.49 and np.max(good)>.595,'inadequate depth coverage')
    service=a['kind']in ('garage','shutter')
    if service:need(a['confidence']>=72,'uncertain service bay')
    else:need(a['kind']=='window'and a['confidence']>=70,'uncertain opening')
    return service
def bounds(a,fit,surface,base,service):
    l,y,r,t=fit['bounds'];W=a['W'];H=a['H']
    left=(l-120)*W/160;right=(r-120)*W/160
    upper=(120-y)*H/160;lower=(120-t)*H/160
    foot0=lower
    if service:
        # Constrain the lower guide to the top of the observed wall base. Do not bridge a facade void.
        floor=base-a['origin'][2]
        need(abs(floor-lower)<.52,'floating sill')
        levels=np.arange(-.155,.2,.0125)+floor
        samples=np.stack(np.meshgrid(np.linspace(left,right,65),levels),-1)
        dz,_=surface.sample(samples.reshape(-1,2))
        hits=(np.abs(dz.reshape(len(levels),-1))<.56).all(1)
        possible=np.flatnonzero(hits)
        need(len(possible)>2,'base off wall')
        lower=max(levels[possible[0]]+.0075,floor+.009)
        need(lower-floor<.17 and abs(lower-foot0)<.55,'sill unsupported')
    w=right-left;h=upper-lower
    if service:need(1.83<w<8.1 and 1.51<h<4.7 and .72<w/h<3.5,'service bay proportions')
    else:need(.51<w<6.3 and .49<h<3.5 and .18<w/h<5.4,'window proportions')
    return dict(left=left,upper=upper,right=right,lower=lower,original_sill=foot0,
            floor_difference=lower+a['origin'][2]-base if service else None)
def match_support(g,b,service):
    l,u,r,d=[b[x]for x in ['left','upper','right','lower']]
    xy=np.array([[l,d],[r,d],[r,u],[l,u]])
    gran=np.stack(np.meshgrid(np.linspace(l,r,77),np.linspace(d,u,19)),-1).reshape(-1,2)
    z,idx=g.sample(gran)
    need(np.isfinite(z).all() and max(abs(z))<.60,'support crosses outline')
    need(g.n[idx,2].min()>.69,'folded corner in outline')
    liner,error=conform(g,xy,'shaped_liner','metal',.012)
    v=vertices(liner);n=len(v)//2
    z=v[:n,2];front=max(z)+.014
    need(np.max(abs(z))<.55,'behind other wall')
    thick=front-min(z)
    need(thick<(.43 if service else .29)and front<(.25 if service else .175),'excessive return')
    need(front>-.22 and thick<.29*(r-l),'deep cavity')
    v[n:,2]=front;center=.5*(v.min(0)+v.max(0))
    liner.update(vertices=v-center,pos=center,size=np.ptp(v,axis=0),basis='prior')
    return liner,front,error,thick
def planar(g,b,service):
    w=b['right']-b['left'];h=b['upper']-b['lower']
    liner,front,gap,t=match_support(g,b,service)
    center=np.r_[b['left']+.5*w,b['lower']+.5*h,front]
    a=Assembly('service_panel'if service else'framed_window',
        dict(width=w,height=h,front=float(front),seat_error=gap,max_return=float(t),bounds=b,
            penetration='surface only, no cut into original shell',frame_basis='measured exterior silhouette; backing and internal members inferred'))
    a.parts.append(liner)
    def box(name,mat,x,y,z,sx,sy,sz,prior=True):
        a.box(name,mat,center+np.r_[x,y,z],X,Y,sx,sy,sz,prior)
    rail=min(.075 if service else .058,.083*w,.083*h)
    for direction in (-1,1):
        box('guide'if service else 'jamb','aluminium',direction*(w-rail)/2,0,.034,rail,h,.07,False)
    if service:
        top=min(.17,.086*h)
        box('casing','metal',0,(h-top)/2,.065,w,top,.132)
        H=h-top
        box('leaf','steel',0,-.5*top,.018,w-2*rail+.004,H+.001,.038,False)
        count=int(np.clip(round(H/.43),3,12))
        for j in range(1,count):
            box('segment_seam','dark',0,h*-.5+j*H/count,.039,w-2*rail,.012,.006)
        box('bottom_seal','dark',0,(.037-h)*.5,.04,w-2*rail,.037,.011)
        a.evidence.update(rows_prior=count,usage='service closure; actual actuation and slat pattern not established')
    else:
        for direction in (-1,1):box('transom','aluminium',0,direction*(h-rail)/2,.034,w-2*rail+.002,rail,.07)
        count=max(1,min(9,round(w/1.04)));pw=(w-2*rail)/count
        box('back_seal','dark',0,0,.009,w-2*rail+.001,h-2*rail+.001,.020)
        for i in range(count):
            box('panel','glass',-w/2+rail+(i+.5)*pw,0,.028,pw-.008,h-2.1*rail,.021,False)
            if i:
                box('mullion','aluminium',-w/2+rail+i*pw,0,.044,.036,h-2*rail+.002,.056)
        a.evidence.update(columns_prior=count,usage='window candidate; partitions, glazing and frame material are priors')
    return a
def convert(obj,a,inverse=False):
    v=copy.deepcopy(obj);O=np.array(a['origin']);M=np.array(a['axes'])
    need(np.linalg.det(M)>.99999 and np.allclose(M.T@M,np.eye(3),atol=1.e-7),'invalid plane')
    for t in v['parts']:
        if inverse:
            t['pos']=(np.asarray(t['pos'])-O)@M
            t['rotation']=M.T@t['rotation']
        else:
            t['pos']=O+M@t['pos'];t['rotation']=M@t['rotation']
    return v
def assembly(host,a,d,base,seq,receipt):
    service=admissible(a,d)
    g=local_surface(host,np.array(a['origin']),np.array(a['axes']))
    b=bounds(a,d,g,base,service);model=planar(g,b,service)
    model.evidence.update(origin=a['origin'],axes=a['axes'],frame_ids=d['frame_ids'],source='inferred',type_source='inferred',candidate=a['tag'],
       crop_source=a['sha'],camera_manifest=receipt,side=a['side'],proposal=a['proposal'],edges=d['bounds'],minimum_score=d['minimum'],
       fit_baseline=d['baseline'],previous_decline=a['original'],independent_accuracy=False,material_basis='prior')
    o=dict(id='J%04d'%seq,kind=model.kind,parts=model.parts,contacts=[],candidate='liner_'+a['tag'],active=True,evidence=model.evidence,
        priority=0,choice=dict(selected='matched_return'),state='bay_candidate',primary=dict(views=len(d['frame_ids'])),source='inferred')
    geometry(o,g)
    return convert(o,a)
def interval_poly(o):
    pts=np.vstack([vertices(c)for c in o['parts']])
    return dict(lo=pts[:,2].min(),hi=pts[:,2].max(),foot=footprint(o['parts']))
def reject_pairs(obj,near,others):
    p=interval_poly(obj)
    for q in near:
        if q['lo']>p['hi']+.045 or p['lo']>q['hi']+.045:continue
        need(q['foot'].distance(p['foot'])>.045,'overlap with an existing part')
    for q in others:need(p['foot'].intersection(q).area<.01*p['foot'].area,'adjacent building collision')
    return p
def inspect(label):
    src,seal=read_release(label);perim=D/'perimeter'/label
    cap=load(perim/'proposals.json')
    need(cap['source']==digest(src/'locked.json'),'wrong cap version')
    dest=D/'bays'/label;reg=load(dest/'index.json');fits=load(dest/'edges.json')
    need(fits['index']==digest(dest/'index.json')and reg['source']==cap['source'],'misbound facade')
    hosts={s:{k:sh.from_geojson(r['roof']) for k,r in load(R/(s+'_hosts.json')).items()}for s in {k.split('/')[0]for k in seal['keys']}}
    tally=Counter();reasons=Counter();by={};classes=Counter()
    for k,sub in fits['rows'].items():
        folder=dest/k;record=load(folder/'coverage.json')
        need(record['parent']==seal['keys'][k]['assembly'] and sub['receipt']==reg['rows'][k]==digest(folder/'coverage.json'),'wrong shell')
        m,g,active=read_assembly(src,seal,k)
        ref=load(DATA/k/'source.json')
        need(digest(DATA/k/'source.json')==m['inputs']['source.json']and ref['role']=='modeling'and ref['binding']['modeling_only'],'upstream source')
        add=cap['rows'].get(k,{}).get('objs',[])
        near=[interval_poly(o)for o in active+add]
        masks=[poly for key,poly in hosts[k.split('/')[0]].items()if key!=k]
        placed=[];blocked=[]
        for uid,d in sorted(sub['items'].items(),key=lambda q:-q[1].get('score',0)):
            a=record['choices'][uid];need(a['sha']==digest(folder/a['file']),'lost rectification')
            try:
                o=assembly(g,a,d,ref['base'],len(placed)+1,sub['receipt'])
                p=reject_pairs(o,near,masks)
            except ValueError as e:
                reasons[str(e)]+=1;blocked.append(dict(uid=uid,reason=str(e)))
                if len(d.get('positions',[]))>=2:print('declined',k,uid,a['kind'],str(e),flush=True)
                continue
            near.append(p);placed.append(o)
            print('PASS',k,uid,o['kind'],len(o['parts']),[round(float(o['evidence'][p]),3)for p in ['width','height','max_return']],flush=True)
        classes.update(o['kind']for o in placed)
        by[k]=dict(parent=record['parent'],objs=placed,excluded=blocked)
        tally.update(buildings=int(bool(placed)),net=int(bool(placed)and not active and not add),groups=len(placed),parts=sum(len(v['parts'])for v in placed))
    need(sum(reasons.values())+tally['groups']==reg['counts']['candidates'],'facade accounting')
    write(dest/'proposals.json',dict(source=cap['source'],code=digest(Path(__file__)),coping=digest(perim/'proposals.json'),
        input=digest(dest/'edges.json'),rows=by,counts=tally,classes=classes,declined=reasons))
    print('MOUNTED',tally,classes,reasons)
if __name__=='__main__':inspect(sys.argv[1])
