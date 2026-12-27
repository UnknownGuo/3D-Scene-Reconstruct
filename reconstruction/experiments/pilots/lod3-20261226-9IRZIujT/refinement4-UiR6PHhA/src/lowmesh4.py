"""Physical fitting of small roof assemblies. No use of development comparisons.
The optional derivative is rebuilt from the verified hardware release; the parent
host and every earlier object are compared unmodified before writing its own lock.
"""
from ownership4 import read_release,read_assembly,output,write
from registry4 import *
from physical4 import Surface,vertices,Z
from parts import Assembly
from rays4 import left,length,unit,corners
from glazed4 import skin
from partcheck4 import inspect
import itertools,copy,shutil,math
import numpy as np
import shapely as sh

class World:
    @staticmethod
    def world(poly):return np.asarray(poly)
def point(t,measure):
    U=np.asarray(t['U']);V=left(U)
    center=t['center']+U*measure['xy'][0]+V*measure['xy'][1]
    return center,U,V
def conform(ground,rectangle,name,material,thick,flat=None):
    # Conform the lower face to the *actual* upper triangle envelope.
    poly=sh.Polygon(rectangle)
    inflate=poly.buffer(.019,join_style=2)
    part=skin(ground,World,dict(polygon=np.array(inflate.exterior.coords)[:-1]))
    v=vertices(part);m=len(v)//2
    need(v.shape[0]==m*2 and np.allclose(v[:m,:2],v[m:,:2]),'unequal skin layers')
    h,_=ground.sample(v[:m])
    need(np.isfinite(h).all()and np.max(abs(h-v[:m,2]))<.0035,'uneven seat')
    if flat is None:v[m:,2]=v[:m,2]+thick
    else:
        need(flat>v[:m,2].max()+.006,'short curb')
        v[m:,2]=flat
    pos=(v.max(0)+v.min(0))*.5
    part.update(vertices=v-pos,pos=pos,size=np.ptp(v,0),name=name,mat=material,basis='prior')
    return part,float(np.max(abs(h-v[:m,2])))
def as_group(a,t,m,seq,receipt):
    support=inspect(dict(parts=a.parts,id='check',kind=a.kind))
    need(not support['bad'],'open surface')
    if 'excluded'not in support:need(support['touch']['islands']==1,'separate parts')
    ev=a.evidence
    ev.update(frame_ids=m['frame_ids'],measurement=m,hints=t['hints'],source='inferred',type_source='inferred',
        survey_entry=t['seq'],rectified_primary=t['sha'],observation_manifest=receipt,quality='primary_views_and_host',
        material_basis='illustrative prior',independent_accuracy=False,penetration='no opening in original surface')
    return dict(id='R%04d'%seq,kind=a.kind,parts=a.parts,contacts=[],candidate='attachment'+str(seq),
        active=True,evidence=ev,choice=dict(selected='auxiliary'),priority=0,state='attachment_candidate',
        primary=dict(views=len(m['frame_ids'])),source='inferred')
def ridge(t,m,g):
    seg=t['segment'];a=np.array(seg['a']);b=np.array(seg['b']);u=np.array(t['U']);n=left(u)
    L=seg['length'];width=.25
    pts=np.linspace(.08,L-.08,1+int((L-.16)/.04))
    stations=a+np.outer(pts/L,b-a)
    good=np.ones(len(stations),bool)
    for v in np.linspace(-width*.55,width*.55,7):
        z,_=g.sample(stations[:,:2]+v*n)
        good &= np.isfinite(z)&(abs(z-stations[:,2]+abs(v)*seg['slopes'][int(v>0)])<.0024)
    runs=np.where(np.diff(np.r_[0,good.astype(int),0])!=0)[0].reshape(-1,2)
    need(len(runs)>0,'no seat')
    lo,hi=max(runs,key=lambda x:x[1]-x[0]);A=stations[lo];B=stations[hi-1]
    span=length((B-A)[:2]);need(span>max(2.,.7*L),'ridge too fragmented')
    rect=corners(((A+B)*.5)[:2],u,span,width)
    skirt,gap=conform(g,rect,'folded_apron','metal',.016)
    a=Assembly('ridge_cover',dict(width_prior=width,length=span,seat_error=gap,segment=seg,attachment='conformal folded cover and raised crown; width and section inferred'))
    a.parts.append(skirt)
    a.rod('rolled_crown','steel',A+Z*.028,B+Z*.028,.021,True)
    return a
def light(t,m,g):
    c,u,v=point(t,m);r=np.radians(m['angle']);U=u*np.cos(r)+v*np.sin(r)
    z,n=g.one(c);C=np.r_[c,z];need(n[2]>.68,'too steep for light')
    X=unit(np.r_[U,-(U@n[:2])/n[2]])
    Y=unit(np.cross(n,X))
    w,h=np.array(m['dimensions'])/[length(X[:2]),length(Y[:2])]
    need(.32<min(w,h)and max(w,h)<2.69,'light dimensions')
    corners0=np.stack([C+X*i*(w+.043)+Y*j*(h+.043)for i in (-.5,.5)for j in(-.5,.5)])
    samples=np.vstack([(1-s)*C+s*p for p in corners0 for s in (.25,.5,.8,1.)])
    surface,_=g.sample(samples);gap=float(np.max(abs(surface-samples[:,2])))
    need(np.isfinite(surface).all() and gap<.0025,'light crosses another roof plane')
    a=Assembly('rooflight',dict(width=w,height=h,seat_error=gap,normal=n,attachment='sealed surface frame; glazing function inferred, no internal room or opening'))
    rail=min(.049,w*.105,h*.105)
    a.box('flashing','metal',C+n*.008,X,Y,w+.04,h+.04,.016,True)
    for i in (-1.,1.):
        a.box('jamb','aluminium',C+X*i*(w-rail)*.5+n*.049,X,Y,rail,h,.067)
        a.box('cross_rail','aluminium',C+Y*i*(h-rail)*.5+n*.049,X,Y,w-2*rail,rail,.067)
    a.box('seal','dark',C+n*.032,X,Y,w-2*rail+.001,h-2*rail+.001,.033,True)
    a.box('panel','glass',C+n*.058,X,Y,w-2.2*rail,h-2.2*rail,.02)
    return a
def hood(t,m,g):
    c,u,v=point(t,m);U=np.r_[u,0.];V=np.r_[v,0.]
    size=float(m['diameter']*.58+m['pitch_diameter']*.42)
    need(.14<size<.558,'unresolved size')
    w=size*1.03;L=size
    base_rect=corners(c,u,w*1.13,L*1.13)
    trim,gap=conform(g,base_rect,'apron','metal',.012)
    apron=vertices(trim);bottom=apron[:len(apron)//2]
    variation=np.ptp(bottom[:,2]);need(variation<.268,'uneven vent bearing')
    cap_z=float(bottom[:,2].max()+m.get('seat_rise',max(.115,min(.26,m['height']))))
    curb_z=cap_z-.065
    post,gap2=conform(g,corners(c,u,w*.72,L*.72),'collar','steel',.018,flat=curb_z)
    a=Assembly('low_hood',dict(plan_size=[w,L],upstand_prior=cap_z-bottom[:,2].max(),
        seat_error=max(gap,gap2),attachment='sloped flashing, collar and cap; aperture function and clearances inferred'))
    a.parts.extend([trim,post])
    # Small overlapping interfaces close the gaps even at 32-bit Blender precision.
    C=np.r_[c,curb_z]
    a.box('vent_slot','dark',C+Z*.021,U,V,w*.691,L*.691,.044,True)
    a.box('hood','metal',C+Z*.053,U,V,w,L,.024)
    for i in (-1,1):
        a.box('lip','steel',C+Z*.037+i*U*(w-.012)*.5,U,V,.012,L,.022,True)
    return a
def fit(t,m,g):
    if m['role']=='high_cap':
        from refineheight4 import upright
        a=upright(t,m,g,conform)
    else:a={'ridge':ridge,'light':light,'hood':hood}[m['role']](t,m,g)
    pts=np.vstack([vertices(p) for p in a.parts])
    h,_=g.sample(pts)
    need(np.isfinite(h).all()and np.min(pts[:,2]-h)>-.004,'crosses edge or roof')
    a.evidence['minimum_vertex_clearance']=float(np.min(pts[:,2]-h))
    return a
def footprint(parts):return sh.convex_hull(sh.multipoints(np.vstack([vertices(p)[:,:2] for p in parts])))
def process(parent,label,check_height=False):
    src,lock=read_release(parent);stamp=load(src/'verified.json')
    need(stamp['lock']==digest(src/'locked.json') and stamp['unscored'],'requires verified hardware')
    out=output(label);need(out!=src and not(out/'locked.json').exists(),'release already exists')
    root=D/'extra'/parent;listing=load(root/'index.json');obs=load(root/'detections.json')
    need(listing['source']==stamp['lock'] and obs['source']==digest(root/'index.json')and set(lock['keys'])==set(obs['rows'])==set(listing['rows']),'survey source')
    if check_height:
        from refineheight4 import proposals as validate_heights
        height=load(root/'heights.json');need(height['original']==digest(root/'detections.json'),'stale supplemental decisions')
    out.mkdir(exist_ok=True);shutil.copyfile(src/'ownership.json',out/'ownership.json')
    result=copy.deepcopy(lock);cnt=Counter();reasons=Counter();stats=Counter();accepted={};rejected={};net=0
    occupied=defaultdict(list)
    for site in {k.split('/')[0]for k in lock['keys']}:
        source=load(R/(site+'_hosts.json'))
        occupied[site]=[(k,sh.from_geojson(i['roof']))for k,i in source.items()]
    for num,(k,ref) in enumerate(lock['keys'].items()):
        site=k.split('/')[0];dest=out/k;dest.mkdir(parents=True,exist_ok=True)
        model,h,active=read_assembly(src,lock,k);folder=root/k
        need(listing['rows'][k]==digest(folder/'observations.json'),'moved observations')
        rec=load(folder/'observations.json')
        need(rec['record']==ref['assembly']and rec['key']==k and len(rec['items'])==len(obs['rows'][k]),'assembly changed')
        others=[(key,roof)for key,roof in occupied[site] if key!=k]
        oldparts=[(o['id'],footprint(o['parts']))for o in active]
        g=Surface(h);extra=[];drop=[];proposals=[]
        for item,test in zip(rec['items'],obs['rows'][k]):
            need(item['seq']==test['seq'],'row mismatch')
            for found in test['accepted']:
                proposals.append((item,found))
        if check_height:
            proposals,drop=validate_heights(root,folder,k,obs['rows'][k],rec,height)
            reasons.update(v['reason']for v in drop)
        # A directly localized small item takes precedence over optional continuous trim.
        proposals.sort(key=lambda p:({'high_cap':-1,'hood':0,'light':1,'ridge':2}[p[1]['role']],-len(p[1]['frame_ids'])))
        for item,m in proposals:
            listing_frames=item.get('frames',rec['frames'])
            need([listing_frames[i]['i']for i in m['positions']]==m['frame_ids']and len(set(m['frame_ids']))>=2,'photo references')
            need(item['sha']==digest(folder/item['file']),'altered crop')
            try:
                a=fit(item,m,g);poly=footprint(a.parts)
                need(poly.area>.015,'tiny assembly')
                for uid,shape in oldparts:
                    if poly.distance(shape)<.041:raise ValueError('existing or selected part in footprint')
                for key,shape in others:
                    if poly.intersects(shape)and poly.intersection(shape).area>.01*poly.area:raise ValueError('ambiguous building assignment')
                o=as_group(a,item,m,len(extra)+1,listing['rows'][k])
            except ValueError as e:
                drop.append(dict(seq=item['seq'],measurement=m,reason=str(e)));reasons[str(e)]+=1
                continue
            oldparts.append((o['id'],poly));extra.append(o)
        if drop:rejected[k]=drop
        if extra:
            if not active:net+=1
            new=sum(len(o['parts'])for o in extra)
            stats.update(dict(parts=new,groups=len(extra),changed=1))
            cnt.update(o['kind']for o in extra)
            accepted[k]=[dict(id=o['id'],kind=o['kind'],parts=len(o['parts']),frames=o['evidence']['frame_ids'])for o in extra]
            model['small_roof']=dict(parent=ref['assembly'],group_count=len(extra),parts=new,used_in_evaluation=False)
            model['parts']+=new;model['objects'].extend(extra);model['group_count']+=len(extra);model['status']='candidate'
            model['kinds']=Counter(o['kind']for o in model['objects']if o['active'])
            model['quality']=dict(Counter(model['quality'])+Counter(primary_views_and_host=len(extra)))
            write(dest/'assembly.json',model)
            print(now(),k,len(active),'+',Counter(o['kind']for o in extra),flush=True)
        else:shutil.copyfile(src/k/'assembly.json',dest/'assembly.json')
        shutil.copyfile(src/k/'geometry.npz',dest/'geometry.npz')
        need(digest(dest/'geometry.npz')==ref['geometry'],'original host changed')
        result['keys'][k].update(assembly=digest(dest/'assembly.json'),parts=model['parts'],active=model['group_count'],status=model['status'])
    stats['new_buildings']=net;stats['covered']=sum(bool(v['active'])for v in result['keys'].values())
    stats['total_groups']=sum(v['active']for v in result['keys'].values());stats['total_parts']=sum(v['parts']for v in result['keys'].values())
    stats['dropped']=sum(reasons.values())
    need(stats['groups']+stats['dropped']==sum(obs['retained'].values())+(height['stats'].get('matched',0)if check_height else 0),'missing proposals')
    write(out/'additions.json',dict(original=stamp['lock'],summary=stats,classes=cnt,rejected=rejected,accepted=accepted,
        heights=digest(root/'heights.json')if check_height else None,reasons=reasons,source=digest(root/'detections.json'),formal=False,scored=False))
    result.update(kinds=Counter(lock['kinds'])+cnt,status=Counter(v['status']for v in result['keys'].values()),
        hardware_parent=stamp['lock'],additions=digest(out/'additions.json'),attached_at=now(),source_label=parent,additional=stats,
        evaluation_policy='Auxiliary low profile assembly trial. No review or formal accuracy claims. Parent evaluation unchanged.')
    # Keep the parent receipts explicit. Nothing added is credited to the prior phase.
    result['hardware_summary']=result.pop('summary');result['hardware_ledger']=result.pop('fittings')
    write(out/'locked.json',result)
    print('ADDITIONS',stats,cnt,reasons,flush=True)
if __name__=='__main__':process(*sys.argv[1:3])
