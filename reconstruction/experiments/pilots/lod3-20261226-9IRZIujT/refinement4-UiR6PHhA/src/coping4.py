"""Optional wall-top assembly, gated by agreement between repeated bands and vertical profiles.
Never repairs a missing roof by floating a cap over a gap. All web widths and plate thicknesses
are construction priors. The coping height and the band footprint are fitted to primary imagery.
"""
from coping_depth4 import *
from physical4 import Surface,Z,vertices
from lowmesh4 import conform,footprint
from checkextra4 import geometry
from parts import Assembly
from collections import Counter
import shapely as sh
import copy
def signed_profile(r,p,record):
    need('skip'not in p and 'skip'not in r,'no paired lines')
    angles=[record['views'][i]['i']for i in r['positions']]
    depth=[record['views'][i]['i']for i in p['frame_positions']]
    need(angles==r['primary']and len(set(angles))>=3 and r['dual']>=2 and r['quality']>=.235 and r['paired_fraction']>=.394,'weak crest contrast')
    need(r['baseline']>.37 and r['across']>.25,'little transverse parallax')
    need(len(set(depth))>=3 and len(set(angles)&set(depth))>=2 and p['coverage']>=.44,'depth support')
    need(.103<=p['top'] and p['delta']>=.117 and .0<=p['mad']<=.106 and abs(p['top']-r['rise'])<=.136,'height conflict')
    need(p['longest']>1.41 and abs(r['slope'])<.187,'short or oblique')
    need(.12<=r['width']<=.40 and r['rise']>=.123,'uncertain coping size')
    return angles,depth
def align(r,p,seg,g,others):
    a,u=np.array(seg['a']),np.array(seg['u']);v=left(u)
    yaw=r['slope'];axis=unit(u+v*yaw);side=left(axis)
    L=seg['length'];width=r['width']/np.sqrt(1+yaw*yaw)
    top=seg['z']+r['rise']*.63+p['top']*.37
    def ctr(x,shift):
        d=r['offset']+.5*r['width']+yaw*(x-.5*L)
        return a+x*u+v*(d+shift)
    viable=[]
    for start,end in p['spans']:
        if end-start<1.4:continue
        stations=np.linspace(start,end,1+int((end-start)/.045))
        for shift in (0.,.015,.03,.045):
            xy=np.array([ctr(x,shift)for x in stations]);q=xy[:,None,:]+np.outer(np.linspace(-.5,.5,7)*(width+.019),side)[None]
            base,ix=g.sample(q.reshape(-1,2));height=base.reshape(q.shape[:2])
            allow=np.isfinite(height).all(1)&(np.max(abs(height-seg['z']),axis=1)<.092)&(height.max(1)<top-.10)
            accept=[sh.intersects_xy(t,xy[:,0],xy[:,1])for t in others]
            if accept:allow&=~np.asarray(accept).any(0)
            for i,j in intervals(allow):
                lo,hi=stations[i]+.026,stations[j-1]-.026
                span=(hi-lo)*np.sqrt(1+yaw*yaw)
                if span<1.34:continue
                center=ctr((lo+hi)*.5,shift)
                viable.append((span-7.*shift,dict(start=lo,end=hi,shift=shift,center=center,axis=axis,width=width,length=span,top=top)))
    need(viable,'insufficient free seat')
    return max(viable,key=lambda x:x[0])[1]
def build_piece(g,m):
    width=m['width'];span=m['length'];xy=np.array(m['center']);u=np.array(m['axis']);v=left(u)
    U=np.r_[u,0.];V=np.r_[v,0.];top=float(m['top'])
    plate=min(.033,.15*width);body_w=width-min(.046,width*.29)
    pad=corners(xy,u,span-.038,body_w)
    wall,err=conform(g,pad,'upstand','concrete',.01,flat=top-plate+.001)
    wall['basis']='image_fit'
    lower=vertices(wall)[:len(wall['vertices'])//2,2]
    need(np.ptp(lower)<.14 and .091<top-max(lower) and top-min(lower)<1.64,'support uneven')
    C=np.r_[xy,top]
    a=Assembly('roof_upstand',dict(length=span,width=width,local_height=top-np.median(lower),cap_plate_prior=plate,
         seat_error=err,axis=U,center=C,clearance_min=top-max(lower),location=m,application='Raised edge with cap; precise use, finish and internal construction unknown.'))
    a.parts.append(wall)
    a.box('coping','metal',C-Z*plate*.5,U,V,span,width,plate)
    for f in (-1,1):
        a.box('drip_edge','steel',C+V*(width-.012)*.5*f-Z*(plate+.014),U,V,span-.006,.011,.031,True)
    return a
def fit_rail(seg,r,p,cur,g,obstacles,seq,sources):
    frames,depth=signed_profile(r,p,cur)
    need(p['sequence']==r['edge']==seg['seq'],'side identity')
    exclusion=[t.buffer(r['width']*.5+.049)for t in obstacles]
    plan=align(r,p,seg,g,exclusion)
    a=build_piece(g,plan)
    a.evidence.update(source='inferred',type_source='inferred',frame_ids=frames,depth_frames=depth,
        primary_brightness=r['paired_fraction'],depth_fraction=p['coverage'],mvs=p['top'],mvs_step=p['delta'],image_height=r['rise'],
        sequence=r['edge'],source_hashes=sources,measurement='upper band parallax and high points in local primary depth profiles',
        material_basis='prior',independent_accuracy=False)
    o=dict(id='P%04d'%seq,kind=a.kind,parts=a.parts,contacts=[],candidate='parapet'+str(r['edge']),active=True,evidence=a.evidence,
        priority=0,choice=dict(selected='coping'),state='perimeter_candidate',primary=dict(views=len(frames)),source='inferred')
    c=geometry(o,g);need(c['clearance_m']>-.0035,'intersecting')
    poly=footprint(o['parts']);need(all(poly.distance(e)>.041 for e in obstacles),'overlap with prior component')
    return o,poly
def extra_for(k,folder,sub,g,active,adjacent,book):
    name=book['fit'];d=folder/k
    info=load(d/'scan.json');reg=load(d/'strips.json');fitted=load(d/(name+'.json'))
    need(sub['measurements']==digest(d/(name+'.json'))and fitted['manifest']==digest(d/'strips.json')and reg['source']==digest(d/'scan.json'),'changed fit data')
    need(len(reg['records'])==len(fitted['rails'])==len(sub['profiles']),'unaccounted rails')
    selected=[];rejected=[]
    for row,p,cfg in sorted(zip(fitted['rails'],sub['profiles'],reg['records']),key=lambda r:-r[0].get('quality',0)):
        seg=info['rows'][cfg['seq']]
        need(cfg['seq']==p['sequence']and digest(d/cfg['file'])==cfg['sha'],'strip receipt')
        z=seg['z']
        obstacles=[footprint(o['parts'])for o in active+selected if max(np.amax(vertices(c)[:,2])for c in o['parts'])>z-.06]
        sources=dict(segment=reg['source'],strips=fitted['manifest'],fit=sub['measurements'],pixels=cfg['sha'],code=book['code'])
        try:
            o,poly=fit_rail(seg,row,p,reg,g,obstacles,len(selected)+1,sources)
            need(not any(poly.intersection(t).area>.01*poly.area for _,t in adjacent),'ambiguous roof')
        except ValueError as exc:rejected.append(dict(seq=cfg['seq'],reason=str(exc)));continue
        selected.append(o)
    return selected,rejected
def inspect(label):
    src,seal=read_release(label);grid=D/'perimeter'/label
    book=load(grid/'crowns.json');rep=Counter();fail=Counter();out={}
    hosts={s:{k:sh.from_geojson(r['roof'])for k,r in load(R/(s+'_hosts.json')).items()}for s in {k.split('/')[0]for k in seal['keys']}}
    for k,rec in book['rows'].items():
        m,g,active=read_assembly(src,seal,k);site=k.split('/')[0]
        others=[(n,poly)for n,poly in hosts[site].items()if n!=k]
        add,no=extra_for(k,grid,rec,Surface(g),active,others,book)
        fail.update(q['reason']for q in no)
        if add:
            rep.update(groups=len(add),buildings=1,net=int(not active))
            print('+'if not active else' ',k,len(add),[round(float(o['evidence']['length']),2)for o in add],flush=True)
        out[k]=dict(objs=add,excluded=no,base=seal['keys'][k]['assembly'])
    need(sum(fail.values())+rep['groups']==book['all'],'missing detected edges')
    write(grid/'proposals.json',dict(source=digest(src/'locked.json'),code=digest(Path(__file__)),input=digest(grid/'crowns.json'),
        rows=out,counts=rep,declined=fail))
    print('VERIFIED SEATS',rep,fail)
if __name__=='__main__':inspect(sys.argv[1])
