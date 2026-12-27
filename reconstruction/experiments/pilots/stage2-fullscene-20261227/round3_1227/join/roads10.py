"""D5 lamps: infer a roadside target, not photometric direction or class truth.
In Blender 5.2.2 from round2: runpy.run_path(ABSOLUTE_PATH)['apply'](site).
No scene I/O. Only the fitted lamp mesh and lamp provenance can change.
"""
import json, math
from pathlib import Path
from functools import lru_cache
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / 'round2'


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def unit(a):
    return a / np.linalg.norm(a)


def inspect_lamp(v, foot, scale):
    # Bands referenced to actual top: the fitted shaft alone has variable length.
    down = (v[:, 2].max()-v[:, 2])/scale
    xy = v[:, :2]-foot[:2]
    rim = xy[(down > .29) & (down < .39)]
    require(len(rim) >= 15, 'unknown lantern rim')
    # Midpoint of opposing support extrema, *not* vertex-density-weighted.
    center = (rim.max(0)+rim.min(0))*.5
    bar = xy[(down > 1.13) & (down < 1.26)] - center
    tips = bar[np.linalg.norm(bar, axis=1) > .315*scale]
    require(len(tips) >= 4, 'unidentified crossbar')
    d = np.linalg.eigh(tips.T@tips)[1][:,-1]
    bounds = tips@d
    require(bounds.min() < -.33*scale and bounds.max() > .33*scale, 'not bilateral')
    return dict(eccentricity=center, bar=d, span=float(np.ptp(bounds)),
                rim_span=np.ptp(rim,axis=0), native_aim=None)


@lru_cache(None)
def stencil(wide=False):
    # Distance normal to street and longitudinal offset. Half-metre D5 cells.
    a = np.deg2rad(np.arange(0.,360.,5.))
    n = np.column_stack((np.cos(a),np.sin(a)))
    t = np.column_stack((-n[:,1],n[:,0]))
    d = np.arange(-15.75,36.,.5) if wide else np.arange(-10.75,23.,.5)
    y = np.arange(-30.,31.) if wide else np.arange(-17.,18.)
    p = n[:,None,None,:]*d[None,:,None,None] + t[:,None,None,:]*y[None,None,:,None]
    return n,t,d,y,p*2


def corridors(road, origin, xy):
    narrow=_strips(road,origin,xy,False)
    # Wide boulevard requires both shoulders over 60 m; never interpret a
    # large asphalt blob without longitudinal support as a wide road.
    if narrow: return narrow
    return _strips(road,origin,xy,True)


def _strips(road,origin,xy,wide):
    n,t,d,y,p = stencil(wide)
    mid_y=len(y)//2
    ix = np.floor(p[...,0]+(xy[0]-origin[0])*2).astype(np.int32)
    iy = np.floor(p[...,1]+(xy[1]-origin[1])*2).astype(np.int32)
    ok = (ix>=0)&(iy>=0)&(ix<road.shape[1])&(iy<road.shape[0])
    strips = np.zeros_like(ok); strips[ok] = road[iy[ok],ix[ok]]
    profile = strips.mean(2)
    band = profile >= .62
    ai,lo = np.where(band & ~np.roll(band,1,axis=1))
    cand = []
    for a,i in zip(ai,lo):
        j = i
        while j < len(d) and band[a,j]:
            j+=1
        if i<5 or j+5>len(d): continue  # both shoulders must be observable
        near,far = d[i]-.25,d[j-1]+.25
        w = far-near
        mid = (near+far)/2
        if not (1.0<=mid and near<=6): continue
        if wide:
            if not (18<w<=28 and abs(near)<=5.): continue
        elif not (2.5<=w<=18 and mid<=11): continue
        core = strips[a,i:j].mean(0)
        coverage = core.mean()
        ends = min(core[:8].mean(),core[-8:].mean())
        flanks = [profile[a,i-5:i].mean(),profile[a,j:j+5].mean()]
        contrast = coverage-np.mean(flanks)
        if min(ok[a,i-5:i].mean(),ok[a,j:j+5].mean())<.78: continue
        if coverage<.76 or ends<.55 or contrast<.24 or coverage-max(flanks)<.115: continue
        if np.mean(core[mid_y-3:mid_y+4])<.69: continue
        if wide and (coverage<.84 or ends<.68 or contrast<.30): continue
        # Aim near the centre of the nearer carriageway, not over the far shoulder.
        dist = min(mid,max(2., near+min(.5*w,4.5)))
        target = int(np.argmin(abs(d-dist)))
        local = strips[a,target-1:target+2,mid_y-2:mid_y+3].mean()
        if local<.73: continue
        score = (.33*coverage+.19*ends+.25*contrast+.13*local+.10*min(w/6,1)
                 -.022*abs(near)-.013*dist)
        cand.append(dict(normal=n[a],tangent=t[a],width=w,distance=dist,near=near,
                         coverage=coverage,ends=ends,contrast=contrast,score=score,run_m=2*mid_y))
    return sorted(cand,key=lambda u:-u['score'])


def choose(candidates, cars):
    if not candidates:
        return None, 'no_corridor'
    b=candidates[0]
    if any(u['score']>=b['score']-.065 and u['normal']@b['normal']<.7 for u in candidates):
        return None, 'competing_corridors'
    normal=cars@b['normal']-b['distance']
    along=cars@b['tangent']
    row=(np.abs(normal)<2.4)&(np.abs(along)<15.)
    if row.sum()>=3 or np.any(normal**2+along**2 < 1.65**2):
        return None, 'parking_or_occupied'
    return b, 'corridor'


def aim(v, foot, scale, measured, n, bar_direction=None):
    """Offset a centred lantern toward a *modelled* target, not just spin it.
    Keep upper geometry rigid; distribute yaw and offset in the bare shaft.
    Leave D5 seat, lower mould, all z values, faces and object transforms alone.
    """
    x = measured['bar']
    b = n if bar_direction is None else bar_direction
    angle = math.atan2(x[0]*b[1]-x[1]*b[0],x@b)
    angle = (angle+math.pi/2)%math.pi-math.pi/2  # symmetric: minimum twist
    # Fitted shafts stretch the template band [1, 2.35]. A short smooth-step
    # applied only at the top folds some long skinny triangles. Use a constant
    # shear gradient across the fitted band, with unchanged end pieces.
    end = v[:,2].max()-1.52*scale
    start = foot[2]+1.05*scale
    blend = np.clip((v[:,2]-start)/(end-start),0.,1.)
    shift = min(.38*scale,.18*(end-start))  # inferred, not measured
    c=np.cos(blend*angle); s=np.sin(blend*angle)
    x,y=(v[:,:2]-foot[:2]).T
    w=v.copy(); mask=blend>0
    w[mask,:2]=(foot[:2]+np.c_[c*x-s*y,s*x+c*y]+(shift*blend[:,None])*n)[mask]
    return w,math.degrees(angle),float(shift)


def class_evidence(x):
    """D5 supports are distinct modelling views. Never reclassify by context."""
    supports=x['evidence']['supports']
    names=[s['name'] for s in supports]
    require(len(set(names))==len(names) and set(names)==set(x['cameras']), 'camera vote drift')
    counts=[sum(s['k']==k for s in supports) for k in (0,1)]
    scores=[sum(s['score'] for s in supports if s['k']==k) for k in (0,1)]
    require(sum(counts)==len(names), 'unexpected class')
    mixed=bool(min(counts))
    frac=max(scores)/sum(scores)
    return dict(winner=('lamp','pole')[int(scores[1]>scores[0])], views=counts,
                scores=scores,mixed=mixed,score_fraction=frac,changed=False,
                review=mixed, weak=mixed and (frac<.60 or max(counts)==1))


class World:
    def __init__(self,site):
        import bpy
        self.scene=bpy.context.scene
        self.deps=bpy.context.evaluated_depsgraph_get()
        self.terrain=self.scene.objects['Terrain']
        matrix=np.array(self.terrain.matrix_world,dtype=np.float64)
        require(np.array_equal(matrix[:3,:3],np.eye(3)), 'rotated or scaled D5 terrain')
        self.translation=matrix[:3,3]
        d=ROOT/'ground_d'/'out'/site
        with np.load(d/'Terrain.npz') as f:
            h=json.loads(str(f['header']))
            require(h['site']==site and h['meta']['cell_size']==.5, 'D5 grid')
            self.code=h['materials'].index('asphalt')
            a=self.terrain.data.attributes['radio_class']
            self.mat=np.empty(len(a.data),'i4'); a.data.foreach_get('value',self.mat)
            require(np.array_equal(self.mat,f['mat']),'D5 material assignment drift')
            self.sources=h['evidence']
            self.ev=np.empty(len(a.data),'i4')
            self.terrain.data.attributes['geometric_source'].data.foreach_get('value',self.ev)
            require(np.array_equal(self.ev,f['evidence']),'D5 source labels drift')
            before=self.ev.copy();self.terrain.data.attributes['source_code'].data.foreach_get('value',self.ev)
            require(np.all((self.ev==before)|((before==0)&(self.ev==1))),'R3 provenance promoted')
        with np.load(d/'review.npz') as f:
            self.road=f['after']==self.code
            require(np.array_equal(h['meta']['bounds'],f['bounds']),'D5 bounds')
            self.origin=f['bounds'][:2]
        self.cars=np.array([tuple(o.matrix_world.translation)[:2] for o in self.scene.objects
                            if o.get('kind')=='vehicle' and o.parent is None and
                            o.get('source_role')==1]).reshape(-1,2)
        self.top=float(self.terrain.bound_box[1][2])+20.

    def ground(self, xy):
        hit,p,n,i=self.terrain.ray_cast((*(xy-self.translation[:2]),self.top),(0,0,-1),depsgraph=self.deps)
        if not hit or i<0: return dict(asphalt=False,face=None)
        return dict(asphalt=bool(self.mat[i]==self.code),face=i,ground_source=self.sources[self.ev[i]],xyz=(np.array(p)+self.translation).tolist(),nz=float(n.z))

    def blocker(self,start,end,ignore):
        # Ray begins just outside the inferred lantern rim, stops above the road.
        d=end-start
        hit,p,n,i,o,_=self.scene.ray_cast(self.deps,start,unit(d),distance=float(np.linalg.norm(d)))
        if not hit: return None
        return o.name if o.name!=ignore else 'self_intercept'


def angle(a,b):
    return math.degrees(math.acos(float(np.clip(unit(a)@unit(b),-1.,1.))))


def plain(x):
    return json.loads(json.dumps(x,allow_nan=False,default=lambda v:v.tolist()))


def local_vertices(mesh):
    a=np.empty((len(mesh.vertices),3),dtype='f4')
    mesh.vertices.foreach_get('co',a.ravel())
    return a


def direction_prior(e):
    # The old axis can just be the first camera's perpendicular. Independently
    # recover multiview top-shift to veto strong contradictions, not as truth.
    N=np.array([s['perp'] for s in e['supports']])
    t=np.array([s['top_shift'] for s in e['supports']])
    u,_,rank,sv=np.linalg.lstsq(N,t,rcond=.12)
    r=float(np.sqrt(np.mean((N@u-t)**2))); length=float(np.linalg.norm(u))
    ratio=float(sv[-1]/sv[0])
    strong=(e['direction_constrained'] and len(t)>=4 and rank==2 and ratio>.25
            and r<.20 and length>max(.30,2*r))
    return dict(vector=u,rms_m=r,length_m=length,sv_ratio=ratio,strong=bool(strong),
                upstream_constrained=e['direction_constrained'],upstream_axis=e['axis'])


def rays(world, xy, c, source, name):
    # Separate D5 mesh recheck, independent of the 0.5 m review grid.
    n,t=c['normal'],c['tangent']
    lateral=min(c['width']*.18,1.0)
    result=[]
    for u,v in ((0,0),(0,1.25),(0,-1.25),(lateral,0),(-lateral,0)):
        point=xy+(c['distance']+u)*n+v*t
        sample=world.ground(point)
        obstacle=None
        good=sample['asphalt'] and sample['nz']>.90 and sample['ground_source'] in ('observed','inferred')
        if good:
            end=np.array(sample['xyz'])+[0.,0.,.07]
            good=source[2]>end[2]+1.
            if good: obstacle=world.blocker(source,end,name)
        result.append(dict(sample,obstacle=obstacle,clear=bool(good and not obstacle)))
    return result


def physical_intersections(objects, targets):
    """Test the edited assembly, including existing crowns and nearby poles.
    Terrain is the original, intentionally touching support and is ray-tested.
    """
    from mathutils.bvhtree import BVHTree
    boxes=[]; visible=[]; trees={}
    for o in objects:
        if o.type!='MESH' or o.get('kind')=='terrain': continue
        m=np.array(o.matrix_world,dtype=float)
        b=np.array(o.bound_box)@m[:3,:3].T+m[:3,3]
        visible.append(o); boxes.append([b.min(0),b.max(0)])
    bounds=np.array(boxes)
    def surface(ob):
        if ob.name not in trees:
            m=np.array(ob.matrix_world,dtype=float)
            v=local_vertices(ob.data)@m[:3,:3].T+m[:3,3]
            tri=ob.data.loop_triangles
            f=np.empty((len(tri),3),'i4');tri.foreach_get('vertices',f.ravel())
            trees[ob.name]=BVHTree.FromPolygons(v.tolist(),f.tolist(),all_triangles=True)
        return trees[ob.name]
    contacts={}
    for j,o in enumerate(visible):
        if o.name not in targets:continue
        low,high=bounds[j]
        near=np.flatnonzero(((bounds[:,0]<=high)&(bounds[:,1]>=low)).all(1))
        contacts[o.name]=[visible[i].name for i in near if i!=j and surface(o).overlap(surface(visible[i]))]
    require(set(contacts)==targets,'activate the D5 primary view layer')
    return contacts


def plan(world, x, ob):
    e=x['evidence']; kind=x['kind']; foot=np.array(x['feet_xyz'][0])
    cls=class_evidence(x)
    prior=direction_prior(e)
    row=dict(id=x['id'],kind=kind,classification=cls,prior=prior,
             foot_world=foot,source_sha=e['mesh_sha'],changed=False,
             before=None,after=None,yaw_delta_deg=0.,offset_m=0.,rays=[])
    def skip(reason):
        row.update(reason=reason,after=row['before'])
        return plain(row),None
    if kind=='pole': return skip('pole_not_target')
    tr=np.array(ob.matrix_basis,dtype=np.float64)[:3,3]
    local=local_vertices(ob.data); v=local+tr
    scale=e['fit']['scale']
    m=inspect_lamp(v,foot,scale)
    # The original camera axis is *not* a signed emitting direction.
    m['direction_source']='unknown'
    m['axis_abs_agreement']=abs(float(m['bar']@np.asarray(e['axis'])))
    row['before']=m
    require(m['axis_abs_agreement']>.999 and np.linalg.norm(m['eccentricity'])<.006,
            'D5 mould or starting pose drift: '+ob.name)
    xy=foot[:2]; cand=corridors(world.road,world.origin,xy)
    c,reason=choose(cand,world.cars-xy)
    row['road']=cand[0] if cand else None
    row['runner_up']=next((b for b in cand if b['normal']@cand[0]['normal']<.70),None)
    if c is None: return skip(reason)
    n=c['normal']
    # The two symmetric tips are below the cage. Keep them *transverse* to
    # the new offset to avoid shadowing the road-side descent with a tip.
    tangent=c['tangent']
    row['old_bar_error_deg']=min(angle(m['bar'],tangent),angle(-m['bar'],tangent))
    # Consult the independently fitted vector when the prior is reliable.
    row['prior_error_deg']=angle(np.asarray(prior['vector'] if prior['strong'] else e['axis']),n)
    if cls['winner']!=kind or cls['weak']: return skip('class_ambiguous')
    if prior['strong'] and row['prior_error_deg']>70: return skip('multi_view_conflict')
    w,turn,shift=aim(v,foot,scale,m,n,tangent)
    new=(w-tr).astype('f4'); w=new+tr
    after=inspect_lamp(w,foot,scale)
    after.update(direction_source='inferred', error_deg=angle(after['eccentricity'],n),
                 bar_error_deg=min(angle(after['bar'],tangent),angle(-after['bar'],tangent)))
    require(after['error_deg']<2. and after['bar_error_deg']<.1, 'bad orientation')
    require(np.array_equal(new[:,2],local[:,2]) and
            np.array_equal(new[v[:,2]<foot[2]+scale],local[v[:,2]<foot[2]+scale]),'base drift')
    source=np.r_[xy+after['eccentricity']+.21*scale*n,w[:,2].max()-.54*scale]
    row['test_origin']=source
    row['rays']=rays(world,xy,c,source,ob.name)
    if not row['rays'][0]['clear'] or sum(q['clear'] for q in row['rays'])<4:
        return skip('occluded' if any(q['obstacle'] for q in row['rays']) else 'terrain_not_confirmed')
    row.update(changed=True,reason='inferred_road_side',after=after,yaw_delta_deg=turn,
               offset_m=shift,model='inferred_offset_and_minimum_unsigned_bar_yaw')
    return plain(row),new


def apply(site):
    """Preflight the lamp roster and plan first. Do not save or close the scene."""
    import bpy
    require(isinstance(site,str) and Path(site).name==site and bpy.context.scene['site']==site,'roster')
    roster=json.loads((ROOT/'seat_v5'/site/'patch.json').read_text())
    rows=[x for x in roster['extras'] if x['kind'] in ('lamp','pole')]
    objects=bpy.context.scene.objects
    require(roster['site']==site and {o.name for o in objects if o.get('kind') in ('lamp','pole')}
            =={p+x['id'] for x in rows for p in ('','EV_')},'site/fixture roster mismatch')
    world=World(site)
    result=[]; pending=[]
    for x in rows:
        key=x['id'];o=objects[key];ev=objects['EV_'+key]
        require(o.data==ev.data and o.data.users==2 and o.matrix_basis==ev.matrix_basis and
                np.array_equal(np.array(o.matrix_basis)[:3,:3],np.eye(3)) and
                all(ob.parent is None and ob.get('entity_id')==key and ob.get('kind')==x['kind']
                    and ob.get('origin_sha')==x['evidence']['mesh_sha'] for ob in (o,ev)),'D5 drift: '+key)
        row,new=plan(world,x,o)
        if new is not None: pending.append((o,ev,new,row))
        result.append(row)
    # Some D5 shafts are less than 2 m apart. Validate *all* staged lamps
    # together, including the edited crossbars. Monotone rollback terminates.
    old={o.name:local_vertices(o.data) for o,_,_,_ in pending}
    def set_vertices(o,a):
        o.data.vertices.foreach_set('co',a.ravel()); o.data.update()
    try:
        for o,ev,new,row in pending: set_vertices(o,new)
        while pending:
            bpy.context.view_layer.update()
            world.deps=bpy.context.evaluated_depsgraph_get()
            contacts=physical_intersections(bpy.context.view_layer.objects,{item[0].name for item in pending})
            keep=[]; undo=[]
            for item in pending:
                o,ev,new,row=item
                road=row['road'].copy()
                for k in ('normal','tangent'): road[k]=np.array(road[k])
                rr=rays(world,np.array(row['foot_world'][:2]),road,np.array(row['test_origin']),o.name)
                row['rays']=plain(rr)
                row['staged_contacts']=contacts[o.name]
                if not contacts[o.name] and rr[0]['clear'] and sum(q['clear'] for q in rr)>=4:
                    keep.append(item)
                else:
                    undo.append(o)
                    row.update(changed=False,reason='physical_contact' if contacts[o.name] else 'post_edit_occluded',after=row['before'],
                               yaw_delta_deg=0.,offset_m=0.,model='rolled_back')
            if not undo: break
            for o in undo: set_vertices(o,old[o.name])
            pending=keep
            bpy.context.view_layer.update()
        for o,ev,new,row in pending:
            tag=json.dumps(row,separators=(',',':'),allow_nan=False)
            o['r3_lamp']=tag;ev['r3_lamp']=tag
    except Exception:
        for name,v in old.items():
            set_vertices(objects[name],v)
            for ob in (objects[name],objects['EV_'+name]):
                if 'r3_lamp' in ob: del ob['r3_lamp']
        bpy.context.view_layer.update()
        raise
    lamps=sum(x['kind']=='lamp' for x in rows)
    return dict(site=site,source='inferred',lamps=lamps,poles=len(rows)-lamps,
                changed=len(pending),unresolved=lamps-len(pending),records=result,
                vote_order=['lamp','pole'],classification_changes=0,
                caveat='Centred original lantern; offset proxy, not optical axis or illuminance.')