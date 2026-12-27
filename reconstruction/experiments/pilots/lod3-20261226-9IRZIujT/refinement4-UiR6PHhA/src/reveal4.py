"""Reversible openings on planar exterior skins.
The wall of the LoD2.2 scene is never edited. A derived wall mesh is rebuilt only
on eligible upright coplanar regions. A physical frame fills every trimmed boundary.
"""
from physical4 import *
from bases4 import base
from pathlib import Path
from shapely.geometry.polygon import orient
import copy
def groups(objects):
    out=[]
    for o in objects:
        ev=o['evidence']
        if o['kind']not in ('window','door') or 'anchors'not in ev or ev.get('quality')=='pattern_completion':continue
        p,q=np.array(ev['anchors']);n=np.array(ev['plane_normal'])
        if ev['visible']<.64 or ev['inplane_fraction']<.984 or ev['plane_mad_m']>.002:continue
        u=unit(q-p)
        for group in out:
            if group['n']@n>.999999 and max(abs(group['n']@p-group['d']),abs(group['n']@q-group['d']))<.00165:break
        else:
            group=dict(n=n,d=n@p,u=u,objects=[]);out.append(group)
        group['objects'].append(o)
    return out
def triangulate_region(region,frame,sign):
    polys=sh.get_parts(sh.constrained_delaunay_triangles(region))
    need(len(polys)>0,'triangulation failed')
    triangles=sh.get_coordinates(polys)
    need(len(triangles)==4*len(polys),'nontriangular')
    T=triangles.reshape(-1,4,2)[:,:3,:].copy()
    dx=T[:,1]-T[:,0];dy=T[:,2]-T[:,0]
    area=(dx[:,0]*dy[:,1]-dy[:,0]*dx[:,1])*.5
    wrong=sign*area<0
    T[wrong]=T[wrong][:,[0,2,1]]
    keep=abs(area)>1.e-9
    need(abs(abs(area[keep]).sum()-region.area)<.0002,'lost planar surface')
    return T[keep]
def cut_planes(h,objects):
    switches=groups(objects)
    if not switches:return h,[],[]
    v=h['v'];f=h['f'];m=h['mat'];count=int(h['wall_count'])
    T=v[f[:count]];N=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);norm=length(N);normal=N/np.maximum(norm[:,None],1e-10)
    remove=np.zeros(count,bool);new=[];switch=[];dropped=[]
    for group in switches:
        n,u,d=group['n'],group['u'],group['d']
        alignment=normal@n
        match=(abs(alignment)>.999994)&(np.max(abs(T@n-d),1)<.0021)&(norm>1e-9)&(~remove)&(m[:count]==6)
        if not match.any():continue
        org=n*d
        idx=np.where(match)[0]
        tri=T[idx];uv=np.stack([tri@u,tri[:,:,2]],-1)
        polygons=sh.polygons(uv)
        mask=sh.area(polygons)>1.e-8
        if not mask.any():continue
        idx=idx[mask];polygons=polygons[mask]
        original=sh.union_all(polygons)
        if original.is_empty or not original.is_valid:continue
        if abs(original.area-sh.area(polygons).sum())>.002:continue
        sh.prepare(original)
        holes=[];adopted=[]
        for o in group['objects']:
            p,q=np.array(o['evidence']['anchors']);H=o['evidence']['height']
            # The 1.5 mm overlap belongs to the trim. It prevents cracks from finite precision.
            trim=.0015;ll=p@u+trim;rr=q@u-trim
            opening=sh.box(ll,p[2]+trim,rr,p[2]+H-trim)
            if not original.contains(opening.buffer(.012,join_style=2)):continue
            if any(opening.distance(other)<.018 for other in holes):continue
            holes.append(opening);adopted.append(o)
        if not holes:continue
        try:
            holes_union=sh.union_all(holes)
            # Only touch triangles actually crossed by an aperture, retaining untouched exterior edges.
            touched=sh.intersects(polygons,holes_union)
            source=sh.union_all(polygons[touched])
            region=source.difference(holes_union)
            need(abs(source.area-region.area-holes_union.area)<1.e-5,'clipped wall opening')
            need(region.is_valid,'invalid wall region')
            selected=idx[touched]
            sign=np.sign(np.sum(norm[selected]*alignment[selected]))
            need(sign!=0 and (alignment[selected]*sign>.99).all(),'opposed wall normals')
            output=triangulate_region(region,group,sign)
            target=output[:,:,0,None]*u+output[:,:,1,None]*Z+org
            # Check the area and the entire new boundary, including holes.
            values,ids=np.unique(target.reshape(-1,3),axis=0,return_inverse=True)
            tris=ids.reshape(-1,3)
            edges=np.sort(np.concatenate((tris[:,[0,1]],tris[:,[1,2]],tris[:,[0,2]])),axis=1)
            unique,cnt=np.unique(edges,axis=0,return_counts=True)
            need(cnt.max()<=2,'nonmanifold trimmed wall')
            border=unique[cnt==1]
            total=length(values[border[:,0]]-values[border[:,1]]).sum()
            need(abs(total-region.length)<.004,'incomplete jamb or boundary')
            remove[selected]=True;new.append(target)
            switch.append(dict(keys=[o['candidate']for o in adopted],area=holes_union.area,normal=n,d=d,trim=trim,
                               before=source.area,after=region.area,triangles_before=len(selected),triangles_after=len(target)))
        except (ValueError,sh.errors.GEOSException) as e:
            dropped.append(dict(candidates=[o['candidate'] for o in adopted],reason=str(e)))
    if not new:return h,[],dropped
    vert,ids=np.unique(np.concatenate(new).reshape(-1,3),axis=0,return_inverse=True)
    newf=ids.reshape(-1,3)+len(v)
    pre=f[:count][~remove];post=f[count:]
    mesh=dict(v=np.vstack((v,vert)),f=np.vstack((pre,newf,post)),mat=np.r_[m[:count][~remove],np.full(len(newf),6),m[count:]],wall_count=len(pre)+len(newf))
    return mesh,switch,dropped
def recess(o):
    a=copy.deepcopy(o);n=np.array(a['evidence']['plane_normal'])
    for p in a['parts']:
        if p['name'] in ('sill','handle'):continue
        p['pos']=np.asarray(p['pos'])-.081*n
    for p in a['parts']:
        if p['name']=='handle':p['pos']=np.asarray(p['pos'])-.036*n;p['size'][2]+=.089
    a['evidence'].update(recess='trimmed exterior skin',setback_m=.081,glazing_center_m=-.056,depth_source='architectural prior')
    return a
def apply_reveals(h,objects):
    requested=[o for o in objects if o['evidence'].get('recess')=='trimmed exterior skin']
    model,applied,dropped=cut_planes(h,requested)
    need({o['candidate']for o in requested}=={k for g in applied for k in g['keys']},'nonreplayable opening layout')
    return model,applied
if __name__=='__main__':
    from frames4 import compose
    for key in sys.argv[1:]:
        q=DATA/key;h=base(key);reject=[]
        if not(q/'openings.json').is_file():continue
        obs=compose(q,h,reject);model,accepted,bad=cut_planes(h,obs)
        print(key,len(obs),'groups',len(accepted),'apertures',sum(len(a['keys'])for a in accepted),'area',round(sum(a['area']for a in accepted),2),'failed',Counter(t['reason']for t in bad))
