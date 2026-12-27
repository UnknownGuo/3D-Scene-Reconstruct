"""Maximum point-to-plane checks over coherent patches at both scene and exporter precision."""
from domains import *
def patch_sets(q):
    v,f=q['v'],q['f'];g=np.asarray(q['groups']);names={int(k):v for k,v in q['meta']['group_names'].items()};spec=q['meta'].get('fit',{})
    norm=normal(v,f);norm=norm/np.linalg.norm(norm,axis=1,keepdims=True)
    roof=norm[:,2]>.12;wall=abs(norm[:,2])<=.12;inds=np.empty(len(f),object)
    for i,name in names.items():inds[g==i]=name
    if spec.get('kind','').startswith('repeat-cylinder'):
        center=v[f].mean(1);s,t=(center[:,:2]@spec['rotation']-spec['origin']).T
        bin0=np.searchsorted(spec['stations'],t)
        for i in np.unique(bin0[roof]):inds[roof&(bin0==i)]='roof_vault_%04d'%i
        for j,cap in enumerate(spec.get('edge_caps',[])):
            dist=s if not j else spec['width']-s
            level=cap['h']+cap['k']*np.maximum(dist-cap['u'],0.)
            m=roof&(abs(center[:,2]-level)<.0003)
            inds[m&(dist<=cap['u'])]='roof_parapet_%d'%j
            inds[m&(dist>cap['u'])]='roof_parapet_return_%d'%j
        for j,x in enumerate(spec.get('lights',[])):
            if not x['kept']:continue
            x0,x1=x['x'];y0,y1=x['t'];h=x['height_at_y0']+x['pitch']*(t-x['y'][0])+spec['grade_axis']*(s-spec['width']*.5)
            dt=t-x['y'][0]-x.get('hinge',0.)
            h+=x.get('change',0.)*np.maximum(0,dt)
            m=(s>x0-1.e-5)&(s<x1+1.e-5)&(t>y0-1.e-5)&(t<y1+1.e-5)
            inds[m&roof&(abs(h-center[:,2])<.002)]='skylight_%03d'%j
            if x.get('hinge'):inds[m&roof&(dt>0)&(abs(h-center[:,2])<.002)]='skylight_%03d_upper'%j
    for j,step in enumerate(spec.get('interventions',[])):
        center=v[f].mean(1)
        if step['kind']=='parapet':
            area=sh.from_geojson(step['inset'])
            lid=roof&sh.contains_xy(area,*center[:,:2].T)&(abs(center[:,2]-step['lower'])<.001)
            inds[lid]='roof_recess_%03d'%j
            ii=roof&(abs(center[:,2]-step['top'])<.001)&sh.dwithin(sh.points(center[:,:2]),area,step['offset_m']*1.8)
            inds[ii]='roof_parapet_%03d'%j
        elif step['kind']=='roof_house':
            area=sh.from_geojson(step['extent'])
            ii=roof&sh.contains_xy(area,*center[:,:2].T)&(abs(center[:,2]-step['top'])<.001)
            inds[ii]='roof_house_%03d'%j
    # Refine wall groups using true angular changes, keeping coplanar runs joined.
    gw,nw,_=regular_groups(v,f,.05)
    for i in np.unique(gw[wall]):inds[wall&(gw==i)]='wall_%04d'%i
    if spec.get('frozen_lower_components'):
        for i in np.unique(gw[wall]):
            j=wall&(gw==i);xyz=v[f[j]].reshape(-1,3)
            if xyz[:,2].max()<spec['retain_below_m'] and np.ptp(xyz[:,2])>1 and np.ptp(xyz[:,:2],axis=0).max()<.25:inds[j]='pillar_or_wall_%04d'%i
    names,inv=np.unique(inds,return_inverse=True)
    return inv.reshape(-1)+1,{int(i+1):str(a)for i,a in enumerate(names)}
def coherent(q,apply=False):
    v,f=q['v'],q['f'];ids,names=patch_sets(q)
    n=normal(v,f);area=np.linalg.norm(n,axis=1)*.5
    sets=[];summary={}
    for gid,name in names.items():
        m=(ids==gid);role='roof'if name.startswith(('roof','skylight'))else 'wall'if name.startswith(('wall','pillar'))else 'base'
        if role=='base':continue
        # Independent of triangulation density, even disconnected fragments of an analytic chord share a plane.
        x=v[np.unique(f[m])]
        err=[]
        for X in (x,f32(x)):
            y=X-X.mean(0);a=np.linalg.svd(y,full_matrices=False)[2][-1];err.append(float(abs(y@a).max()))
        sets.append(dict(id=gid,name=name,role=role,area=area[m].sum(),n=len(x),faces=int(m.sum()),error=err[0],fp32=err[1],mm=max(err)*1000))
    for role in ('roof','wall'):
        a=[i for i in sets if i['role']==role]
        single=[x for x in a if x['faces']==1]
        summary[role]=dict(groups=len(a),total_area=sum(x['area']for x in a),single_area=sum(x['area']for x in single),single=len(single),
                          max_deviation_m=max([x['error']for x in a]or [0.]),max_float32_m=max([x['fp32']for x in a]or [0.]),
                          violations=sum(x['mm']>1. for x in a),worst=sorted(a,key=lambda r:-r['mm'])[:3])
    if apply:
        q['groups']=ids;q['meta']['group_names']=names
        q['meta']['group_counts']={k:sum(x.startswith(group)for x in names.values())for k,group in [('roof',('roof','skylight')),('wall',('wall','pillar')),('base',('base',))]}
    return summary,sets
def proven_faces(q,c,ids,Q,d):
    x=c['X'];n=normal(q['v'],q['f']);norm=n/np.linalg.norm(n,axis=1,keepdims=True)
    m=(c['masks']['wall']|c['masks']['roof'])&(d<.23)&((abs((norm[ids]*c['N']).sum(1)))>.84)&(norm[ids,2]>-.12)
    a=np.bincount(ids[m],minlength=len(n));need(len(a)==len(n),'nearest face')
    # Require distributed support along the face. A single near hit cannot promote an entire blind extension.
    tri=q['v'][q['f']];area=np.linalg.norm(n,axis=1)/2
    centers=tri.mean(1);sides=np.linalg.norm(tri-centers[:,None,:],axis=2)
    close=np.zeros(len(n),'i4')
    if m.any():
        for j in range(3):
            ix=ids[m];target=.63*tri[ix,j]+.37*centers[ix]
            within=np.linalg.norm(Q[m]-target,axis=1)<np.maximum(.48,sides[ix,j]*.40)
            close+=(np.bincount(ix[within],minlength=len(n))>0)
    observed=(a>=np.maximum(3,np.ceil(area*.25)))&(close==3)
    q['evidence']=np.where(observed,'observed','inferred')
    report=dict(observed=int(observed.sum()),inferred=int((~observed).sum()),observed_m2=area[observed].sum(),all_m2=area.sum(),
                policy='>=3 nearby fused voxel supports spanning 3 face sectors, each confirmed in two model views, angle >=8 degrees. Otherwise inferred. Clues kept separate.')
    q['meta']['surface_support']=report
    return report
