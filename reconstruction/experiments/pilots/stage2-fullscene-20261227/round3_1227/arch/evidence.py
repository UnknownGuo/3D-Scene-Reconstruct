"""Second evidence channel: no hue tests. Inputs are rectified D5 modeling samples."""
from itertools import combinations
from collections import Counter
import cv2
import numpy as np
cv2.setNumThreads(1)

def panes(lum,dz,mask):
    # A dark rectangle alone is not a window. Require homologous bays,
    # depth at the SAME samples, four edges in each view and view-dependent
    # contrast relative to the surround, not just a different exposure.
    n,h,w=lum.shape
    if n<2 or min(h,w)<15:return []
    visible=(abs(dz)<.51)&(mask!=0)&(lum>0)
    if (visible.sum(0)>=2).sum()<320:return []
    votes=np.zeros((h,w),'u1')
    for layer,valid in zip(lum,visible):
        if valid.sum()<160:continue
        # Estimate the wall return, not a fixed tone. Gaps narrower than
        # two grid intervals may be mullions; never open an aperture here.
        threshold=cv2.threshold(layer[valid],0,255,cv2.THRESH_OTSU)[0]
        votes+=valid&(layer<=threshold)
    joint=(votes>=2).astype('u1')
    blob=cv2.morphologyEx(joint,cv2.MORPH_CLOSE,np.ones((3,3),'u1'))
    blob=cv2.morphologyEx(blob,cv2.MORPH_OPEN,np.ones((5,5),'u1'))
    candidates=[]
    for l,y,u,v,area in cv2.connectedComponentsWithStats(blob)[2][1:].tolist():
        r=l+u;t=y+v
        if min(u,v)<8 or area<165 or area<.66*u*v or min(l,y,w-r,h-t)<3:continue
        if not (8<=v<=26 and u<=64 and .5<=u/v<=4) or y<12:continue
        if not mask[y-2:t+2,l-2:r+2].all():continue
        if joint[y:t,l:r].mean()<.56:continue
        good=[];pairs=[]
        for k in range(n):
            valid=visible[k,y:t,l:r]
            if valid.mean()<.62:continue
            centre=float(np.median(lum[k,y:t,l:r][valid]))
            margin=[]
            for a,b in [(slice(y,t),slice(l-3,l)),(slice(y,t),slice(r,r+3)),
                        (slice(y-3,y),slice(l,r)),(slice(t,t+3),slice(l,r))]:
                rim=visible[k,a,b]
                if rim.mean()<.45:break
                margin.append(float(np.median(lum[k,a,b][rim])))
            if len(margin)!=4 or min(margin)-centre<14:continue
            ring=float(np.median(margin))
            if ring-centre<25:continue
            good.append(dict(view=k,centre=centre,edges=margin,relative=round(centre/ring,5)))
        for a,b in combinations(good,2):
            i,j=a['view'],b['view']
            if abs(a['relative']-b['relative'])<.075 or abs(a['centre']-b['centre'])<8:continue
            common=(visible[i,y:t,l:r]&visible[j,y:t,l:r])
            if common.mean()<.49:continue
            pairs.append(dict(views=[i,j],shared=float(common.mean()),n=int(common.sum()),contrast=[a,b]))
        if pairs:candidates.append(dict(box=[l,y,r,t],pairs=pairs))
    def repeated(a,b):
        x,y,r,t=a['box'];i,j,u,v=b['box']
        if abs((r-x)-(u-i))>max(2,.22*(r-x)) or abs((t-y)-(v-j))>max(2,.22*(t-y)):return False
        return (max(abs(x-i),abs(r-u))<=3 and 19<=abs(y-j)<=36) or (max(abs(y-j),abs(t-v))<=2 and min(r,u)+2<max(x,i))
    return [dict(a,peers=[b['box'] for b in candidates if repeated(a,b)]) for a in candidates if any(repeated(a,b) for b in candidates)]

from pathlib import Path
from types import SimpleNamespace as NS
import json, math
import arch as d5
D=Path(__file__).resolve().parent

def instances(g,p,cs,ii,data):
    if p.mask is None or len(ii)<2:return
    lum=np.zeros((len(ii),*p.mask.shape),'u1');dz=np.full(lum.shape,np.inf,'f4')
    dz[:,p.y,p.x]=data['dz'];lum[:,p.y,p.x]=cv2.cvtColor(data['bgr'],cv2.COLOR_BGR2GRAY)
    for hit in panes(lum,dz,p.mask):
        l,y,r,t=hit['box'];window=(p.x>=l)&(p.x<r)&(p.y>=y)&(p.y<t)
        xyz=p.xyz[window];centre=xyz.mean(0);best=None
        for pair in hit['pairs']:
            i,j=pair['views'];seq=[ii[i],ii[j]]
            views,sep=d5.viewproof(cs,seq,centre)
            if sep<8 or len({v['camera'] for v in views})<2:continue
            a,b=[d5.unit(cs[k]['C']-xyz)for k in seq]
            shared=(np.abs(data['dz'][[i,j]][:,window])<.51).all(0)&((a*b).sum(1)<=math.cos(math.radians(8)))
            if shared.mean()<.49:continue
            if best and shared.sum()<=best['shared_samples']:continue
            best=dict(views=views,separation_deg=sep,common_ratio=round(float(shared.mean()),5),shared_samples=int(shared.sum()),
                      contrast=[dict(v,seq=ii[v['view']]) for v in pair['contrast']])
        if best is None:continue
        ev=dict(**best,source='inferred',group=g.key,surface_class='open_attached',box=hit['box'],peers=hit['peers'],
                method='repeated rectangular facade bays, four-sided local contrast, view-dependent response; glass proxy, not proof of infill or operability',
                width_m=(r-l)*d5.PITCH,height_m=(t-y)*d5.PITCH,standard_relief_m=.035,
                cameras=[v['camera'] for v in best['views']])
        v,f=d5.wall_mesh(p,g,d5.box(*(np.array(hit['box'])*d5.PITCH)),0,.035)
        yield NS(v=v,f=f,ev=ev)

def derive(site):
    ref=Path('arch/out')/site;d=Path('assembled_d5')/site
    patch=Path('arch5')/site/'patch.json'; base=d5.load(patch);display=d5.load(d/'display.json')
    cs,obs=d5.reopen(site,Path('arch/samples'));bs=list(d5.buildings(site))
    out=dict(site=site,buildings={},changes=[],extras=[],rejects=[],counts=Counter(),arch5_sha=d5.sha(patch),
             display_sha=d5.sha(d/'display.json'),sample_sha=d5.load(Path('arch/samples',site+'.json'))['sample_sha256'])
    choices=d5.load(D/'hints.json').get(site,{})
    traced=d5.load(D/('center_'+site+'.json')) if choices else {}
    out['hints']={}
    placed=[]
    for old in display['extras']:
        mesh=Path(old['mesh'])
        if not mesh.is_file() or d5.sha(mesh)!=old['mesh_sha']:raise ValueError('stale fixture '+old['id'])
        with np.load(mesh) as src:placed.append(NS(v=src['v']))
    for b in bs:
        record=d5.load(ref/'buildings'/(b.id+'.json'))
        if record['tri_sha256']!=b.obj['tri_sha256']:raise ValueError('bad ledger')
        out['buildings'][b.id]=dict(tri=record['tri_sha256'],xyz=record['xyz_sha256'],faces=len(b.f),groups=len(b.groups))
        if b.id in choices:
            out['hints'][b.id],step=center_decision(b,cs,obs,record,choices[b.id],traced[b.id])
            if step:out['changes'].append(step)
        for g,row in zip(b.groups,record['segments'],strict=True):
            if (g.role,g.key)!=(row['role'],row['group']):raise ValueError('group order')
            if g.role!='wall' or row['material']:continue
            if g.area<12 or row.get('shared_samples',0)<80:
                out['counts']['wall_too_small_or_insufficient_shared_samples']+=1;continue
            p,ii,data=obs(b,g)
            found=list(instances(g,p,cs,ii,data))
            if not found:out['counts']['no_paired_repeat_or_nonplanar']+=1
            for it in found:
                ev=it.ev
                reason=d5.contact(bs,b,g,p,[it],placed)
                if reason:
                    out['rejects'].append(dict(id=b.id,group=g.key,box=ev['box'],reason=reason));continue
                key=f"R3_{b.id}_glass_{g.key}_{ev['box'][0]}_{ev['box'][1]}"
                out['extras'].append(dict(id=key,parent=b.id,kind='glass_panel',material='glass',v=it.v.tolist(),f=it.f.tolist(),evidence=ev))
                placed.append(it)
    tile_domains(bs,cs,out)
    return out

def center_decision(b,cs,obs,rec,hint,rows):
    check=dict(candidate=hint,hits=rows)
    def reject(reason):return dict(check,reject=reason),None
    if hint=='unknown':return reject('unknown')
    if any(row['id']!=b.id for row in rows):return reject('wrong_first_hit')
    if len({(x.get('role'),x.get('group')) for x in rows})!=1:return reject('ambiguous_region')
    # A review choice is not permission to paint the rest of this building.
    if (hint,b.note.get('category'))!=('glass','transparent_sheet_unknown'):return reject('unregistered_material_prior')
    chosen=[(g,r)for g,r in zip(b.groups,rec['segments'],strict=True) if g.role=='roof' and g.key==rows[0]['group'] and not r['material']]
    if len(chosen)!=1:return reject('no_unbound_roof')
    g,r=chosen[0];p,ii,data=obs(b,g);ok=[]
    for x in rows:
        k=x['seq'];c=cs[k];crop=next(t for t in rec['crops'] if t['camera_seq']==k)
        assert c['role']=='modeling' and x['camera']==c['name']==crop['camera'] and crop['crop_sha256']==x['crop_sha']
        if x['face'] not in g.faces: return reject('inconsistent_face')
        a,y=np.rint(x['uv']).astype(int);depth=float(d5.depth(c)[y,a]);x['depth']=depth if depth>0 else None
        if depth>0 and abs(depth-x['z'])<=.35 and k in ii:ok.append(k)
    if len(ok)<2:return reject('center_depth')
    good=np.zeros(len(p.xyz),bool);angle=0
    for i,j in combinations(ok,2):
        a,beta=[d5.unit(cs[k]['C']-p.xyz)for k in (i,j)]
        dot=(a*beta).sum(1)
        hit=(np.abs(data['dz'][[ii.index(i),ii.index(j)]])<=.35).all(0)&(dot<=math.cos(math.radians(8)))
        good|=hit
        if hit.any():angle=max(angle,math.degrees(math.acos(np.clip(dot[hit].min(),-1,1))))
    check.update(shared_ratio=float(good.mean()),shared_samples=int(good.sum()),samples=len(good),separation_deg=angle,
                 cameras=[cs[k]['name'] for k in ok],group=g.key,source='inferred')
    if good.sum()<8 or good.mean()<.42:return reject('insufficient_group_support')
    check['method']='registered transparent ribbed-sheet prior + center choice + matching first hit and separated same-sample depths; glass proxy, polymer unresolved'
    return check,dict(id=b.id,role=g.role,group=g.key,faces=g.faces.tolist(),material=hint,area_m2=g.area,evidence=check)

GRID=.04

def periods(gray,valid):
    # Along the eave or slope, look for multiple repeats, not a single edge.
    # Remove slow lighting variation and require a trough at half pitch.
    rows=[]
    for axis,(im,m) in enumerate(((gray,valid),(gray.T,valid.T))):
        if im.shape[1]<28 or m.sum()<300:continue
        smooth=lambda t:cv2.GaussianBlur(t.astype('f4'),(0,1),2.)
        high=im-smooth(im*m)/np.maximum(.001,smooth(m))
        if np.std(high[m])<2:continue
        high=np.clip(high,-20,20)
        def acf(k):
            ok=m[:,k:]&m[:,:-k]
            if ok.sum()<300:return 0.
            a=high[:,k:][ok];b=high[:,:-k][ok]
            return float((a@b)/max(1.,np.linalg.norm(a)*np.linalg.norm(b)))
        ac=[1]+[acf(k)for k in range(1,24)]
        for k in range(4,12):
            if ac[k]<max(.16,ac[k-1],ac[k+1]) or ac[round(k/2)]>-.08:continue
            repeat=max(ac[2*k-1:2*k+2]);
            if repeat<.10:continue
            rows.append(dict(axis=axis,pitch=k*GRID,ac=round(ac[k],4),repeat=round(repeat,4)))
    return sorted(rows,key=lambda r:-r['ac'])

def spectrum(b,g,cs):
    tri=b.tri[g.faces];orig=tri[0,0]
    if np.ptp((tri-orig)@g.n)>.001:return []
    u=d5.unit(np.cross(d5.Z,g.n));v=np.cross(g.n,u)
    axes=np.stack((u,v),axis=1);flat=(tri-orig)@axes/GRID
    lo=flat.min((0,1));flat-=lo;w,h=np.ceil(flat.max((0,1))).astype(int)+1
    if min(w,h)<12 or w*h>1000000:return []
    mask=np.zeros((h,w),'u1')
    for t in flat:cv2.fillConvexPoly(mask,np.rint(t*256).astype('i4'),1,shift=8)
    mask=cv2.erode(mask,np.ones((9,9),'u1'),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    yy,xx=np.nonzero(mask)
    if len(xx)<300:return []
    xyz=orig+((np.c_[xx,yy]+lo)*GRID)@axes.T
    results=[]
    for info in b.row['views']:
        k=info['camera_seq'];c=cs[k];crop=d5.B/info['crop']
        if not (c['role']==info['role']=='modeling' and c['name']==info['camera'] and d5.sha(crop)==info['crop_sha256']):raise ValueError('unregistered patch')
        uv,z=d5.project(c,xyz);xy=uv-np.array(info['crop_box'][:2]);x,y=xy.T
        cut=cv2.imread(str(crop),cv2.IMREAD_GRAYSCALE)
        assert cut.shape==(info['height'],info['width'])
        ok=(x>=1)&(y>=1)&(x<cut.shape[1]-1)&(y<cut.shape[0]-1)&(z>1)
        depth=d5.depth(c);px,py=np.rint(uv[ok]).astype(int).T
        ok[ok]=abs(depth[py,px]-z[ok])<=.35
        if ok.mean()<.42:continue
        image=np.zeros((h,w),'f4');good=np.zeros_like(mask,bool)
        good[yy[ok],xx[ok]]=True
        image[yy[ok],xx[ok]]=cv2.remap(cut,xy[ok].astype('f4').reshape(-1,1,2),None,cv2.INTER_LINEAR).ravel() if ok.sum()<32000 else np.concatenate([cv2.remap(cut,a.astype('f4').reshape(-1,1,2),None,cv2.INTER_LINEAR).ravel() for a in np.array_split(xy[ok],int(ok.sum()//30000)+1)])
        for r in periods(image,good):
            results.append(dict(r,role=c['role'],camera=c['name'],seq=k,n=int(ok.sum()),valid=round(float(ok.mean()),4),crop_sha=info['crop_sha256']))
    return results

def paired_pattern(b,g,cs):
    rows=spectrum(b,g,cs);p=d5.points(b,g);patterns=[]
    # Re-check exact common depth samples in the crop pair. Not the maximum
    # angle among other photos, nor a product of aggregate view fractions.
    hits={};rays={}
    for i in sorted(set(x['seq'] for x in rows)):
        cam=cs[i];uv,z=d5.project(cam,p.xyz);px,py=np.rint(uv).astype(int).T;h,w=cam['shape']
        good=(z>1)&(px>=0)&(py>=0)&(px<w)&(py<h)
        good[good]=abs(d5.depth(cam)[py[good],px[good]]-z[good])<=.35
        hits[i]=good;rays[i]=d5.unit(cam['C']-p.xyz)
    for a,c in combinations(rows,2):
        i,j=a['seq'],c['seq']
        if i==j or a['axis']!=c['axis'] or abs(a['pitch']-c['pitch'])>GRID+1e-7:continue
        dot=(rays[i]*rays[j]).sum(1);good=hits[i]&hits[j]&(dot<=math.cos(math.radians(8)))
        if good.sum()<8 or good.mean()<.42:continue
        patterns.append(dict(group=g.key,axis=a['axis'],pitch=round((a['pitch']+c['pitch'])*.5,3),
          ac=min(a['ac'],c['ac']),shared_ratio=round(float(good.mean()),5),shared_samples=int(good.sum()),samples=len(good),
          separation_deg=round(math.degrees(math.acos(np.clip(dot[good].min(),-1,1))),3),
          cameras=[a['camera'],c['camera']],crops=[a,c]))
    return sorted(patterns,key=lambda a:-a['ac'])

def tile_domains(bs,cs,out):
    controls=[b for b in bs if b.note.get('category')=='tile']
    if len(controls)<3:return
    def eligible(b):return [g for g in b.groups if g.role=='roof' and g.area>4 and .78<g.n[2]<.966]
    library={}
    for b in controls:
        library[b.id]=[z for g in eligible(b) for z in paired_pattern(b,g,cs)]
    out['tile_controls']=library
    def support(row):
        return sorted(k for k,group in library.items() if any(x['axis']==row['axis'] and abs(x['pitch']-row['pitch'])<=GRID+1e-7 for x in group))
    for b in bs:
        if b.note:continue # includes known PV occlusions; cannot infer underneath
        gs=eligible(b)
        if len(gs)!=2:continue
        a,c=gs
        if d5.unit(a.n[:2])@d5.unit(c.n[:2])>-.95:continue
        def edges(g):return {tuple(sorted((x,y)))for face in b.f[g.faces].tolist()for x,y in zip(face,face[1:]+face[:1])}
        ridge=edges(a)&edges(c)
        if not ridge:continue
        record=d5.load(Path('arch/out')/b.site/'buildings'/(b.id+'.json'))
        rs={r['group']:r for r in record['segments'] if r['role']=='roof'}
        if not any(rs[g.key]['material'] is None for g in gs):continue
        patterns={g.key:paired_pattern(b,g,cs) for g in gs}
        for g,other in [(a,c),(c,a)]:
            source=rs[g.key]
            if source['material'] or source.get('shared_ratio',0)<.42:continue
            local=patterns[g.key];anchor=rs[other.key]['applied']=='tile'
            # Reject competing, repeatedly visible seam pitches (panels etc.).
            if any(len(support(z))<3 for z in local):
                out['counts']['conflicting_pitch']+=1;continue
            directions=[]
            for axis in [0,1]:
                hits=[z for z in local if z['axis']==axis and len(support(z))>=3]
                if not hits and anchor:
                    hits=[z for z in patterns[other.key] if z['axis']==axis and len(support(z))>=3]
                if hits:directions.append(hits[0])
            if len(directions)!=2 or not any(z['group']==g.key for z in directions):
                out['counts']['missing_two_axis_signature']+=1;continue
            ev=dict(source='inferred',method='paired depth-gated metric autocorrelation on a gable, compared with reviewed tile roofs; proxy only',
                    shared_ratio=min(z['shared_ratio']for z in directions),separation_deg=min(z['separation_deg']for z in directions),
                    directions=directions,controls=sorted(set(k for z in directions for k in support(z))),ridge=sorted([int(i),int(j)]for i,j in ridge),
                    support_scope='direct two axes' if all(z['group']==g.key for z in directions) else 'one axis from D5 tile neighbour on same ridge')
            out['changes'].append(dict(id=b.id,group=g.key,faces=g.faces.tolist(),role=g.role,material='tile',area_m2=g.area,evidence=ev))
