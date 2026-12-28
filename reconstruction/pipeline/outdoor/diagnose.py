"""Report uncertainty, supported contact and geometric coverage independently of display colours."""
from scene_pipeline.calibration import checked_depth
from coreio import *
from observation import arrays
from scene_pipeline.contact import point_summary, vehicle_contact
from scene_pipeline.clearance import from_render
from view import writepic
from scipy import ndimage as nd
from scipy.spatial import cKDTree
import cv2,shapely as sh
from collections import Counter
from PIL import Image
def windows(a,p,count=48):
    # Geometric internal check on observed patches. Never used for ranking images or tool execution.
    known=(a['src']==1)|(a['src']==3);h,w=known.shape;z=a['h'];rng=np.random.default_rng(464)
    def patch(k,ry):
        out=[]
        candidates=np.argwhere(known);rng.shuffle(candidates)
        occupied=np.zeros_like(known)
        for y,x in candidates[:min(8000,len(candidates))]:
            R=k+ry+1
            if min(x-R,y-R,w-1-x-R,h-1-y-R)<0 or occupied[y,x]:continue
            ij=np.s_[y-R:y+R+1,x-R:x+R+1]
            inside=known[ij].copy();clear=(a['w'][ij]==0)&~a['ambig'][ij]
            yy,xx=np.mgrid[-R:R+1,-R:R+1];block=(abs(xx)<=k)&(abs(yy)<=k)
            obs=inside&block;ring=inside&~block&clear
            if not clear[block].all() or obs.sum()<.86*block.sum() or ring.sum()<.54*(~block).sum():continue
            # Require measured support in each quadrant. Does not apply to broad exterior gaps.
            if any(np.sum(ring&(xx*i>0)&(yy*j>0))<5 for i in [1,-1] for j in [1,-1]):continue
            val=z[ij];xy=np.c_[xx[ring],yy[ring]]*.5
            A=np.c_[xy,np.ones(len(xy))];L=np.c_[xx[obs]*.5,yy[obs]*.5,np.ones(obs.sum())]
            pars=np.linalg.lstsq(A,val[ring],rcond=None)[0]
            rough=float(np.percentile(abs(A@pars-val[ring]),90));target=val[obs]
            delta=abs(L@pars-target)
            out.append(dict(cell=[int(x),int(y)],r=k,rough=rough,grade=np.linalg.norm(pars[:2]),abs=stats(delta)))
            occupied[ij]=True
            if len(out)>=count:break
        return out
    data={}
    for rad in (3,7,12):
        rows=patch(rad,4);key=str(.5*(2*rad+1))
        data[key]=dict(n=len(rows),median_of_p90=stats([r['abs']['p90'] for r in rows]),details=rows)
    return data
def tile_map(arr,path,span=1800):
    h,w=arr.shape[:2];f=min(4.,span/max(w,h));y,x=round(h*f),round(w*f)
    m=Image.fromarray(np.ascontiguousarray(arr[::-1].astype('u1')))
    m=m.resize((x,y),Image.Resampling.NEAREST if f>=1 else Image.Resampling.BOX)
    m.save(path)
def inspect(root):
    out=root/'assembly';d=root/'diagnostics';d.mkdir(exist_ok=True)
    source=load(root/'source.json');m=load(root/'models.json');al=load(root/'alignment.json')
    derived=load(root/'dense_plan.json');depth=checked_depth(root)['frames']
    names=set(derived['images']);training={r['name'] for r in source['files'] if r['role']=='model'}
    check={r['name'] for r in source['files'] if r['role']=='check'}
    require(not names&check and names<=training and len(names)==m['registered'],'invalid evaluation separation')
    require(names=={t['name'] for t in depth}=={t['name'] for t in load(root/'semantic.json')['frames']},'downstream coverage mismatch')
    a=arrays(out/'land.npz');p=arrays(out/'plane.npz');g=arrays(out/'grid.npz')
    support=arrays(out/'semantic_votes.npz')
    inv=load(out/'inventory.json');ui=load(out/'Scene.ui.json');qa=load(out/'qa.json')
    require(qa['sha']==sha(out/'Scene.blend'),'wrong exported binary')
    require(ui['0']['visible']==qa['objects']-sum(q['status']=='candidate' for q in inv),'wrong browse visibility')
    require(ui['2']['visible']==qa['objects'] and ui['1']['visible']<=ui['0']['visible'],'wrong layer visibility')
    observed=np.isin(a['src'],[1,3]);fill=a['src']==4
    active=(a['src']>0)|(a['w']>0)
    good=p['good'];sz=a['src'].size
    require((a['h'][observed]==a['a'][observed]).all(),'changed observation')
    require(not ((a['src']>0)&(a['w']>0)).any(),'stacked water')
    floor_distance=nd.distance_transform_edt(~observed)*.5
    domain=load(root/'geometry/extent.json');height=a['h'];finite=np.isfinite(height)
    vp=load(out/'coarse.json');frames=load(root/'semantic.json')
    # Same points and same photos provide a consistency diagnostic; these are NOT labels.
    mat=arrays(out/'materials.npz');ratio=np.maximum(g['aux'].astype('f')/255.,g['vote'])
    road=mat['direct'];require((~road|((a['src']==1)&(a['cls']==2))).all(),'unexpected road provenance')
    unsupported=good&fill
    plausible=unsupported&(g['num']>=8)&(ratio[:,:,0]<.24)&(ratio[:,:,2]<.24)&(ratio[:,:,6]<.20)&(np.max(ratio[:,:,[1,3,4]],2)>.44)
    dz=abs(a['z']-height);fill_error=stats(dz[plausible])
    unresolved=(a['cls']==0)&active
    floor=stats(floor_distance[fill])
    blocked=np.zeros_like(good)
    water=a['w']>0
    joints=[];cnt=Counter()
    for axis in [0,1]:
        l=np.diff(height,axis=axis);v=np.isfinite(l)
        joints.append(abs(l[v]))
    steps=np.concatenate(joints)
    structures=[];obscured=[];candidates=[];isolated=0
    yx=[]
    for t in inv:
        if t['status']=='candidate':candidates.append(t['id']);continue
        has=set(t['frames'])
        require(len(has)>=2 and has<=names,'object lacks references')
        cnt[t['cls']]+=1
        if t['cls']!='building':
            if t['cls']=='vehicle':
                x,y=np.floor(np.array(t['center'])*2).astype(int)
                if not (0<=y<good.shape[0] and 0<=x<good.shape[1] and road[y,x]):obscured.append(t['id'])
            continue
        poly=sh.from_geojson(t['polygon']);x,y,X1,Y=poly.buffer(3.).bounds
        sl=np.s_[max(0,int(2*y)):min(good.shape[0],int(2*Y)+2),max(0,int(2*x)):min(good.shape[1],int(2*X1)+2)]
        h,w=observed[sl].shape
        j,i=np.mgrid[:h,:w];xw=(i+sl[1].start)*.5+.25;yw=(j+sl[0].start)*.5+.25
        inside=sh.contains_xy(poly,xw,yw)
        if not inside.any():isolated+=1;continue
        blocked[sl]|=inside
        dist=nd.distance_transform_edt(~inside)*.5
        edge=observed[sl]&(dist>=.5)&(dist<=2.5)&~inside
        pos=height[sl][edge];dh=pos-t['bottom']
        elevated=inside&good[sl]&(a['r'][sl]>2.1)
        structures.append(dict(id=t['id'],footprint_m2=poly.area,height=t['top']-t['bottom'],edge_cells=int(edge.sum()),edge_delta=stats(dh),
          high_fraction=float(elevated.sum()/inside.sum()),property=t['status'],clipped=bool(t.get('clipped',False)),views=len(has),water=int((inside&water[sl]).sum())))
    for kind in ['building','tree','vehicle']:require(vp['visible'][kind]==cnt[kind],'inventory mismatch')
    wh=np.array([abs(delta) for rc in qa['contact'].values() for delta in rc if delta is not None])
    counts=[(key,int((a['src']==i).sum())) for i,key in enumerate(['off','bare_observed','inferred','vegetation_surface','placeholder'])]
    results=dict(sha=qa['sha'],area_m2=float(active.sum()*.25),domain=domain['bounds'],width=domain['shape'][1]//2,height=domain['shape'][0]//2,
        counts=source['counts'],registered=len(names),unused=len(check),missing=len(training-names),undistorted=Counter(str(f['size']) for f in depth),ref=al['projection']['source'],camera_fit=al['residuals'],observed=load(root/'geometry/survey.json'),
        source=dict(counts),fill_share=float(fill.sum()/max(1,finite.sum())),observed_share=float(observed.sum()/max(1,finite.sum())),fill_to_anchor=floor,fill_under_buildings=int((fill&blocked).sum()),fill_weak=int((fill&~good).sum()),fill_possible_ground=fill_error,fill_gt_1m=int((plausible&(dz>1.)).sum()),
        elevation_steps=stats(steps),step_gt1=int((steps>1).sum()),water=int(water.sum()),water_provisional=int((a['w']==4).sum()),unresolved_water=int(a['ambig'].sum()),
        labels=load(out/'materials.json'),unclassified_active=int(unresolved.sum()),semantic_supported=int((support['support']>=2).sum()),semantic_unique=int(load(out/'evidence.json')['labelled_cells']),
        visible=dict(cnt),candidates=candidates,classes=qa['summary'],layers={k:d0['visible'] for k,d0 in ui.items()},wheels=stats(wh),missing_contacts=qa['missing'],wheel_gt20cm=int((wh>.2).sum()),wheel_gt15cm=int((wh>.15).sum()),tree_gt40cm=qa['tree_base_open_or_gt40'],
        vehicle_no_direct_center=obscured,building_records=structures,no_nearby_anchor=sum(q0['edge_cells']==0 for q0 in structures),unrasterized=isolated,
        supported_windows=windows(a,p))
    results['tire_clearance'] = from_render(out / 'render.npz', inv)
    results['a5_vehicle_contact'] = vehicle_contact(results['tire_clearance'], point_summary(qa))
    save(d/'health.json',results)
    palette=np.array([[241,244,246],[36,133,127],[223,172,68],[116,173,91],[210,136,108]])
    image0=palette[a['src']];image0[water]=[49,117,187];image0[a['w']==4]=[166,128,195]
    image0[blocked]=[169,66,55]
    tile_map(image0,d/'source.png')
    rgb=np.uint8(g['rgb']).copy();rgb[~active]=[241,244,246]
    tile_map(rgb,d/'color.png')
    sel=g['num']>0;counts=stats(g['num'][sel])
    log('health',cnt,'grid',a['src'].shape,'fill',results['fill_share'],'steps',results['step_gt1'],'unclassified',unresolved.sum(),'coverage',counts)
if __name__=='__main__':inspect(path_for(*sys.argv[1:]))
