"""Editable full module groups, orthogonal frames, transverse rails and finite roof anchors."""
from pvcells4 import *
import math
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from heat4 import decline
def vector(t,p,inv):
    a=inv[:,:2]@p+inv[:,2]
    return np.asarray(t['origin'])+t['step']*(np.asarray(t['U'])*a[0]+np.asarray(t['V'])*a[1])
def lattice(t,q,mount):
    # Load stage inputs and refit, so caches cannot smuggle in building-specific corrections.
    ims,angle,inv=grid_view(t,q)
    tiles,span=scale_nms(candidates_grid(ims,t))
    try:hint=load(q/(t['stem']+'.json'))['blocks']
    except FileNotFoundError:hint=[]
    if not tiles or span is None:return []
    flat=ims[0].copy();orientation=[np.array(t['U']),np.array(t['V'])]
    X=unit(np.stack(orientation,1)@inv[:2,0]);Y=unit(np.stack(orientation,1)@inv[:2,1]);N=np.array(t['N'])
    pivot=np.mean([t['score']for t in tiles[:5]])
    groups=[]
    for islong in [True,False]:
        members=[]
        for tile in tiles:
            if tile['horizontal']!=islong:continue
            x,y,b,h=tile['box'];P=np.array([(x+b)/2,(y+h)/2])
            area=vector(t,P,inv)
            # Reject the opposite pitch even if its modules are very clear.
            delta=np.array([area+X*i*(b-x)*t['step']+Y*j*(h-y)*t['step']for i in np.linspace(-.42,.42,5)for j in np.linspace(-.42,.42,5)])
            expected=delta[:,2]
            roof,_=mount.sample(delta)
            support=np.mean(abs(roof-expected)<.05)
            if support<.17 or (np.isfinite(roof).any() and np.nanmax(roof-expected)>.12):continue
            if tile['score']<max(36.,.581*pivot):continue
            members.append(dict(tile,xy=P,support=support))
        if not members:continue
        dirs=np.array([a['xy']for a in members])
        wh=np.array([o['box'][2:]-o['box'][:2]for o in members])
        sizes=np.median(wh,0)
        # Co-lattice clustering tolerates missing individual slots, but not disconnected new planes.
        gap=(dirs[:,None]-dirs[None,:])/sizes
        mask=(np.max(abs(gap-np.rint(gap)),2)<.185)&(np.linalg.norm(gap,axis=2)<1.65)
        n,ids=connected_components(mask,directed=False)
        for g in range(n):
            take=ids==g;rows=[o for o,sel in zip(members,take)if sel]
            if len(rows)<2 or max(o['score']for o in rows)<.67*pivot:continue
            points=dirs[take];size=wh[take]
            anchor=points[0]
            idx=np.rint((points-anchor)/sizes).astype(int)
            idx-=idx.min(0);nx,ny=idx.max(0)+1
            if nx*ny>2*len(rows)or len(np.unique(idx,axis=0))<len(rows):continue
            occ=np.zeros((ny,nx),bool);occ[idx[:,1],idx[:,0]]=True
            spacing=[];left=[]
            for dim in range(2):
                intervals=idx[:,dim,None]+np.array([[0.,1.]])
                raw=points[:,dim,None]+size[:,dim,None]*np.array([[-.5,.5]])
                k,p=np.polyfit(intervals.ravel(),raw.ravel(),1)
                spacing.append(k);left.append(p)
            x0,y0=left;dx,dy=spacing
            expected=np.array(left)+(idx+.5)*np.array(spacing)
            base_error=float(np.max(abs(points-expected)))
            C=expected.mean(0);centre=points.mean(0)
            a,b=expected-C,points-centre
            # A small systematic angle error grows at the ends of a large bank. Solve a proper orthogonal fit.
            phi=math.atan2(np.sum(a[:,0]*b[:,1]-a[:,1]*b[:,0]),np.sum(a*b))
            phi=float(np.clip(phi,-.067,.067))
            def rotation(theta):
                return np.array([[math.cos(theta),-math.sin(theta)],[math.sin(theta),math.cos(theta)]])
            turn=rotation(phi)
            shift=centre-turn@C
            final_error=float(np.max(abs(points-(expected@turn.T+shift))))
            if base_error<=2.5 or final_error+.6>=base_error:
                phi=0.;turn=np.eye(2);shift=np.zeros(2);final_error=base_error
            U0,V0=(np.stack([X,Y],axis=1)@turn).T
            p=vector(t,turn@np.array([x0+nx*.5*dx,y0+ny*.5*dy])+shift,inv)
            prior=hint
            for i,j in idx:
                a=np.rint([x0+i*dx+2,y0+j*dy+2]).astype(int);b=np.rint([x0+(i+1)*dx-2,y0+(j+1)*dy-2]).astype(int)
                corners=np.array([a,[b[0],a[1]],b,[a[0],b[1]]])@turn.T+shift
                cv2.polylines(flat,[corners.round().astype('i')],True,(58,229,110)if islong else (49,203,254),2)
            groups.append(dict(pos=p,U=U0,V=V0,N=N,cols=int(nx),rows=int(ny),occupied=occ,dx=dx*t['step'],dy=dy*t['step'],frames=[i['frame'] for i in t['files']],
                readings=rows,prior=prior,residual_px=final_error,initial_residual_px=base_error,adjustment_rad=phi,
                plane=t['plane'],phase='metric_frame_grid',orientation='landscape' if islong else 'portrait',image=t['stem']+'_accepted.png'))
    cv2.imwrite(str(q/(t['stem']+'_accepted.png')),flat)
    return groups
def runs(m):
    for j in range(len(m)):
        bounds=np.flatnonzero(np.diff(np.r_[0,m[j],0]))
        for lo,hi in zip(bounds[::2],bounds[1::2]):yield j,lo,hi
def fit_panel(g,mount,name):
    C,X,Y,N=(np.asarray(g[k])for k in ['pos','U','V','N'])
    dx,dy,nx,ny,occ=(g[k]for k in ['dx','dy','cols','rows','occupied'])
    need(g['residual_px']<5.,'jittered lattice')
    need(.84<min(dx,dy)<1.285 and 1.4<max(dx,dy)<2.54,'nonphysical panel grid')
    ev=dict(g,modules=int(occ.sum()),frame_ids=g['frames'],grid_source='outer metal rims + half seam + individual host slope',type_source='inferred')
    a=Mounted('pv_array',ev);C=C+Z*.139/N[2]
    def point(i,j):return C+X*dx*(i-nx*.5)+Y*dy*(j-ny*.5)
    corners=[];centres=[]
    for j,i in zip(*np.where(occ)):
        P=point(i+.5,j+.5);centres.append(P)
        # Frame clearances leave a narrow expansion joint between adjacent modules.
        a.box('module_rim','aluminium',P,X,Y,dx-.032,dy-.032,.036)
        a.box('cell_laminate','pv',P+N*.020,X,Y,dx-.072,dy-.072,.008)
        n0,n1=(12,6) if dx>dy else (6,12)
        for v in range(1,n0):a.box('cell_grid','grid',P+N*.0245+X*(v/n0-.5)*(dx-.072),X,Y,.007 if v==6 else .0038,dy-.073,.0014,True)
        for v in range(1,n1):a.box('cell_grid','grid',P+N*.0245+Y*(v/n1-.5)*(dy-.072),X,Y,dx-.073,.007 if v==6 else .0038,.0014,True)
        corners.extend([point(i+s,j+b)for s in [0,1]for b in [0,1]])
    # Both axes are continuous across adjacent cells. Missing cells never receive a rail.
    for j,lo,hi in runs(occ):
        for shift in (.23,.77):
            p=point(lo,j+shift)+X*.076-N*.035
            end=point(hi,j+shift)-X*.076-N*.035
            a.beam('racking','steel',p,end,.035)
    # Lower rails spread the loads. Solve attachment positions continuously on valid roof only.
    anchors=[]
    for i,lo,hi in runs(occ.T):
        for shift in (.24,.76):
            p=point(i+shift,lo)+Y*.078-N*.071
            end=point(i+shift,hi)-Y*.078-N*.071
            a.beam('runner','steel',p,end,.037)
            length0=length(end-p);ns=max(9,round(length0/.059))
            opts=np.linspace(p,end,ns)
            z,ids=mount.sample(opts)
            val=np.where((opts[:,2]-z>.029)&(opts[:,2]-z<.29)&(mount.n[ids]@N>.975))[0]
            if len(val)<2:continue
            span=(val.max()-val.min())/(ns-1)*length0
            nsites=max(2,1+math.ceil(span/1.49))
            slots=np.linspace(val.min(),val.max(),nsites)
            for v in slots:
                pr=opts[val[np.argmin(abs(val-v))]]
                if anchors and min(length(h-pr)for h in anchors)<.21:continue
                plates=np.array([pr+np.r_[s,t,0]for s in (-.062,.062)for t in (-.062,.062)])
                plate_z,_=mount.sample(plates)
                if not np.isfinite(plate_z).all() or np.ptp(plate_z)>.155:
                    # Move an end foot a short distance toward continuous roof.
                    safe=False
                    for j in val[np.argsort(abs(val-v))][:9]:
                        shift_by=opts[j]-pr
                        new,_=mount.sample(plates+shift_by)
                        if np.isfinite(new).all()and np.ptp(new)<.13:
                            safe=True;pr=opts[j];break
                    if not safe or (anchors and min(length(h-pr) for h in anchors)<.2):continue
                a.support(pr,mount,.041);anchors.append(pr)
    need(len(anchors)>=4,'no four ground anchors')
    centres=np.array(centres);corners=np.array(corners)
    distances=cKDTree(anchors).query(centres)[0]
    need(distances.max()<1.76,'large unsupported panel span')
    z,_=mount.sample(corners)
    need(np.isfinite(z).mean()>.48,'no roof below panel area')
    need(np.nanmin(corners[:,2]-z)>.05,'panel corner intersects roof')
    ev.update(max_centre_to_anchor=float(distances.max()),support_count=len(anchors),overhang_corners=int(np.sum(~np.isfinite(z))),stand_off_m=.139)
    obj=to_object(a,'pitch_grid',name,135+min(11,ev['modules']))
    ev['max_contact_gap']=audit_contacts(obj,mount)
    ev['clearance']=clearance(obj,mount,False);need(ev['clearance']>-.003,'mounts intersect host')
    return obj
def solve(q,surface,denied):
    panels=[]
    for t in load(q/'pvmaps.json'):
        need(t['primary']==digest(q/'primary.json'),'changed input')
        for j,g in enumerate(lattice(t,q,surface)):
            name=t['stem']+'b'+str(j)
            try:panels.append(fit_panel(g,surface,name))
            except ValueError as e:decline(denied,name,e,dict(count=int(g['occupied'].sum())))
    return panels
def preview():
    for k in readlist():
        q=DATA/k
        if not load(q/'pvmaps.json'):continue
        rejected=[];s=Surface(base(k));ar=solve(q,s,rejected)
        print(k,'modules',sum(a['evidence']['modules']for a in ar),[(a['candidate'],a['evidence']['modules'],a['evidence']['support_count'],round(a['evidence']['initial_residual_px'],2),round(a['evidence']['residual_px'],2)) for a in ar],rejected)
        if(q/'heat_preview.json').exists():ar+=load(q/'heat_preview.json')['items']
        pp=[body(g)for g in ar]
        for i,left in enumerate(pp):
            for j in range(i):
                w=left.intersection(pp[j])
                if w.area>.0001:print('collision',i,j,w.area,ar[i]['kind'],ar[j]['kind'])
if __name__=='__main__':preview()
