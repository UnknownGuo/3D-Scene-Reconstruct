"""Private diagnostic images from the actual visible triangles, with an orthographic camera
shared by all three versions. Solar shadow map and mild screen-space contact shading."""
from assess4 import *
from physical4 import vertices,unit,Z
from survey import surface
from frames4 import rect_xywh
import math
PALETTE=dict(concrete='c7bca9',enamel='faf9ef',steel='95a4ac',aluminium='d8e0e2',tube='1b4c71',dark='374456',brass='d99050',pv='103463',grid='7492aa',glass='346788',metal='d4d8d7',wood='ab6a46')
WALL_MAT={6:'e7d9c4',7:'bf775a',16:'c7cbc9',17:'8aa4ae',18:'8a989a',19:'e1e2df',20:'49738a',22:'82969d'}
def bgr(s):return list(bytes.fromhex(s))[::-1]
def scene(h,objs):
    v,f,ids=make(h,objs)
    colors=[bgr(WALL_MAT.get(int(m),'c5cbd0'))for m in h['mat']]
    for o in objs:
        for p in o['parts']:
            n=len(p['triangles'])if p['shape']=='mesh'else len(primitive_faces(p['shape']))
            colors.extend([bgr(PALETTE[p['mat']])]*n)
    need(len(f)==len(colors),'mat count')
    return (v,f,ids,np.asarray(colors,'f'))
def basis(look):
    w=unit(look);right=unit(np.cross(Z,w));up=np.cross(w,right)
    return np.stack([right,-up,-w],axis=1)
def camera(target,look,W,H,pad):
    R=basis(look);wp=target@R;center=(wp.max(0)+wp.min(0))*.5
    scale=min(W/max(.2,np.ptp(wp[:,0])),H/max(.2,np.ptp(wp[:,1])))/pad
    return R,center,scale,np.array([(W-1)*.5,(H-1)*.5])
def cast(v,f,cam,W,H):
    R,c,s,mid=cam
    p=v@R-c;span=max(.01,np.max(abs(p[:,2]))*1.05)
    p[:,:2]=p[:,:2]*s+mid;p[:,2]=1./(2.-p[:,2]/span)
    z,idx=surface(p,f,W,H)
    return (2.-1./z)*span,idx
def normal_colors(sc,d,sun):
    v,f=sc[:2]
    a=v[f];n=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0])
    n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1.e-10);n[n@d<0]*=-1.
    vdot=(n@d).clip(0,1);gain=.62+.13*n[:,2]+.10*vdot
    direct=.32*(n@sun).clip(0,1)
    return gain.astype('f'),direct.astype('f')
def draw(sc,target,look,width=1032,height=688,pad=1.13,aa=1.6,plan=None):
    v,f,ids,col=sc;W=round(aa*width);H=round(aa*height)
    d=unit(look)
    if plan is None:cam=camera(target,look,W,H,pad)
    else:
        u,lo,step,cols,rows=plan
        rotation=np.zeros((3,3));rotation[:2,:2]=u;rotation[2,2]=-1.
        c=np.r_[lo+step*(np.array([cols,rows])-1)*.5,-float(np.mean(v[:,2]))]
        cam=(rotation,c,min(W/cols,H/rows)/step,np.array([(W-1)*.5,(H-1)*.5]))
    R,c,s,mid=cam;sun=unit(d*.74-R[:,0]*1.05+Z*.89)
    z,idx=cast(v,f,cam,W,H)
    need((idx>=0).sum()>.003*idx.size,'empty view')
    # Choose the light frustum from the camera's visible region, including all potential casters.
    y,x=np.where(idx>=0);fi=idx[y,x]
    uv=np.c_[(x-mid[0])/s,(y-mid[1])/s,z[y,x]]+c
    sw=int(max(W,H)*1.05);light=camera((uv[::9]@R.T),sun,sw,sw,1.065);depth,faces=cast(v,f,light,sw,sw)
    q=uv@(R.T@light[0])-light[1]
    u=np.rint(q[:,0]*light[2]+light[3][0]).astype('i').clip(0,sw-1)
    t=np.rint(q[:,1]*light[2]+light[3][1]).astype('i').clip(0,sw-1)
    lit=(faces[t,u]<0)|(q[:,2]<depth[t,u]+max(.0022,1.4/light[2]))
    mask=np.ones((H,W),'f');mask[y,x]=lit
    lightness=cv2.GaussianBlur(mask,(0,0),aa*.84)[y,x]
    gain,direct=normal_colors(sc,d,sun)
    ratio=gain[fi]+direct[fi]*lightness
    fz=np.where(idx>=0,z,1.e4).astype('f')
    # Soft ambient contact on a metric screen scale without inventing textures.
    shade=np.zeros_like(fz)
    for dist,weight in [(2,.105),(6,.060),(15,.039)]:
        near=cv2.erode(fz,np.ones((dist*2+1,dist*2+1),'u1'))
        shade+=np.clip((fz-near)*s/dist-1.62,0,1)*weight
    ratio*=1.-cv2.GaussianBlur(shade,(0,0),aa*.63)[y,x]
    canvas=np.full((H,W,3),0,dtype='u1');canvas[:]=bgr('eef1ef')
    canvas[y,x]=np.clip(col[fi]*ratio[:,None],0,255).astype('u1')
    small=cv2.resize(canvas,(width,height),interpolation=cv2.INTER_AREA)
    vis=ids[fi];vis=vis[vis>=0]
    # Retain one on-surface pixel per object; the image UI can identify an assembly without exporting the model.
    labels=ids[fi];sel=labels>=0;t=labels[sel];tips=[]
    if t.size:
        X=x[sel];Y=y[sel];n=np.bincount(t)
        cx=np.bincount(t,weights=X)/np.maximum(n,1);cy=np.bincount(t,weights=Y)/np.maximum(n,1)
        dist=(X-cx[t])**2+(Y-cy[t])**2
        best=np.full(len(n),np.inf);np.minimum.at(best,t,dist)
        active=np.flatnonzero(dist==best[t])
        _,i=np.unique(t[active],return_index=True)
        tips=[[int(t[j]),round(float(X[j]/W),5),round(float(Y[j]/H),5),int(n[t[j]])]for j in active[i]]
    return small,dict(group_pixels=len(vis),visible=len(np.unique(vis)),ppm=s/aa,direction=d,tips=tips)
def prioritize(obs):
    order=['solar_thermal','pv_array','glazed_roof','hvac','tank','clerestory','guarded_bay','shutter','window','door','chimney','vent','duct','roof_beam']
    for k in order:
        options=[o for o in obs if o['kind']==k]
        if options:
            def key(o):
                return (len(o['evidence']['frame_ids'])>=2, o['choice']['selected']=='trimmed_wall',o['primary']['pixels'],o['priority'])
            return max(options,key=key)
    return None
def frames(h,obs):
    points=h['v'][np.unique(h['f'])]
    default=unit(np.array([.38,-.8,.81]))
    if not obs:return points,default,None,None,None
    o=prioritize(obs);p=o['parts'][0];kind=o['kind'];c=np.asarray(p['pos'])
    choose=[o];look=np.array([.52,-1.,.88])
    if kind=='solar_thermal':
        s=next(t for t in o['parts'] if t['name']=='collector_sill')
        front=unit((np.array(s['pos'])-c)[:2]);look=np.r_[front+.52*np.array([front[1],-front[0]]),.66]
    if kind=='pv_array':
        M=np.asarray(p['rotation']);look=unit(M[:,2]*np.sign(M[2,2])*1.4+M[:,0]*.34+M[:,1]*.61+Z*.48)
    if kind=='glazed_roof':look=np.array([-.56,-.77,1.58])
    if kind in WALL:
        e=o['evidence'];v=np.array(e['host']['normal'])if kind=='clerestory'else np.asarray(e['plane_normal'])
        look=np.r_[v[:2]+.52*np.array([v[1],-v[0]]),.34]
    if kind in ('hvac','vent','chimney','duct','guarded_bay','window','solar_thermal'):
        radius={'solar_thermal':2.6,'window':2.95,'guarded_bay':2.5}.get(kind,2.15)
        choose=[other for other in obs if other['kind']==kind and np.linalg.norm(np.array(other['parts'][0]['pos'])-c)<radius]
    focus=np.vstack([vertices(p)for g in choose for p in g['parts']])
    points=np.vstack((points,focus));direction=unit(look[:2])
    if np.linalg.norm(direction)<.1:direction=default[:2]
    return points,unit(np.r_[direction,.75 if kind in WALL else 1.20]),focus,unit(look),[g['id']for g in choose]
def choose_view(sc,focus,initial,ids,obs,overview=False):
    v,f,labels,col=sc;xh=320;yh=214
    def rate(d):
        R=camera(focus,d,xh,yh,1.18)
        _,idx=cast(v,f,R,xh,yh)
        lab=labels[idx[idx>=0]];good=lab[lab>=0]
        if not good.size:return 0.
        count=np.bincount(good,minlength=len(obs))
        if overview:return np.minimum(count,70).sum()**.57+2.3*np.sum(count>=3)
        n=[i for i,o in enumerate(obs)if o['id']in ids]
        return np.sum(np.sqrt(count[n]))**1.25
    d=initial.copy();b=rate(d)
    slope=d[2]/max(.08,np.linalg.norm(d[:2]))
    other=[(.84,1.2),(-.86,1.1),(1.85,.8),(3.13,1.32)]if overview else [(-.57,.92),(.4,1.52),(-.2,2.55),(-.41,4.2),(2.71,1.42)]
    for a,h in other:
        c=np.cos(a);s=np.sin(a)
        r=unit(np.r_[(np.array([[c,-s],[s,c]])@unit(initial[:2])),h])
        w=rate(r)
        if w>b*(1.25 if overview else 1.17):d=r;b=w
    return d
def isolated(assembly,ids):
    # Literal triangle subset. This diagnostic has no architectural edits or exploded transforms.
    return scene(dict(v=np.empty((0,3)),f=np.empty((0,3),'i'),mat=[]),[o for o in assembly if o['id']in ids])
def facades(k,obs,dst):
    out=[];q=DATA/k
    for i in range(4):
        subset=[o for o in obs if o['kind']in WALL and o['evidence'].get('side')==i and 'rect'in o['evidence']]
        if not subset:continue
        orig=cv2.imread(str(q/('side%d.png'%i)))
        try:
            shot=orig.copy()
            for o in subset:
                x,y,b,t=np.rint(rect_xywh(o)).astype(int)
                hue=(5,174,250)if o['choice']['selected']=='trimmed_wall'else ((219,157,64)if o['evidence']['quality']=='pattern_completion'else(94,238,100))
                cv2.rectangle(shot,(x,y),(b,t),hue,max(1,round(max(orig.shape)*.002)),cv2.LINE_AA)
            name='face%d.webp'%i;webp(dst/name,shot,1560)
            out.append(dict(name=name,side=i,groups=len(subset)))
        except Exception as exc:raise ValueError(('side image',k,i))from exc
    return sorted(out,key=lambda o:-o['groups'])
def work(k,host0,host4,obs,old,dest,identity,aa=1.60):
    receipt=dest/'views.json'
    if receipt.exists():
        previous=load(receipt)
        if previous['decision']==identity and all((dest/file).exists()and digest(dest/file)==v for file,v in previous['media'].items()):return
    dest.mkdir(exist_ok=True,parents=True)
    points,look,focus,slant,ids=frames(host4,obs)
    # Fixed full frame for before and after images, including vertices of every active assembly.
    first=scene(host0,[]);now=scene(host4,obs);v3=scene(host0,old)if old else first
    entire=np.vstack([s[0][np.unique(s[1])] for s in (first,now,v3)])
    metrics={};files=[]
    if obs:look=choose_view(now,entire,look,ids,obs,True)
    def writeimg(label,sc,frame,d,pad,scale=aa):
        name=label+'.webp'
        im,a=draw(sc,frame,d,aa=scale,pad=pad)
        webp(dest/name,im);metrics[label]=a;files.append(name)
        if label=='v4':webp(dest/'card.webp',im,405);files.append('card.webp')
        return im
    for label,sc in [('host',first),('v3',v3),('v4',now)]:
        if label=='v3'and not old or label=='v4'and not obs:
            shutil.copyfile(dest/'host.webp',dest/(label+'.webp'));files.append(label+'.webp')
            metrics[label]=metrics['host']
            if label=='v4':
                webp(dest/'card.webp',cv2.imread(str(dest/'v4.webp')),405);files.append('card.webp')
            continue
        writeimg(label,sc,entire,look,1.105)
    if obs:
        good=choose_view(now,focus,slant,ids,obs)
        writeimg('detail',now,focus,good,1.36)
        writeimg('isolated',isolated(obs,ids),focus,slant,1.24,aa*1.09)
        writeimg('opposite',now,entire,unit(np.r_[-look[:2],.84]),1.105,aa*.9)
    q=DATA/k
    raw=cv2.imread(str(q/'survey.png'));H,W=raw.shape[:2]
    scale=min(2.,1440/max(H,W));w=round(W*scale);h=round(H*scale)
    with np.load(q/'surface.npz')as f:
        plan=f['R'],f['lo'],float(f['step']),W,H
    need(abs(np.linalg.det(plan[0])+1)<.001,'plan orientation')
    overhead,metrics['top']=draw(now,entire,Z,w,h,aa=1.45,plan=plan)
    webp(dest/'top.webp',overhead);webp(dest/'plan.webp',raw);files.extend(['top.webp','plan.webp'])
    sides=facades(k,obs,dest);files.extend(o['name']for o in sides)
    write(receipt,dict(key=k,metrics=metrics,focus=ids,sides=sides,decision=identity,media={n:digest(dest/n)for n in files}))
    print(now_time(),k,len(obs),ids,metrics['v4']['visible'],metrics.get('detail',{}).get('visible'),flush=True)
now_time=now
def run(label,selected):
    preview=label.startswith('pilot_')
    if preview:keys=selected
    else:
        out,seal=read_release(label)
        keys=[k for k in seal['keys']if not selected or k in selected or k.split('/')[0]in selected]
    failures=[]
    for k in keys:
        try:
            h=base(k)
            if preview:
                src=D/'runs'/label[6:]/k/'plan.json';a=load(src);_,g,obs=read_scene(k,a);old=[];loc=D/'docs'/label/k;stamp=digest(src)
            else:
                a,g,obs=read_assembly(out,seal,k);old=old_assembly(k);loc=asset(k);stamp=seal['keys'][k]['assembly']
            work(k,h,g,obs,old,loc,stamp)
        except Exception as exc:print('FAIL',k,exc,traceback.format_exc());failures.append(k)
    need(not failures,failures)
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
