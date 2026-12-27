"""Compare trial and host on identical rays. Review rows are development modeling frames, never a sealed test."""
from survey import *
import math
from collections import Counter
def primitive(shape):
    if shape=='box':
        xy=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*.5
    else:
        a=np.arange(24)*np.pi/12;xy=np.c_[np.cos(a),np.sin(a)]*.5
    n=len(xy);v=np.r_[np.c_[xy,np.full(n,-.5)],np.c_[xy,np.full(n,.5)]];f=[]
    for i in range(1,n-1):f.extend([[0,i+1,i],[n,n+i,n+i+1]])
    for i in range(n):
        j=(i+1)%n;f.extend([[i,j,j+n],[i,j+n,i+n]])
    return v,np.array(f)
def mesh(objs):
    vs=[];fs=[];ids=[];off=0;shapes={k:primitive(k) for k in ['box','cylinder']}
    for i,o in enumerate(objs):
        for p in o['parts']:
            v,f=shapes[p['shape']];rot=np.array(p['rotation'])
            need(np.isfinite(rot).all() and np.allclose(rot.T@rot,np.eye(3),atol=1e-6) and np.linalg.det(rot)>.999,'bad rotation')
            need(min(p['size'])>0 and np.isfinite(p['pos']).all(),'bad dimensions')
            vs.append((v*p['size'])@rot.T+p['pos']);fs.append(f+off);ids.extend([i]*len(f));off+=len(v)
    return (np.vstack(vs),np.vstack(fs),np.array(ids)) if off else (np.empty((0,3)),np.empty((0,3),int),np.array([],int))
def describe(scores):
    if not scores:return dict(pixels=0,views=0)
    a,b=np.hstack(scores)
    return dict(pixels=len(a),views=len(scores),before30=np.mean(a<=.30),after30=np.mean(b<=.30),preMAE2=np.minimum(a,2.).mean(),postMAE2=np.minimum(b,2.).mean())
def demote(rec):
    return (rec['pixels']>=100 and rec['views']>=2 and rec['postMAE2']-rec['preMAE2']>.25 and rec['before30']-rec['after30']>.12)
def paint(im,ids,palette,base):
    rgb=im.copy();sel=ids>=0
    if sel.any():
        color=palette[ids[sel]%len(palette)]
        rgb[sel]=(.37*im[sel]+.63*color).astype('u1')
        borders=np.zeros(ids.shape,bool);borders[1:]|=ids[1:]!=ids[:-1];borders[:,1:]|=ids[:,1:]!=ids[:,:-1]
        rgb[borders&sel]=[216,255,247]
    return rgb
def alternate(obs):
    import copy
    alt=copy.deepcopy(obs)
    for o in alt:
        if o['kind'] in ('clerestory','window','door'):
            # Confine extrusions to a shallow frame if it improves the primary depth fit.
            parts=o['parts'];normal=np.array(parts[0]['rotation'])[:,2]
            if o['kind']=='clerestory':normal=np.array(o['evidence']['host']['normal'])
            # local Y is vertical, rotation Z points outwards
            if normal@(np.array(parts[-1]['pos'])-np.array(parts[0]['pos']))<0:normal=-normal
            origin=np.array(parts[0]['pos'])-.057*normal
            for p in parts:
                ctr=np.array(p['pos']);p['pos']=ctr-.76*((ctr-origin)@normal)*normal
                p['size'][2]*=.24
            o['evidence']['variant']='shallow_frame'
        if o['kind']=='pv_array':
            if any(t[1][2]-t[0][2]<.060 for t in o['contacts']):continue
            for p in o['parts']:
                if p['name']=='foot':continue
                if p['name']=='stand':
                    p['size'][2]-=.035;p['pos'][2]-=.0175
                else:p['pos'][2]-=.035
            for t in o['contacts']:t[1][2]-=.035
            o['evidence']['variant']='lower_racking'
    return alt
def equipment_risk(obj,rec):
    # Use the same mixed loss as the alternative search. Disable duplicated ducts
    # and units that add volume with no support for that change in primary depth.
    if obj['kind'] not in ('hvac','vent','tank','chimney','duct'):return False
    if not rec['pixels']:return True
    bad=rec['before30']-rec['after30']
    return bad>0 and rec['postMAE2']-rec['preMAE2']+.25*bad>0
def run(dst):
    meta=load(dst/'source.json');c,cam=setup(meta['site'],meta['bid'])
    need(meta['blend']==digest('model.blend') and meta['mesh']==digest('readback.npz') and meta['job']==digest('job.json'),'source drift')
    fit=load(dst/'fit3.json');obs=fit['objects'];v,f,m,t=pixelcheck.model('.',c)
    V,F,labels=mesh(obs);allfaces=np.vstack((f,F+len(v)));allv=np.vstack((v,V))
    alt=alternate(obs);VA,FA,la=mesh(alt)
    need(np.array_equal(F,FA) and np.array_equal(la,labels),'candidate lineage')
    altv=np.vstack((v,VA))
    luts=np.r_[np.full(len(f),-1),labels]
    metrics={};scores={};reports=[];active=np.ones(len(obs),bool);best=-1
    palette=np.array([[29,182,243],[234,154,50],[132,211,49],[224,106,197]],dtype='f')
    for phase in ['primary','review']:
        rows=[row for row in meta['framebook'] if row['role']==phase]
        per=[[] for o in obs];pairs=[];kept=[]
        compare=np.zeros((len(obs),2));alternates=[[]for _ in obs]
        for row in rows:
            name=row['name'];C=cam.cams[name].copy()
            need(cam.index[name]==row['i'] and views.get_role(name)==phase,'inconsistent reprojected frame')
            x,y,b,r=map(int,row['crop']);C['shape']=(r-y,b-x);C['K']=C['K'].copy();C['K'][:2,2]-=[x,y]
            d=cam.depth(name)[y:r,x:b];before,_=pixelcheck.render(C,v,f);after,ids=pixelcheck.render(C,allv,allfaces)
            ids=np.where(ids>=0,luts[ids],-1)
            trial,other=pixelcheck.render(C,altv,allfaces)
            other=np.where(other>=0,luts[other],-1)
            owner=np.where(ids>=0,ids,other)
            common=(owner>=0)&(d>0)&np.isfinite(d)
            if phase=='primary':
                for k,surf in enumerate((after,trial)):
                    loss=np.minimum(2.,np.abs(surf[common]-d[common]))
                    compare[:,k]+=np.bincount(owner[common],weights=loss+.25*(loss>.30),minlength=len(obs))
            else:
                current,visible=pixelcheck.render(C,accepted_v,allfaces)
                after=current
                ids=np.where(visible>=0,luts[visible],-1)
            sel=common
            ids=np.where(ids>=0,ids,owner)
            ii=owner[sel];a=np.abs(before[sel]-d[sel]);g=np.abs(after[sel]-d[sel])
            alt_err=np.abs(trial[sel]-d[sel])
            for i in np.unique(ii):
                per[i].append(np.vstack([a[ii==i],g[ii==i]]))
                alternates[i].append(np.vstack([a[ii==i],alt_err[ii==i]]))
            if len(a):pairs.append(np.vstack((a,g)))
            if phase=='review':
                if (~active).any():
                    mask=np.r_[np.ones(len(f),bool),active[labels]]
                    post,_=pixelcheck.render(C,accepted_v,allfaces[mask])
                else:post=after
                if len(a):kept.append(np.vstack([a,np.abs(post[sel]-d[sel])]))
                merit=(np.count_nonzero(sel)+1)**.6*(len(np.unique(ii))+1)**.7
                if merit>best:
                    best=merit;im=cam.image(name)[y:r,x:b];display=np.where(visible>=0,luts[visible],-1);display[~np.isin(display,np.where(active)[0])]=-1;out=paint(im,display,palette,before)
                    cv2.imwrite(str(dst/'photo.jpg'),im,[cv2.IMWRITE_JPEG_QUALITY,95]);cv2.imwrite(str(dst/'overlay.png'),out)
                    np.savez(dst/'camera.npz',**C);chosen=row['i']
            reports.append(dict(frame=row['i'],phase=phase,metrics=describe([np.vstack([a,g])]if len(a)else [])))
        for i,o in enumerate(obs):
            s=describe(per[i]);o[phase]=s
            if phase=='primary':
                if compare[i,1]+1e-5<compare[i,0] and 'variant' in alt[i]['evidence']:
                    o['initial_primary']=s;s=describe(alternates[i]);o[phase]=s
                active[i]=not demote(s) and not equipment_risk(o,s)
                o['active']=bool(active[i]);o['state']='regression' if not active[i] else ('insufficient_depth' if s['views']<2 or s['pixels']<100 else 'development')
        if phase=='primary':
            for i,(l0,l1) in enumerate(compare):
                selected=bool(l1+1e-5<l0 and 'variant' in alt[i]['evidence'])
                if selected:
                    obs[i]['parts']=alt[i]['parts'];obs[i]['contacts']=alt[i]['contacts'];obs[i]['evidence']=alt[i]['evidence']
                obs[i]['choice']=dict(cost=[l0,l1],alternate=selected,criterion='primary: sum min(2,abs(z error)) + 0.25 per >30cm')
            accepted_v=np.vstack((v,mesh(obs)[0]))
        scores['initial_primary' if phase=='primary' else phase]=describe(pairs)
        if phase=='review':scores['retained']=describe(kept)
    need(best>=0,'no modeling-only review position')
    result=dict(scores=scores,frames=reports,selected=chosen,role='development modeling images only',all_objects=len(obs),kept=int(active.sum()),kinds=Counter(o['kind']for o in obs if o['active']),parts=sum(len(o['parts'])for o in obs if o['active']),deferred=len(fit['rejected']),source_hash=digest('model.blend'),independent_acceptance=False)
    save(dst/'metrics.json',result);save(dst/'assembly.json',fit);from receipts import split
    pri,review=split(meta['framebook'],cam.receipts)
    save(dst/'fit_depth_sources.json',pri);save(dst/'review_sources.json',review)
    print(dst.name,clean(result['kinds']),clean(scores['retained']),flush=True)
if __name__=='__main__':run(Path(sys.argv[1]).resolve())
