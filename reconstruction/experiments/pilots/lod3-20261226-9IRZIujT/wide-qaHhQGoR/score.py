from measure_refined import *
from pathlib import Path
import sys,os
def view_score(q):
    s=load(q/'source.json');c,cam=setup(s['site'],s['bid'])
    need(s['mesh']==digest('readback.npz') and s['blend']==digest('model.blend'),'changed host')
    v,f,m,t=pixelcheck.model('.',c,preview=True)
    np.savez(q/'visible.npz',v=v,f=f,mat=m)
    raw=load(q/'fit3.json')['objects'];final=load(q/'assembly.json')['objects']
    need([r['id'] for r in raw]==[o['id']for o in final],'lineage')
    active=[o for o in final if o['active']]
    def combined(objects):
        V,F,L=mesh(objects)
        return np.vstack((v,V)),np.vstack((f,F+len(v))),np.r_[np.full(len(f),-1),L]
    initial=combined(raw);alt=combined(alternate(raw));current=combined(active)
    score=load(q/'metrics.json');pairs=[];changed=[];byframe=[]
    palette=np.array([[29,182,243],[234,154,50],[132,211,49],[224,106,197]],dtype='f')
    refs=load(q/'review_sources.json')
    for row in s['framebook']:
        if row['role']!='review':continue
        n=row['name'];C=cam.cams[n].copy()
        need(cam.index[n]==row['i'] and views.get_role(n)=='review' and n in refs,'unexpected view')
        x,y,b,r=map(int,row['crop']);C['shape']=(r-y,b-x);C['K']=C['K'].copy();C['K'][:2,2]-=[x,y]
        d=cam.depth(n)[y:r,x:b]
        pre,_=pixelcheck.render(C,v,f)
        _,i=pixelcheck.render(C,*initial[:2]);_,j=pixelcheck.render(C,*alt[:2])
        post,ii=pixelcheck.render(C,*current[:2])
        mask=((i>=len(f))|(j>=len(f)))&(d>0)&np.isfinite(d)
        a,b1=np.abs(pre[mask]-d[mask]),np.abs(post[mask]-d[mask])
        if len(a):pairs.append(np.vstack((a,b1)))
        sel=(ii>=len(f))&(d>0)&np.isfinite(d)
        if sel.any():changed.append(np.vstack((np.abs(pre[sel]-d[sel]),np.abs(post[sel]-d[sel]))))
        byframe.append(dict(i=row['i'],pixels=int(mask.sum()),visible_pixels=int(sel.sum())))
        if row['i']==score['selected']:
            im=cam.image(n)[y:r,x:b];ids=np.where(ii>=0,current[2][ii],-1)
            if not cv2.imwrite(str(q/'visible_overlay.png'),paint(im,ids,palette,pre)): raise RuntimeError('projection')
            assert np.allclose(C['K'],np.load(q/'camera.npz')['K'])
    for k,r in cam.receipts.items():
        for attr,h in r.items():need(refs[k][attr]==h,'view receipt drift')
    out=dict(host='wall+roof',score=describe(pairs),active_only=describe(changed),frames=byframe,formal=False)
    save(q/'visible_score.json',out)
    print(q,'visible',out['score'],flush=True)
if __name__=='__main__':
    q=Path(sys.argv[1]).resolve()
    if not (q/'metrics.json').exists():run(q)
    view_score(q)
