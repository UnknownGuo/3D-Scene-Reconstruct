"""Metric grid proposals, pilot and production share the same cells and view selector."""
from clockwork import *
from common import Grid,Scene,base
from geo import bird
from scipy import ndimage as nd
from collections import defaultdict
step=32
def height_evidence(s):
    g,d=base(s);s.work=before
    m,k,top=bird(s,['terrain','buildings','trees','vehicles'],g)
    fg=np.load(before/'floor.npz')['z']
    cl=np.load(before/'cloud.npz');cnt=cl['cnt'];mx=cl['maxz']
    valid=d['valid']&d['e']
    ht=d['height'];h=mx-d['terrain'];ground=np.isin(k,[0,2,4,5,6,255])
    supported=valid&(cnt>=3)&(abs(h-ht)<1.0)
    # Blank, underbuilt and misattributed regions. Keep the top and lower evidence separate.
    high=supported&(ht>=.50)&(ht<=8)&(ground|((k==3)&(d['label']!=3)&(d['up']>.84)))
    partial=valid&ground&(cnt>=3)&(h>=.60)&(h<5)&(ht>-.35)&(ht<5.)
    under=(high|partial)&(~np.isfinite(top)|(top<d['top']-.40)|(k==3)|(h>ht+.33))
    missing=high&~m
    excess=valid&np.isin(k,[1,3])&supported&((top-d['top'])>2)
    # Candidate support in both directions. The second one leads to visibility checks, not automatic deletion.
    z=np.where(np.isfinite(top),top,d['terrain'])
    np.savez(wk/'evidence2.npz',k=k,z=z,high=high,partial=partial,under=under,miss=missing,excess=excess,available=valid)
    return g,d,np.load(wk/'evidence2.npz')
def cellkeys(g,msk):
    xy=g.centers(msk);ix=np.floor(xy/step).astype(int)
    keys,n=np.unique(ix,axis=0,return_counts=True)
    return {tuple(k):int(v) for k,v in zip(keys,n)}
def views(tiles,nv=4,margin=6):
    cen=np.array([i['xyz'] for i in tiles]);allk=defaultdict(list)
    delta=(step/2+margin)*np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0],[0,0,0]])
    for key,c in cams.items():
        uv,z=proj((cen[:,None,:]+delta).reshape(-1,3),c)
        uv=uv.reshape(-1,5,2)
        z=z.reshape(-1,5)
        w,h=c['w'],c['h'];mn=uv[:,:4].min(1);mx=uv[:,:4].max(1);wh=mx-mn
        overlap=np.maximum(0,np.minimum([w,h],mx)-np.maximum([0,0],mn))
        frac=np.prod(overlap/np.maximum(wh,1),axis=1)
        dim=np.linalg.norm(uv[:,4]/[w,h]-.5,axis=1)
        direction=c['C']-cen;dist=np.linalg.norm(direction,axis=1);co=direction[:,2]/dist
        ok=(z.min(1)>0)&(frac>=.67)&(co>.48)&(dim<.61)
        qual=(frac*.65+co*.55-dim*.4-wh.max(1)*.00001+np.clip(wh.min(1)/2500,0,1)*.27-(dist/230)*.21)
        for j in np.flatnonzero(ok):
            rect=np.r_[np.maximum(mn[j],0),np.minimum([w,h],mx[j])].round().astype(int)
            allk[j].append((int(key),rect,float(qual[j]),direction[j]/dist[j],c['file'].split('/')[0]))
    for j,t in enumerate(tiles):
        cands=allk[j];use=[]
        while len(use)<nv and cands:
            def score(x):
                if not use:return x[2]
                angular=min(np.linalg.norm(x[3]-a[3]) for a in use)
                flight=x[4] not in [a[4] for a in use]
                return x[2]+.32*angular+.09*flight
            ix=max(range(len(cands)),key=lambda i:score(cands[i]));use.append(cands.pop(ix))
        t['views']=[dict(gi=k,rect=r,quality=x) for k,r,x,_,_ in use]
    return tiles
def proposals(g,d,a,centres=None):
    tiles=[];h=d['height'];e=a['available']
    cells=cellkeys(g,e)
    low=cellkeys(g,a['under']&(h<3.8))
    upper=cellkeys(g,a['high']&(h>=2.4))
    over=cellkeys(g,a['excess'])
    cars=cellkeys(g,e&((a['k']==7)|(d['cars']>0)))
    water=cellkeys(g,e&((a['k']==6)|(d['label']==6)))
    near=np.floor(np.array(centres)/100)*100+50 if centres else None
    for ij,n in cells.items():
        x,y=(np.array(ij)+.5)*step
        if near is not None and np.max(abs(near-[x,y]),1).min()>=50+step/2:continue
        r,c=g.rc([x,y]);k=int(step/2/g.s);sl=np.s_[max(0,r-k):r+k,max(0,c-k):c+k]
        z=d['terrain'][sl][e[sl]]
        if len(z)==0:continue
        t=dict(id='%+03d_%+03d'%ij,xyz=[x,y,float(np.nanmedian(z)+1)],n=n,low=low.get(ij,0),upper=upper.get(ij,0),over=over.get(ij,0),cars=cars.get(ij,0),water=water.get(ij,0))
        t['inspect']=t['low']>=8 or t['cars']>=3
        tiles.append(t)
    return views(tiles)
def main(stage):
    s=Scene()
    if not (wk/'evidence2.npz').exists():g,d,a=height_evidence(s)
    else:g,d=base(s);a=np.load(wk/'evidence2.npz')
    root=V/stage; anchors=list(get(root/'plan.json')['anchors'].values()) if stage=='pilot' else None
    tiles=proposals(g,d,a,anchors)
    dump(root/'tiles.json',tiles)
    print(stage,len(tiles),'inspect',sum(x['inspect'] for x in tiles),'total views',sum(len(x['views']) for x in tiles))
    print('area',[(k,np.count_nonzero(a[k])*g.s**2) for k in ['high','under','miss','excess']])
    for t in tiles[:6]:print(t['id'],t['low'],t['cars'],[a['gi'] for a in t['views']])
if __name__=='__main__':
    import sys
    main(sys.argv[1])
