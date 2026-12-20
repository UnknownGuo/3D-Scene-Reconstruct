"""Re-evaluate vegetation and the edges of horizontal surfaces with independent evidence."""
from clockwork import *
from common import Scene,Grid,decode,groupfile
from space import Evidence
from scipy.ndimage import distance_transform_edt
from levels import patch
def refine(dest):
    sp=Evidence();g=sp.g;s=Scene();s.work=V/'review/assembledA/original'
    e=np.load(s.work/'elevated.npz');h=e['height'];lab=e['id'];q=np.load(wk/'plant-check.npz')
    col=q['zone'];t=[];removed=[]
    for meta,v,f,flags in decode(s,'trees'):
        a,b,c,green,vivid,up,slab=col[meta['zone']]/max(1,col[meta['zone'],0])
        m={k:u for k,u in meta.items() if k not in ['v0','nv','f0','nf']}
        m.update(plant_colour=c,plant_clear=vivid,slab=slab)
        # Upper flat parts that generated foliage only due to nearby green pixels.
        if m['support']<.12 and slab>.40 and vivid<.04 and up>.4:
            removed.append(dict(id=m['id'],support=m['support'],slab=slab,green=vivid,stem=m['stem_count']))
            continue
        t.append((m,v,f,flags))
    surf=[];changed=[]
    for i,m in enumerate(get(s.work/'levels.json'),1):
        r,c=np.nonzero(lab==i)
        xy=g.xy(r,c);q=sp.at(np.c_[xy,h[r,c]])
        n,air,angle,full=q.T
        # Avoid introducing a closed cap through an opening, even when a nearby
        # slab supplied interpolated heights. Keep measured returns along edges.
        trim=(air>np.maximum(8,3*n))&(angle>=2)&(full>=3)
        if trim.sum() and (~trim).sum()>=16:
            changed.append(dict(id=m['id'],area=trim.sum()*.25))
            lab[r[trim],c[trim]]=0;h[r[trim],c[trim]]=np.nan
            r,c=r[~trim],c[~trim]
        v,f=patch(g,r,c,h[r,c]);mm={k:v for k,v in m.items() if k not in ('v0','nv','f0','nf')}
        mm.update(area=len(r)*g.s*g.s,initial_area=m['area'],xy=g.xy(r,c).mean(0))
        surf.append((mm,v,f,None))
    s.work=dest;dest.mkdir(exist_ok=True,parents=True)
    groupfile(s,'trees',t);groupfile(s,'levels',surf)
    np.savez(dest/'elevated.npz',height=h,id=lab)
    dump(dest/'trim_review.json',dict(slab_trees=removed,levels=changed))
    print('affected plants',[p['id']for p in removed],'edge areas',len(changed),sum(a['area'] for a in changed))
if __name__=='__main__':refine(V/'review/cleaner')
