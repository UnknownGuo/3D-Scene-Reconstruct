"""Independent replay of every base surface, support rim and pair in both precisions."""
from overlap import *
def audit(root):
    rows=[]
    for site in SITES:
        objs=inventory(site,root);touch=scan(objs);need(not touch['intersections'],touch)
        t=Terrain(site)
        for k,q in objs.items():
            r=dict(site=site,id=k,seam=q['meta'].get('seam'),class0=q['meta']['subtype'])
            for mode,cast in [('f64',lambda x:x),('f32',f32)]:
                v=cast(q['v']);f=q['f'];q0=check(v,f)
                need(q0['ok'] and not q0['duplicate_positions'],(site,k,mode,q0))
                r[mode]=q0
                if q['meta']['subtype']not in ('canopy','building'):continue
                rims=[x for _,x,d in classify(v,f,t)if d['adjacent_to_low']and d['area']>1.e-7]
                rim=np.vstack(rims)
                ii,ss,xyz,terrain=breakpoints(v,rim,t)
                gap=xyz[:,2]-terrain
                r[mode].update(rim=len(rim),n=len(gap),max_gap=gap.max(),gap1cm=(gap>.01).sum(),max_embedded=(-gap).max())
                if gap.max()>.01:print('foot',site,k,mode,gap.max())
            rows.append(r)
        print(site,len(objs),'contact',len(touch['intersections']))
    return rows
if __name__=='__main__':
    root=M/sys.argv[1];r=audit(root/'base');save(root/'audit.json',r)
    print('n',len(r),'seams',sum(bool(i['seam'])for i in r))
    for k in ('f64','f32'):
        print(k,sum(t[k].get('gap1cm',0)for t in r),'max',max(t[k].get('max_gap',0)for t in r))
