"""Recover measured elevated surfaces as single sheets. Do not extrude undersides."""
from clockwork import *
from common import Scene,Grid,base,groupfile,tile_name
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy import ndimage as ndi
from terrain import interior
from shapely.geometry import shape
import sys
def join_cells(mask,z,tolerance):
    rows,cols=np.nonzero(mask); lab=np.zeros(mask.shape,'i4')
    if not len(rows):return lab
    lab[rows,cols]=np.arange(1,len(rows)+1)
    edges=[]
    for dy,dx in [(1,0),(0,1)]:
        m=(rows+dy<mask.shape[0])&(cols+dx<mask.shape[1])
        a=rows[m];b=cols[m];x=lab[a+dy,b+dx]
        ok=(x>0)&(abs(z[a,b]-z[a+dy,b+dx])<=tolerance)
        edges.append((lab[a[ok],b[ok]]-1,x[ok]-1))
    u,v=[np.concatenate(k) for k in zip(*edges)]
    n=len(rows)
    _,c=connected_components(csr_matrix((np.ones(len(u),'u1'),(u,v)),shape=(n,n)),directed=False)
    lab[rows,cols]=c+1
    return lab
def patch(g,r,c,z):
    # Adjacent cells share a corner. No triangles across absent cells.
    e=(r*(g.w+1)+c)[:,None]+np.array([0,1,g.w+2,g.w+1])
    ix,j=np.unique(e.ravel(),return_inverse=True)
    zt=np.bincount(j,np.repeat(z,4))/np.bincount(j)
    xy=g.xy(ix//(g.w+1)-.5,ix%(g.w+1)-.5)
    faces=j.reshape(-1,4)[:,[0,1,2,0,2,3]].reshape(-1,3)
    return np.c_[xy,zt],faces
def recover(stage):
    s=Scene();g,d=base(s);aux=np.load(wk/'support.npz');h=aux['mean'];n=aux['n'];sig=aux['std']
    region=d['e']&d['valid'];bld=interior(g,[shape(x['poly']) for x in get(before/'footprints.json')])
    old=np.load(before/'floor.npz')['z']
    dz=h-d['terrain'];ok=region&~bld&(n>=3)&(sig<.225)&(dz>2.45)&(dz<11.5)&(~np.isfinite(old)|(h-old>1.25))
    if stage=='pilot':
        cells=get(V/stage/'tiles.json')
        take=np.zeros(g.shape,bool)
        for k in cells:
            x,y=k['xyz'][:2];r,c=g.rc([x,y]);st=round(16/g.s)
            take[max(0,r-st):r+st,max(0,c-st):c+st]=1
        ok&=take
    labels=join_cells(ok,h,.39);out=[];field=np.zeros(g.shape,'i4');heights=np.full(g.shape,np.nan,'f4')
    low=aux['low'];votes=aux['high'];upp=d['up'];nd=0
    for j,sl in enumerate(ndi.find_objects(labels),1):
        if sl is None:continue
        rr,cc=np.nonzero(labels[sl]==j)
        if len(rr)*g.s**2<10:continue
        rr+=sl[0].start;cc+=sl[1].start
        r,c=rr,cc
        z=h[r,c];zraw=d['top'][r,c];code=d['label'][r,c]
        support=np.mean((abs(z-zraw)<.55)&(upp[r,c]>.75))
        dense=np.mean(n[r,c]>=6)
        lam=float(np.median(sig[r,c]))
        xy=g.xy(r,c);ctr=np.mean(xy,0);form=cv2.minAreaRect(xy.astype('f4'))
        L,W=sorted(np.array(form[1])+g.s,reverse=True)
        area=len(r)*g.s**2;fill=area/(L*W)
        if support<.40 or dense<.30 or lam>.155 or W<1.35 or fill<.15:continue
        if area<22 and (support<.76 or dense<.62 or fill<.46):continue
        if (code==3).mean()>.74 and lam>.08:continue
        # Median-in-band smoothing with no added footprint cells.
        flat=np.sum((code==2)|(code==5)|(code==4))/len(code)
        below=float((low[r,c]>=3).mean())
        kind='platform' if flat>=.55 and below<.16 else 'cover' if (L/max(1,W)>2.4 or below>.15) else 'elevated'
        cat=2 if kind=='platform' else 1
        verts,faces=patch(g,r,c,z)
        ident=len(out)+1
        t=dict(id='H%04d'%ident,tile=tile_name(ctr,s.config['tile_m']),cat=cat,xy=ctr,kind=kind,in_core=bool(g.value(d['core'],ctr,False)),area=area,
          points=int(n[r,c].sum()),height=float(np.median(dz[r,c])),top=float(np.median(z)),vertical_p90=float(np.percentile(abs(z-zraw),90)),flatness=lam,
          support=float(support),below=below,fill=fill,uncertain=True,origin='horizontal_train_points',open_below=True)
        out.append((t,verts,faces,None));field[r,c]=ident;heights[r,c]=z
    dest=wk if stage!='pilot' else V/stage
    s.work=dest;groupfile(s,'levels',out)
    assert not np.any((field>0)&~region)
    np.savez(dest/'elevated.npz',id=field,height=heights)
    print('levels',len(out),'m2',np.count_nonzero(field)*g.s**2,'range',np.nanpercentile(heights,[1,50,99]))
    return out
if __name__=='__main__':recover(sys.argv[1])
