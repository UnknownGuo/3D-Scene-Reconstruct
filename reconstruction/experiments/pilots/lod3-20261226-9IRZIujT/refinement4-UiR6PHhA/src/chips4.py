"""Metric primary-only observations of low-relief roof features in a separate workspace.
Read candidates frozen before development comparisons. No dependency on review data.
"""
from ownership4 import read_release,read_assembly,write
from physical4 import Surface,vertices
from registry4 import *
from rays4 import unit,left,length
from ridge_probe4 import ridges
import shapely as sh
import numpy as np
import cv2,itertools
cv2.setNumThreads(1)

def hypotheses(q,m,ext):
    groups=[];seen=[]
    for name in ['roof','discover','second']:
        filename=name+'.json';p=q/filename
        need(digest(p)==m['inputs'][filename],'changed roof observations')
        observations=load(p)['objects'];v=[]
        for index,o in enumerate(observations):
            if len(o.get('box',[]))!=4 or min(o['box'])<0 or max(o['box'])>1000:continue
            k=o['kind'];c=int(o['confidence']);nx=max(int(o.get('count',0)),int(o.get('cols',0)),int(o.get('rows',0)))
            if k not in ('skylight','window','vent'):continue
            a,b=np.asarray(o['box'],float).reshape(2,2)*ext/1000.
            size=b-a;mid=(a+b)/2
            if min(size)<=.033:continue
            item=dict(source=name,index=index,kind=k,confidence=c,box=[a,b],count=nx)
            if k=='vent':
                if nx<3:
                    if c>=42 and min(size)<.91 and max(size)<1.22:v.append(item)
                    continue
                if not (2.5<max(size)<36 and min(size)<1.48 and c>=42):continue
                item['role']='row'
            else:
                if c<45 or min(size)<.178 or max(size)>3.05 or max(size)>5*min(size):continue
                item['role']='light'
            seen.append(item)
        # Some providers return one hint per vent. Fit lines only for sets of four or more distinctive positions.
        if len(v)>=4:
            centers=np.array([np.mean(r['box'],0)for r in v]);proposals=[]
            for i,j in itertools.combinations(range(len(v)),2):
                diff=centers[j]-centers[i];axis=unit(diff)
                if length(diff)<2.38 or max(abs(axis))<.973:continue
                near=np.where(abs((centers-centers[i])@left(axis))<.24)[0]
                if len(near)<4:continue
                c0=centers[near];d=np.diff(np.sort(c0@axis))
                if np.min(d)<.5 or max(d)>np.median(d)*2.2:continue
                proposals.append((len(near),near))
            if proposals:
                n,ix=max(proposals,key=lambda o:o[0])
                b=np.vstack([v[i]['box'] for i in ix])
                seen.append(dict(kind='vent',source=name,index=[v[i]['index']for i in ix],
                    confidence=int(np.median([v[i]['confidence']for i in ix])),count=n,box=[b.min(0),b.max(0)],role='row'))
    for o in sorted(seen,key=lambda t:-t['confidence']):
        a,b=o['box'];center=(a+b)*.5
        for g in groups:
            if o['role']!=g['role']:continue
            x,y=g['hints'][0]['box'];inter=np.maximum(0,np.minimum(b,y)-np.maximum(a,x)).prod()
            if inter/min((b-a).prod(),(y-x).prod())<.35 and length(center-(x+y)*.5)>.26:continue
            g['hints'].append(o);break
        else:groups.append(dict(role=o['role'],hints=[o]))
    return groups
def new_grid(center,U,span,step):
    half=np.ceil(np.asarray(span)/step*.5).astype(int)
    return dict(center=center,U=U,half=half,step=step)
def grid(d):
    dx,dy=d['half'];u=np.array(d['U']);x=np.arange(-dx,dx+1)*d['step'];y=np.arange(-dy,dy+1)*d['step']
    return np.asarray(d['center'])+x[None,:,None]*u+y[:,None,None]*left(u)
def specs(k,m,h,parts):
    q=DATA/k
    need(digest(q/'ortho.json')==m['inputs']['ortho.json'],'reference map changed')
    for name,d in load(q/'input_lock.json')['files'].items():
        if name in ('source.json','surface.npz'):need(digest(q/name)==d,'metric surface drift')
    with np.load(q/'surface.npz')as msh:
        R=msh['R'];lo=msh['lo'];ext=np.array(msh['Z'].shape[::-1])*float(msh['step'])
    features=hypotheses(q,m,ext)
    for item in features:
        box=np.median([o['box']for o in item['hints']],0);a,b=box;size=b-a;c=R@((a+b)*.5+lo)
        isrow=item['role']=='row'
        rot=1 if isrow and size[1]>size[0]else 0
        U=R[:,rot]
        if rot:size=size[::-1]
        if isrow:want=[size[0]+.9,max(1.95,size[1]+.99)]
        else:want=size+np.maximum(.89,size*.52)
        item.update(new_grid(c,U,want,.024 if isrow else .018))
        item.update(nominal=size,heights=[.03,.16,.30]if isrow else [.065])
        cmax=max(o['confidence']for o in item['hints'])
        if isrow:
            if cmax<50 or max(size)<3.:item['deny']='weak or short row'
        elif not any(o['kind']=='skylight'for o in item['hints']):item['deny']='no explicit rooflight cue'
        elif cmax<70 and len(set(o['source']for o in item['hints']))<2:item['deny']='weak single prompt'
    foot=[]
    for o in parts:
        pts=np.vstack([vertices(p) for p in o['parts']])
        foot.append((o['id'],sh.convex_hull(sh.multipoints(pts[:,:2]))))
    for seg in ridges(h):
        a,b=seg['a'],seg['b'];U=unit(b[:2]-a[:2]);span=seg['length']
        d=new_grid((a+b)[:2]*.5,U,[span,1.08],max(.022,span/960))
        d.update(role='ridge',segment=seg,heights=[.04],hints=[])
        p=sh.LineString([a[:2],b[:2]]).buffer(.24,cap_style='flat')
        ids=[i for i,poly in foot if sh.intersects(p,poly)]
        if ids:d.update(deny='occupied corridor',overlap=ids)
        if span<2.42:d['deny']='too short'
        if min(seg['slopes'])<.20:d['deny']='very shallow crease'
        features.append(d)
    for j,r in enumerate(features):r['seq']=j
    return features
def choose(q,k,m,n=7):
    reg=load(q/'primary.json')
    need(reg['key']==k and digest(q/'primary.json')==m['inputs']['primary.json'] and reg['source']==digest(q/'input_lock.json'),'unregistered primary views')
    info=load(q/'source.json')
    need(info['role']=='modeling'and info['binding']['modeling_only'] and m['modeling_only']and not m['formal'],'photo role')
    shots=[t for t in reg['rows']if t['dir'][2]>.39]
    picked=[]
    while shots and len(picked)<n:
        def rating(t):
            gap=min([length(np.array(t['dir'])-w['dir'])for w in picked]or[1.])
            return (.4+t['dir'][2]**1.45)*min(1.,gap/.61)
        selected=max(shots,key=rating)
        if rating(selected)<.18:break
        shots.remove(selected);picked.append(selected)
    for row in picked:
        p=q/'primary'/row['file']
        need(row['name'] in info['receipts'] and row['source']==info['receipts'][row['name']] and views.get_role(row['name'])=='primary','forbidden role')
        need(digest(p)==row['sha'],'camera crop changed')
        with np.load(p)as f:yield row,dict(f)
def extract(C,xyz):
    h,w,_=xyz.shape;arr=xyz.reshape(-1,3);valid=np.isfinite(arr[:,2])
    uv,z=views.project(C,np.nan_to_num(arr));H,W=C['shape'];x,y=uv.T
    ok=valid&(x>=1)&(x<W-2)&(y>=1)&(y<H-2)&(z>1)
    xx=np.round(x[ok]).astype(int);yy=np.round(y[ok]).astype(int)
    depth=C['z'][yy,xx]
    ok[ok]=(depth<=0)|~np.isfinite(depth)|(depth>=z[ok]-.62)
    pix=cv2.remap(C['rgb'],uv.reshape(h,w,2).astype('f'),None,cv2.INTER_LINEAR)
    mask=ok.reshape(h,w);pix[~mask]=0
    return pix,mask
def prepare(k,m,h,objects,dst):
    q=DATA/k
    items=specs(k,m,h,objects)
    if not items:return [],[]
    ground=Surface(h)
    points={}
    for x in items:
        if 'deny'in x:continue
        xy=grid(x);p=xy.reshape(-1,2)
        z,_=ground.sample(p)
        xyz=np.c_[p,z].reshape(xy.shape[:2]+(3,))
        if np.isfinite(z).mean()<.55:
            x['deny']='little roof under proposal';continue
        points[x['seq']]=xyz
    if not points:return items,[]
    frames=[];pixels=defaultdict(list);masks=defaultdict(list)
    for row,C in choose(q,k,m):
        frames.append(dict(i=row['i'],dir=row['dir'],sha=row['sha']))
        for j,xyz in points.items():
            chips=[extract(C,xyz+np.r_[0.,0.,dz])for dz in items[j]['heights']]
            pixels[j].append([o[0]for o in chips]);masks[j].append([o[1]for o in chips])
    for j in points:
        if len(frames)<2:
            items[j]['deny']='insufficient viewing baselines';continue
        name=dst/('crop%03d.npz'%j)
        np.savez_compressed(name,pix=np.array(pixels[j]),valid=np.array(masks[j]))
        items[j].update(sha=digest(name),file=name.name)
    return items,frames
def run(label):
    src,seal=read_release(label);folder=D/'extra'/label;folder.mkdir(exist_ok=True,parents=True)
    summary=Counter();count=Counter();rows={}
    for num,(k,ref)in enumerate(seal['keys'].items()):
        dst=folder/k;dst.mkdir(exist_ok=True,parents=True)
        receipt=dst/'observations.json'
        if receipt.exists():
            a=load(receipt);need(a['record']==ref['assembly'],'old observations')
        else:
            m,h,objects=read_assembly(src,seal,k)
            items,frames=prepare(k,m,h,objects,dst)
            a=dict(key=k,record=ref['assembly'],frames=frames,items=items)
            write(receipt,a)
        rows[k]=digest(receipt)
        summary.update(t['role']for t in a['items']);count.update(t['role']for t in a['items']if 'file'in t)
        if num%15==0 or a['frames']:print(now(),num+1,k,len(a['frames']),dict(count),flush=True)
    write(folder/'index.json',dict(source=digest(src/'locked.json'),rows=rows,proposed=summary,prepared=count))
    print('CROPS',summary,count)
if __name__=='__main__':run(sys.argv[1])
