"""Isolated before/after in the same camera. Sourced from final PLY and deployed labels."""
from core import *
from rtmodel import FACETS,readmesh,digest
import sys,ctypes as ct,cv2,math
here=Path(__file__).resolve().parent
folder=here/'individual'
release=P/'outputs/release'
fn=ct.CDLL(str(P/'work/raster.so')).render
fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*4;fn.restype=None
cv2.setNumThreads(1)
W,H=1440,960
def get(root,rec):
    v,f=readmesh(root/rec['mesh'])
    a=np.memmap(root/'faces.bin',mode='r',dtype=FACETS,offset=rec['face_start']*FACETS.itemsize,shape=(rec['faces'],))
    req(digest(v)==rec['xyz_sha256']and digest(f)==rec['tri_sha256']and digest(a)==rec['face_labels_sha256'],'invalid report asset')
    return v.astype(float),np.ascontiguousarray(f,'i4'),a
def frame(data):
    pts=np.concatenate([q[0]for q in data])
    # Aim across the long principal footprint extent with a small oblique turn.
    h=cv2.minAreaRect(pts[:,:2].astype('f4'));theta=np.deg2rad(h[2]+(90 if h[1][0]<h[1][1]else 0))
    theta=(theta+np.pi/2)%np.pi-np.pi/2+np.deg2rad(25)
    c,s=np.cos(theta),np.sin(theta)
    el=np.deg2rad(39)
    eye=np.array([s*np.cos(el),-c*np.cos(el),np.sin(el)])
    dx=np.array([c,s,0]);dy=np.cross(dx,eye)
    rot=np.stack([dx,dy,eye],axis=1)
    xx=pts@rot
    zoom=min(W/np.ptp(xx[:,0]),H/np.ptp(xx[:,1]))*.86
    offset=np.array([W/2,H/2,0])-zoom*(xx.max(0)+xx.min(0))/2
    return zoom,rot,offset
def image(data,fr,roles,stem):
    zoom,rot,offset=fr
    v,f,a=data;p=np.ascontiguousarray(v@rot*zoom+offset,'f8')
    z=np.empty((H,W),np.float32);idx=np.empty((H,W),'i4')
    fn(W,H,len(f),p.ctypes.data,f.ctypes.data,z.ctypes.data,idx.ctypes.data)
    ok=idx>=0
    req(ok.sum()>1000 and not ok[:,[0,-1]].any()and not ok[[0,-1],:].any(),'empty or clipped render')
    disp=z.copy();disp[~ok]=-100000
    depth=cv2.dilate(disp,np.ones((3,3),'u1'))-disp
    contours=(depth>7)&ok
    points=v[f];normal=np.cross(points[:,1]-points[:,0],points[:,2]-points[:,0])
    normal/=np.linalg.norm(normal,axis=1)[:,None]
    # Pair of broad directional lights, no fabricated texture.
    light=rot@np.array([-.56,-.53,.64])
    power=np.clip(.74+.23*(normal@light)+.13*normal[:,2],.52,1.11)[:,None]
    color={'roof':'ca8b64','arch':'c98158','skylight':'efd9a0','parapet':'e4ac75','tower':'d0ab72','dormer':'e7b368','wall':'eae4d6','step':'e5dece','base':'a6a79f','pillar':'d5cbb3','passage':'e4d7bc'}
    def pal(seq):return np.array([list(bytes.fromhex(x))for x in seq],float)
    vals=pal([color.get(k,'e0cbb1') for k in roles])[a['role']]
    evidence=pal(['13b7a1','396ee5','ed9a28','92999b'])[a['evidence']]
    ids=idx.clip(0);surface=(normal@np.array([.4,.3,.6])+1)
    results={}
    for key,arr in [('parts',vals),('support',evidence)]:
        shaded=np.clip(power*arr,0,255).astype('u1')
        photo=shaded[ids]
        photo[contours]=(photo[contours]*.71).astype('u1')
        bg=np.array([246,247,242],'u1')
        photo[~ok]=bg
        photo=cv2.resize(photo[:,:,::-1],(W//2,H//2),interpolation=cv2.INTER_AREA)
        filename=stem+'_'+key+'.webp';dest=folder/filename
        req(cv2.imwrite(str(dest),photo,[cv2.IMWRITE_WEBP_QUALITY,90])and cv2.imread(str(dest)).shape==(H//2,W//2,3),'bad webp')
        results[key]=sha(dest)
    return results
def main():
    folder.mkdir(exist_ok=True)
    results={}
    for site in sys.argv[1:]or sites:
        ds=[release/n/site/'rt'for n in ('stage1','stage2')]
        m=[load(d/'manifest.json')for d in ds]
        books=[{r['id']:r for r in a['objects']if r['kind']=='building'}for a in m]
        req(books[0].keys()==books[1].keys(),'shape IDs')
        for i,ident in enumerate(books[0]):
            dataset=[get(d,b[ident])for d,b in zip(ds,books)]
            fr=frame(dataset);name=site+'_'+ident
            info=dict(scale_m_per_px=2/fr[0],orientation=fr[1],images={},evidence=[])
            for j,x in enumerate(dataset):
                info['images'][str(j+1)]=image(x,fr,m[j]['roles'],name+'_'+str(j+1))
                info['evidence'].append(books[j][ident]['evidence']['area_fraction'])
            if ident not in m[1]['building_updates']:req(info['images']['1']==info['images']['2'],'unexplained change')
            results[name]=info
        print(site,len(books[0]),len(results),flush=True)
    save(P/'qa/release'/('individual.json'if len(sys.argv)==1 else 'small_render.json'),results)
if __name__=='__main__':main()
