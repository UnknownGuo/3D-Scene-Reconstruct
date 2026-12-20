"""Connect measured separated lobes to a support in the same tree group.
One short coarse branch per unsupported lobe; no inferred ground or tree additions.
"""
from clockwork import *
from common import Scene,base,decode,groupfile
from geo import bird
from trees import combine,loft
from scipy.spatial import cKDTree
import trimesh as tm
import shutil,sys
def spur(a,b):
    # Work in the frame least parallel to the branch. This also supports horizontal stems.
    direction=b-a;direction=direction/np.linalg.norm(direction)
    x=np.eye(3)[np.argmin(abs(direction))];u=np.cross(x,direction);u/=np.linalg.norm(u)
    v=np.cross(direction,u)
    angle=np.arange(5)*np.pi*.4
    r=np.cos(angle)[:,None]*u+np.sin(angle)[:,None]*v
    return loft(np.stack([a+.061*r,b+.035*r]),[3,3])
def stems(v,p,n):
    z=v[p>0][:62*n].reshape(-1,62,3)
    base=np.stack([z[:,16:24].mean(1),z[:,34:40].mean(1),z[:,48:54].mean(1)],1)
    tips=z[:,[33,47,61]]
    return (base[:,:,None,:]+(tips-base)[:,:,None,:]*np.linspace(.08,.974,15)[None,None,:,None]).reshape(len(tips),-1,3)
def lobes(v,f,p):
    t=f[(p[f]==0).all(1)]
    a=tm.Trimesh(v,t,process=False);a.remove_unreferenced_vertices()
    assert a.is_volume
    return [b for b in a.split(only_watertight=False) if b.volume>0]
def touch(cells,centers):
    x=centers.reshape(-1,3)
    gap=[]
    for cell in cells:
        signed=tm.proximity.signed_distance(cell,x)
        gap.append(-signed.reshape(centers.shape[:-1]).max(1))
    return np.array(gap)
def connect(scene,dest):
    g,d=base(scene);block,_,h=bird(scene,['buildings','vehicles','levels'],g)
    floor=np.load(scene.work/'ground.npz')['grade'];layer=np.load(scene.work/'elevated.npz')['height']
    records=[];log=[]
    for m,v,f,p in decode(scene,'trees'):
        data={k:b for k,b in m.items()if k not in ('v0','nv','f0','nf')}
        items=[(v,f,p)];cells=lobes(v,f,p);xyz=stems(v,p,m['stem_count'])
        loss=touch(cells,xyz)
        # Include even small clear separations; existing tube radius is already >=3 cm.
        assignments=[(i,int(np.argmin(row)))for i,row in enumerate(loss)if np.min(row)>.03]
        for j,row in enumerate(loss.T):
            if row.min()>.03 and all(s!=j for _,s in assignments):assignments.append((int(np.argmin(row)),j))
        links=[]
        for i,j in assignments:
            cell=cells[i];where=xyz[j]
            q,dist,idx=tm.proximity.closest_point_naive(cell,where)
            found=False
            for k in np.argsort(dist):
                parent=where[k].astype('f8')
                if dist[k]>min(4.25,m['stems'][j]['reach']+1.):continue
                face=idx[k];cur=cell.triangles[face].mean(0)
                tip=.19*cur+.81*q[k]-.028*cell.face_normals[face]
                if tm.proximity.signed_distance(cell,tip[None])[0]<=.003:continue
                axis=tip-parent;length=np.linalg.norm(axis)
                if length>4.33 or length<.03:continue
                path=parent+axis*np.linspace(.0,1,18)[:,None]
                xy=path[:,:2]
                if not np.all(g.value(d['valid'],xy,False)):continue
                if np.any(g.value(floor,xy,np.inf)>.65*-1+path[:,2]):continue
                if np.any(g.value(block,xy,True)&(g.value(h,xy)>path[:,2]-.05)):continue
                if np.any(np.abs(g.value(layer,xy)-path[:,2])<.06):continue
                items.append(spur(parent,tip))
                links.append(dict(stem=j,crown=i,length=length))
                found=True;break
            if not found:links.append(dict(stem=j,crown=i,unresolved=True))
        data['support_links']=[x for x in links if 'length'in x]
        data['pending_lobes']=len(links)-len(data['support_links'])
        if links:log.append(dict(id=m['id'],links=links))
        if data['pending_lobes']:data['uncertain']=True
        records.append((data,*combine(items)))
    dest.mkdir(exist_ok=True)
    for f in scene.work.iterdir():
        if f.name not in ('trees.json','trees.npz') and f.is_file():shutil.copyfile(f,dest/f.name)
    scene.work=dest;groupfile(scene,'trees',records)
    dump(dest/'branch-check.json',log)
    print('groups',len(log),'links',sum('length'in s for x in log for s in x['links']),'unresolved',sum('length'not in s for x in log for s in x['links']))
if __name__=='__main__':
    s=Scene();s.work=V/'review'/sys.argv[1];connect(s,V/'review'/sys.argv[2])
