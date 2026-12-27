"""Partition all original base stations without deleting elevated overhangs. Not a contact pass."""
from core import *
from rtmodel import readmesh,digest,FACETS
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

def audit(s):
 d=Path('assembled_d5',s);src=Path('../integrated',s,'rt');rt=d/'welded/rt';m=load(rt/'manifest.json');prior={x['id']:x for x in load(src/'manifest.json')['objects']};z=np.load(d/'wall_contacts.npz');idx=z['id'];gap=z['gap'];base=z['base'];req(np.isfinite(gap).all(),'no data');out=[];bank=np.memmap(src/'faces.bin',mode='r',dtype=FACETS)
 for x in m['objects']:
  if x['kind']!='building':continue
  k=x['id'];o=prior[k];v,f=readmesh(rt/x['mesh']);req(digest(v)==x['xyz_sha256']==o['xyz_sha256'] and digest(f)==x['tri_sha256']==o['tri_sha256'],'footprint changed');edge=coo_matrix((np.ones(f.size),(f.ravel(),np.roll(f,1,axis=1).ravel())),shape=(len(v),len(v)));n,part=connected_components(edge,directed=False);req(len(np.unique(part[np.unique(f)]))==1,'several components');seen=idx==k;delta=gap[seen];pts=base[seen];req(len(pts)>0,'no support tests');t=bank[o['face_start']:o['face_start']+len(f)];b=f[t['role']==m['roles'].index('base')];zmin=float(v[b,2].min());elev=pts[:,2]-zmin;ok=delta>.005
  out.append(dict(id=k,n=len(delta),min=float(delta.min()),max=float(delta.max()),over=int(ok.sum()),near_lowest_m5=int((ok&(elev<=.005)).sum()),higher=int((ok&(elev>.005)).sum()),all_above=bool(ok.all()),worst_xyz=pts[delta.argmax()].tolist(),relative_z=float(elev[delta.argmax()])))
 dest=Path('audit/bases5',s+'.json');dest.parent.mkdir(parents=True,exist_ok=True);save(dest,dict(mesh=sha(rt/'manifest.json'),contact=sha(d/'wall_contacts.npz'),n=len(idx),code=sha(__file__),scope='All original base stations, no exemption. Distance to lowest vertex of same connected building only a diagnostic. Positive means above terrain, not proof of unsupported structure.',components=out));print(s,len(out),sum(q['over'] for q in out),sum(q['near_lowest_m5']for q in out),sum(q['all_above']for q in out))
if __name__=='__main__':
 for s in sites:audit(s)
