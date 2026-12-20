from land import *
from clockwork import loc
from plyfile import PlyData
root=Path('closure');cd=root/'checks'
def context():
 a=inputs();d=a['d'];g=a['g'];b=Path('browse/work/A')
 floor=np.load(b/'ground.npz')['domain'];obj=np.load(b/'map.npz')['object']
 eligible=d['e']&~floor&~a['f']['building']
 return a,eligible,eligible&~obj
def process():
 a,holes,visible=context();g=a['g'];d=a['d'];z=d['terrain']
 receipt=get(loc('cloud').with_suffix('.json'));M=np.array(ev['matrix']);assert np.allclose(M,receipt['matrix'])
 count=np.zeros(g.shape,'i4');near=count.copy();lower=count.copy();mid=count.copy();groups=count.copy();highest=np.full(g.shape,-np.inf,'f');lowest=-highest
 index=np.zeros(g.shape,'i4');index[holes]=np.arange(holes.sum())
 records=[];alln=0
 for idx,f in enumerate(receipt['inputs']):
    assert sha(f['path'])==f['sha256']
    v=PlyData.read(f['path'])['vertex'].data;assert len(v)==f['total'];alln+=len(v)
    for offset in range(0,len(v),1000000):
        t=v[offset:offset+1000000]
        pts=(np.stack([t[k] for k in 'xyz'],1)@M[:3,:3].T+M[:3,3]).astype('f4')
        rc=g.rc(pts[:,:2]);sel=np.flatnonzero(g.valid(rc));sel=sel[holes[tuple(rc[sel].T)]]
        r,c=rc[sel].T;xyz=pts[sel];height=xyz[:,2]-z[r,c];normal=abs(t['nz'][sel])
        ok=np.isfinite(height)
        np.add.at(count,(r,c),1);np.minimum.at(lowest,(r,c),height);np.maximum.at(highest,(r,c),height)
        np.add.at(mid,(r,c),abs(height)<=.72)
        ok&=(abs(height)<=.72)&(normal>.68)
        np.add.at(near,(r[ok],c[ok]),1); np.bitwise_or.at(groups,(r[ok],c[ok]),1<<idx)
        q=(abs(height)<4)&(normal>.68)
        np.add.at(lower,(r[q],c[q]),1)
        if q.any():records.append(np.c_[index[r[q],c[q]],height[q],normal[q],np.full(q.sum(),idx)])
    print('batch',idx,len(v),count.sum())
 np.savez(cd/'raw.npz',count=count,near=near,mid=mid,lo=lowest,hi=highest,lower=lower,groups=groups,total=alln,samples=np.vstack(records))
 summary()
def summary():
 a,holes,visible=context();q=np.load(cd/'raw.npz');d=a['d'];n=q['count'];gr=q['near'];mask=np.load(before/'cloud.npz')['cnt']
 print('raw points',q['total'])
 for name,m in [('all',holes),('visible',visible),('inside',visible&a['enclosed']),('exterior',visible&~a['enclosed']&d['valid']),('no surface',visible&~d['valid']),('under',holes&~visible),('core',visible&d['core'])]:
    print(name,m.sum()/4,'none',(m&(n==0)).sum()/4,'high',(m&(q['lo']>2.5)&(n>0)).sum()/4,'near', (m&(gr>0)).sum()/4,'flat3', (m&(gr>=3)).sum()/4,'other',(m&(n>0)&(q['lo']<=2.5)&(gr==0)).sum()/4,'filtered',(m&(mask==0)&(n>0)).sum()/4)
if __name__=='__main__':process()
