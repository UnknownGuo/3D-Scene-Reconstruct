"""Read-only post-export gates on real V3 faces, not only proposal rasters."""
from land import *
from airspace import Evidence
from geo import bird
from common import Scene,decode
from structure import seams
from membrane import test as membrane_test
from pilot3 import controls
from itertools import islice
def verify():
    controls()
    s=Scene();b=s.work;z2=np.load(wk/'floor.npz')['z']
    data=inputs();g=data['g'];e=data['d']['e'];v=data['d']['valid']
    pos=np.load(b/'provenance.npz');src=pos['source'];changed=np.isin(src,[2,3])
    floor=np.load(b/'ground.npz')
    assert np.array_equal(changed|data['f']['domain'],floor['domain'])
    assert not (changed&(~v|data['exterior']|data['block']|data['f']['domain'])).any()
    assert np.array_equal(data['f']['domain'],np.isin(src,[1,4]))
    assert np.array_equal(pos['patch']>0,changed)
    assert np.array_equal(data['f']['cat']==6,floor['cat']==6)
    assert sha(wk.parent.parent/'products/A/scene.blend')==get(wk/'reopen.json')['sha']
    assert sha(s.out/'scene.blend')==get(b/'reopen.json')['sha']==sha('report/全A区_第三版_对象粗模.blend')
    for k in ['buildings','levels','vehicles','trees']:
        assert [o['id'] for o in get(wk/(k+'.json'))]==[o['id'] for o in get(b/(k+'.json'))]
    for k in ['buildings','levels','vehicles']:
        assert sha(wk/(k+'.npz'))==sha(b/(k+'.npz'))
    a,cat,z=bird(s,['terrain'],g)
    assert np.array_equal(a,floor['domain']) and np.array_equal(cat,floor['cat'])
    assert np.array_equal(z[a],np.load(b/'floor.npz')['z'][a])
    assert not (a&~v).any()
    assert np.nanmax(abs(z-z2))<.00025
    code={'inferred_reliable':2,'inferred_uncertain':3}
    seen=np.zeros(g.shape,'u1');adj=data['f']['domain']
    for t,V,F,P in decode(s,'terrain'):
        if t['source']=='baseline':continue
        xy=V[F,:2];ij=g.rc(xy.mean(1));i,j=ij.T
        assert (src[i,j]==code[t['source']]).all()
        # Each added triangle lies wholly inside its own half-metre measured-domain cell.
        assert abs(xy-g.xy(i,j)[:,None,:]).max()<g.s/2+.0001
        assert set(t['patches'])==set(pos['patch'][i,j])
        np.add.at(seen,(i,j),1)
    assert np.array_equal(seen,changed.astype('u1')*2)
    r,c=np.where(changed);xyz=np.c_[g.xy(r,c),z[r,c]]
    air=Evidence();assert (air.col[r,c]>=0).all()
    assert not (air.free(xyz,hard=True)|air.free(xyz-[0,0,.5],hard=True)).any()
    assert not (np.load(wk/'elevated.npz')['height'][r,c]<z[r,c]+1.5).any()
    for cutoff in [2,3]:
        mask=adj|((src>=2)&(src<=cutoff))
        mesh=(m for m in decode(s,'terrain') if code.get(m[0]['source'],0)<=cutoff)
        print(cutoff,seams(g,mask,mesh))
    assert not any(get(b/'summary.json')['degenerate'].values())
    print('cells',np.bincount(src[e]),'all regressions pass')
    print('product',sha(s.out/'scene.blend'))
if __name__=='__main__':verify()
