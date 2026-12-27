"""Independent accessory evidence from the archived observations and original
plane catalogue. These masks supplement, never replace, the pre-registered zones.
No new geometry, error, or camera selection is used to define the masks."""
from foundation import *
from regions import clusters
import bays,structure
W=Path(os.environ['W'])
def freeze():
    root=W/'meta/features'
    ref={}
    for site in load(ROOT/'result.json')['scenes']:
        d=ROOT/'batch'/site
        for k,c in load(d/'inventory.json').items():
            if c['category']!='building':continue
            obj=d/'objects'/k;r=load(obj/'fit.json')
            q=np.load(obj/'samples.npz');U=q['U'];F=q['fold'];N=int(q['N'])
            ids=np.arange(len(U));masks={'all':ids,'original':ids[:N]}
            if r['kind']=='parallel':
                residual=U[:,2]-bays.predict(r,sh.from_geojson(c['roof']),U,optional=True)
            elif r.get('planes'):residual=U[:,2]-structure.predict(r,U)
            else:residual=U[:,2]-np.median(U[:,2])
            # Include all returns in the original denominator, even small isolated
            # changes. Coherent raised clusters are additional diagnostic units.
            candidate=np.flatnonzero((residual>.33)&(residual<4.5))
            for n,g in enumerate(clusters(U[candidate,:2],.55)):
                if len(g)<9:continue
                h=candidate[g]
                if np.ptp(U[h,:2],axis=0).min()>.28:
                    masks['raised_%d'%n]=h
            target=root/site/k;target.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(target/'index.npz',**masks)
            z={}
            for name,h in masks.items():
                f=[np.count_nonzero(F[h]==i)for i in range(3)]
                b=[len(np.unique(np.floor(U[h[F[h]==i],:2]),axis=0)) for i in range(3)]
                z[name]=dict(n=len(h),fold_n=f,fold_blocks=b,critical=True)
            save(target/'definition.json',dict(n=len(U),site=site,id=k,regions=z,index_digest=digest(target/'index.npz'),
               sample_digest=digest(obj/'samples.npz'),reference_fit=digest(obj/'fit.json'),basis='observed upper excursions relative to frozen original fit, evaluation only; no true equipment labels'))
            ref[site+'/'+k]=digest(target/'definition.json')
    need(len(ref)==180,'incomplete mask scope')
    save(root/'locks.json',ref)
if __name__=='__main__':freeze()
