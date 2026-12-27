from edgesmooth import *
from localroof import assemble
from time import monotonic
def run(k,actual=True,limit=None):
 p=Path('objects')/k;a=np.load(p/'samples.npz');X=a['U'];F=a['fold'];c=dict(load('inventory.json')[k],movable_intermediate=True)
 P=sh.from_geojson(c['roof'])
 for i in ([-1,0,1,2]if not limit else [-1]):
    label='full' if i<0 else 'fold%d'%i
    R=load(p/('adaptive/'+label+'.json'))['shape']
    if R['kind']!='compound_hip':continue
    t=monotonic()
    U=X[F!=i];test=X if i<0 else X[F==i]
    field=PatchField(R,U);res=stats(field(test)-test[:,2]);info=''
    if actual:
        roof,walls,qa,notes=assemble(c,P,field)
        v,f,tg=roof
        tag=Path(__file__).parent/(k+label+'mesh.npz')
        np.savez_compressed(tag,roof_v=v,roof_f=f,roof_id=tg,wall_v=walls['.wall'][0],wall_f=walls['.wall'][1])
        result=stats(roofs_at(v[f].astype(float),test)-test[:,2])
        info='mesh cm '+str(np.round([100*result[j] for j in ['median','p90','p95']],2))+' tri '+str(notes['triangles'])
    print(k,i,'sec',round(monotonic()-t,2),len(field.planes),'field cm',np.round([100*res[j]for j in ['median','p90','p95']],2),info,flush=True)
    if i<0:print('support',field.patches['support'],flush=True)
if __name__=='__main__':
 for k in [s for s in sys.argv[1:] if s.startswith('B')]:run(k,'--nomesh'not in sys.argv,'--full'in sys.argv)
