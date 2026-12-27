from foundation import *
from survey_entry import settings
from topology_base import check_geometry,read_parts
from audit import bundles
from collections import Counter
W=Path(os.environ['W'])
def seal(key):
    cfg,cat,root=settings(key);s=cfg['key'];dest=root/'frozen_result.json'
    need(not dest.exists(),'already frozen')
    if cfg['scope']=='unseen':
        from preregister import check_code
        lock=check_code(key)
    else:lock=None
    base=W/'products/phase3'/s;d=base/'detail'/s;g=base/'coarse'/s
    rec=load(d/'native.json');spec=load(d/'layout.json')
    need(digest(d/'development.blend')==rec['model_sha256'] and digest(g/'model.blend')==spec['digest'],'wrong scene')
    need(rec['restored'] and rec['radio_buffers_unchanged'],'native integrity')
    ledger=load(d/'ledger.json');inv=load(d/'inventory.json')
    need(len(ledger)==len(inv) and set(q['id']for q in ledger)==set(inv),'roster')
    with np.load(d/'changes.npz')as orig,np.load(d/'native.npz')as read:
        need(set(orig.files)==set(read.files) and all(np.array_equal(orig[k],read[k]) for k in read.files),'Blender buffer drift')
    out=[];tot=0;applied=[]
    for row in ledger:
        k=row['id'];path=d/'fresh'/k
        if row['status']=='measured':
            with np.load(path/'oof.npz')as f:
                U=f['U'];F=f['fold'];z=f['pred'];need((F==fold(U)).all(),'fold mismatch')
            for i in range(3):
                parts=read_parts(path/f'fold{i}')
                t=parts['roof'];pred=roofs_at(t[0][t[1]].astype(float),U[F==i])
                need(np.isfinite(pred).all() and np.allclose(pred,z[F==i],rtol=0,atol=1.e-6),'mesh replay')
            need(check_geometry(read_parts(path/'full'))['closed'],'closure');tot+=len(U)
        if row['action']!='retain':
            need(row['status']=='measured','bad review membership')
            applied.append(k)
    need(set(applied)==set(spec['inspect']),'review mismatch')
    used=[r for r in cat['rows']if r['role']=='model']
    source=load(root/'source.json')
    need(set(q['sha256']for q in source['files'])==set(r['sha256']for r in used),'leakage')
    files=[d/name for name in ['ledger.json','layout.json','native.json','development.blend','native.npz','changes.npz','job.json','inventory.json','binding.json','transfer.json','scene.json']]
    files+=[g/name for name in ['readback.json','readlayers.json','readback.npz','model.blend']]
    files+=[root/name for name in ['source.json','models.json','alignment.json','depth.json','fusion.json','matches.db']]
    files+=list((root/'metric').glob('*.txt'))
    files+=[W/'meta/stage3'/(key+'.json'),W/'meta/stage3'/cfg['catalog']]
    files+=list((d/'fresh').rglob('*.npz'))+list((d/'fresh').rglob('*.json'))
    desc=dict(site=s,configuration=key,scope=cfg['scope'],lock=lock,ledger_size=len(inv),status=Counter(r['status'] for r in ledger),
              attempts=Counter(r['action']for r in ledger),boundaries=sum('boundary'in r.get('checks',{})for r in ledger),
              model=source['digest'],input=Counter(r['role']for r in cat['rows']),registered=load(root/'models.json')['registered'],
              fused=load(root/'fusion.json')['points'],measured_cells=tot,preview=applied,independent_acceptance=False,
              local_edits=len(rec['edits']),radio_unchanged=True,created_by='seal.py before any use of check photos')
    save(dest,dict(desc,source=source['digest'],release={str(f):digest(f)for f in files}))
    print(desc)
def verify_result(root):
    record=load(root/'frozen_result.json')
    for p,h in record['release'].items():need(digest(p)==h,'frozen file drift '+p)
    if record['lock']:
        from preregister import check_code
        need(check_code(record['configuration'])==record['lock'],'workflow changed')
    return record
if __name__=='__main__':seal(sys.argv[1])
