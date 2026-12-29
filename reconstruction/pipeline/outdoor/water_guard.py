"""Independent ablation following measured slope continuity. Treat uncorroborated water as disputed,
keep the rejected masks, and never remove measured ground solely because of one segmenter."""
from continuity import *
import continuity
from scene_pipeline.water_ledger import SHORE_CONTACT_M, SHORE_SPAN_M, check_body_ledger


def screen(codes,log0,p):
    check_body_ledger(codes, log0.get('bodies'), log0.get('cells'), 'before screen')
    ans={k:v.copy() for k,v in codes.items()}
    discarded=np.zeros(codes['w'].shape,bool)
    records=[];weak=[]
    for entry in log0['bodies']:
        idx=entry['id'];used=codes['body']==idx
        expected = {'temporary': 4, 'inferred': 2}.get(entry.get('source'))
        require(expected is not None and np.all(codes['w'][used] == expected),
                'water source mismatch ' + str(idx))
        y,x=np.where(used & p['good'] & np.isfinite(p['z']))
        record=dict(entry)
        if len(x)>=12:
            D=np.stack([.5*(x-x.mean()),.5*(y-y.mean()),np.ones(len(x))],1)
            Y=p['z'][y,x].astype(float);a=np.linalg.lstsq(D,Y,rcond=None)[0]
            plane=D@a;record.update(tilt=np.linalg.norm(a[:2]),vertical_span=float(np.ptp(plane)),points=len(x),residual=stats(abs(plane-Y)))
        double=(p['v'][:,:,6][used]>=2)&(p['v'][:,:,7][used]>=2)
        # Require co-located repeated semantic support or agreement of separated shore sectors.
        # Every sector must also satisfy the original contact rule in votes.water.
        shore = np.asarray(entry['sectors'])
        require(shore.ndim == 1 and shore.dtype.kind in 'iuf' and np.isfinite(shore).all(),
                'invalid shore sectors ' + str(idx))
        level_evidence = (shore.size >= 3 and np.ptp(shore) <= SHORE_SPAN_M
                          and np.all(np.abs(shore - entry['level']) < SHORE_CONTACT_M))
        if entry['source'] == 'inferred' and (shore.size or 'inside_support' in entry):
            require(level_evidence, 'invalid stable shore ' + str(idx))
        both=int(double.sum())>=max(4,int(np.ceil(.15*entry['cells'])))
        record.update(coincident=int(double.sum()),consistent_shore=bool(level_evidence))
        if entry['source']=='temporary' and not (level_evidence or both):
            weak.append(dict(record,reason='no corroborated water or opposing shore sectors'))
            discarded|=used
        else:records.append(record)
    ans['w'][discarded]=0;ans['level'][discarded]=np.nan;ans['body'][discarded]=0
    ans['un']|=discarded&~p['good']
    ans['disputed']=discarded
    prior=codes['w']==2
    require(np.all(ans['w'][prior]==2) and np.array_equal(ans['level'][prior],codes['level'][prior]),'previous stable water changed')
    total = int((ans['w'] > 0).sum())
    check_body_ledger(ans, records, total, 'after screen')
    return ans, dict(bodies=records, rejected=log0['rejected'] + weak, cells=total,
                     disputed_cells=int(discarded.sum()), before=log0['cells'])
def copy_inputs(root,newroot):
    require(root!=newroot and not (newroot/'freeze.json').exists() and not (newroot/'evaluation').exists(),'invalid new run')
    require((root/'assembly/qa.json').exists(),'missing first assembly')
    src=load(root/'source.json')
    require(fingerprint(src['files'])==src['digest'],'source drift')
    paths=['source.json','alignment.json','matches.db','dense_plan.json','depth.json','fusion.json','undistorted.json','semantic.json','models.json','matches.json','features.json','mvs','photos','sparse','metric','masks','geometry']
    for item in paths:
        d=newroot/item
        if not d.is_symlink():
            require(not d.exists(),'nonempty destination');d.symlink_to(root/item)
        require(d.resolve()==(root/item).resolve(),'foreign processing version')
    plan=dict(parent=str(root),source=src['digest'],pilot=sha(root/'assembly/Scene.blend'),surface=sha(X/'continuity.py'),guard=sha(__file__),
              ledger=sha(X/'scene_pipeline/water_ledger.py'),purpose='Development after baseline. Identical cameras, depths, scores. No query images.')
    if (newroot/'variant.json').is_file():require(load(newroot/'variant.json')==plan,'new settings require a fresh run')
    else:save(newroot/'variant.json',plan)
    d=newroot/'map'
    require(not d.is_symlink(),'protect initial masks')
    d.mkdir(exist_ok=True)
    for item in ['grid.npz','plane.npz','semantic_votes.npz','evidence.json','domain.json']:
        src=root/'map'/item;dest=d/item
        if not dest.exists():dest.symlink_to(src)
        require(dest.resolve()==src.resolve(),'changed evidence')
def operate(root,newroot):
    copy_inputs(root,newroot);q=Scene(newroot,check=False)
    old=arrays(root/'map/water.npz')
    codes,info=screen(old,load(root/'map/water.json'),arrays(q.out/'plane.npz'))
    persist(q.out/'water.npz',**codes);save(q.out/'water.json',info)
    log('water gate',info['before'],info['cells'],info['disputed_cells'])
    out = builders.build(q, scope_fn=updated)
    builders.geometry(q, out)
    before=arrays(root/'assembly/land.npz');now=arrays(out/'land.npz')
    check=np.isin(before['src'],[1,3])
    require(np.array_equal(now['h'][check],before['h'][check]) and np.array_equal(now['src'][check],before['src'][check]),'previous ground changed')
    require(not np.any((now['w']>0)&(now['src']>0)),'land-water collision')
    report=dict(locked=int(check.sum()),observed_delta=int(np.isin(now['src'],[1,3]).sum()-check.sum()),prior=load(root/'assembly/coarse.json')['visible'],after=load(out/'coarse.json')['visible'],disputed=int(codes['disputed'].sum()))
    save(out/'delta.json',report)
    log('variant',report)
if __name__=='__main__':
    root=path_for(*sys.argv[1:3]);newroot=path_for(sys.argv[1],sys.argv[3])
    with exclusive(newroot,'variant'):operate(root,newroot)
