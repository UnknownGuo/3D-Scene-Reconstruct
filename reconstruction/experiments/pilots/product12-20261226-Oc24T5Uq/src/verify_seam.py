"""Replay a successful welded probe after a *declared* roof-wall material split.
This is a diagnostic control. It does not generate any material identifications.
"""
from rtlinks import *
from scene_tools import load,info,solver_options,groups,components
from rtmodel import digest
def need(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):
    with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(parent,split,proof,name,report):
    import mitsuba as mi;mi.set_variant(os.environ.get('P12_RT_BACKEND','llvm_ad_mono_polarized'))
    import drjit as dr;dr.set_thread_count(4)
    from sionna.rt import PathSolver,PlanarArray,Transmitter,Receiver
    dx=json.loads(proof.read_bytes())
    m=info(split);before=info(parent)
    need(dx['manifest_sha256']==sha(parent/'manifest.json')==m['parent_manifest_sha256'],'cross-version comparison')
    need(solver_options(parent)==dict(diffraction=True,edge_diffraction=False) and solver_options(split)==dict(diffraction=True,edge_diffraction=True),'mode switch')
    need(m['mode']=='material_split' and m['split_entities'][name]['edge_diffraction'],'switch not set')
    need(m['faces']==before['faces'] and m['entity_count']==before['entity_count'],'partition loses objects')
    both=components(name,split);label=groups(name,parent)
    need(len(both)==2 and m['split_entities'][name]['shape_ids']==both,'bad membership')
    by_id={r['id']:r for r in m['objects']}
    old={r['id']:r for r in before['objects']}
    v,f=readmesh(parent/old[name]['mesh']);full=np.zeros(len(f),int)
    for k,rec in old.items():
        if k in m['split_entities']:continue
        need(by_id[k]==rec and sha(split/rec['mesh'])==sha(parent/rec['mesh']),'unrelated object changed '+k)
    with np.load(split/'topology/split_membership.npz')as z:
        for k in both:
            sub=by_id[k];V,F=readmesh(split/sub['mesh'])
            ii=z[k+'_vertex'];jj=z[k+'_face']
            np.add.at(full,jj,1)
            need(np.array_equal(V,v[ii])and np.array_equal(ii[F],f[jj]),'topology')
            labs=groups(k,split)
            for field in ('evidence','group','role'):need(np.array_equal(labs[field],label[field][jj]),'lost grouping')
            need(np.all(labs['material']==m['material_names'].index(sub['material'])),'assignment')
    need((full==1).all(),'partition incomplete')
    scene=load(split);scene.tx_array=PlanarArray(num_rows=1,num_cols=1,pattern='iso',polarization='V')
    scene.rx_array=PlanarArray(num_rows=1,num_cols=1,pattern='iso',polarization='V')
    tx=Transmitter('probe_tx',[0.,0.,1.]);rx=Receiver('probe_rx',[0.,1.,1.]);scene.add(tx);scene.add(rx)
    solver=PathSolver();ok=True
    result={'site':m['site'],'id':name,'split':both,'unchanged_face_partition':len(f),'source':sha(proof),
      'parent':dx['manifest_sha256'],'variant':sha(split/'manifest.json'),'scope':m['export_scope'],'probes':[]}
    for entry in dx['objects'][name]:
        need(entry['pass_physics'],'missing welded success')
        attempt=entry['attempts'][-1]
        q={k:np.asarray(v)if isinstance(v,list)else v for k,v in attempt['probe'].items()}
        for baseline in attempt['results']:
            need(baseline['pass_physics'],'baseline miss')
            row=dict(type=q['test'],seed=baseline['seed'],welded=baseline['best'])
            for edge in (False,True):
                a=test(scene,solver,tx,rx,both,q,baseline['samples'],baseline['seed'],edge,split)
                row['on'if edge else 'off']=a
                if edge:ok=ok and a['pass_physics']
                print(name,q['test'],baseline['seed'],'free_edge',edge,'target',a['pass_physics'],'object',str(a.get('best'))[:122],flush=True)
            result['probes'].append(row)
    result['passed']=ok;report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(json.dumps(result,default=jsonready,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    if not ok:sys.exit(4)
if __name__=='__main__':check(*[Path(f).resolve()for f in sys.argv[1:4]],sys.argv[4],Path(sys.argv[5]))
