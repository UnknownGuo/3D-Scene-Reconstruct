"""Assemble a matched, revision-specific Blender/RT snapshot from independent object builders."""
from core import *
from exchange import MAT,KINDS,EV,read
from materials import palette
from rtmodel import *
from collections import Counter
import argparse,sys
# All hashes below bind the float32 and integer arrays actually passed to the physical engine.
PARTS=('other','roof','wall','base','parapet','tower','dormer','skylight','pillar','arch','passage','step','deck')
def part(k):
    for i,name in enumerate(PARTS[1:],1):
        if str(k).lower().startswith(name):return i
    return 0
def evidence_report(a,ev):
    weight=np.bincount(ev,weights=a,minlength=4);count=np.bincount(ev,minlength=4)
    return dict(faces=dict(zip(EV,count.tolist())),area_fraction=dict(zip(EV,(weight/max(float(weight.sum()),1.e-16)).tolist())))
def edges(v,f):
    # Every directed edge must occur once in each orientation.
    x=f.astype(np.int64);e=np.stack((x,np.roll(x,-1,axis=1)),axis=2).reshape(-1,2)
    a,b=e[:,0],e[:,1];m=1+len(v);u=np.minimum(a,b)*m+np.maximum(a,b)
    keys,n=np.unique(u,return_counts=True);bad=int((n==1).sum());over=int((n>2).sum())
    same=int(len(u)-len(np.unique(a*m+b)))
    vol=float(np.einsum('ij,ij->',v[f[:,0]],np.cross(v[f[:,1]],v[f[:,2]]))/6)
    return dict(open_edges=bad,non_manifold_edges=over,repeated_direction=same,signed_volume_m3=vol)
def paths(d,s,required=True):
    r=Path(d)/s
    if not (r/'ready.json').is_file() and not required:return []
    receipt=load(r/'ready.json')
    ls=sorted(r.glob('*.npz'))
    if 'n'in receipt and (r.parent.name in ('base','fullbase')):req(len(ls)==receipt['n'],'builder count')
    if 'site'in receipt:req(receipt['site']==s,'builder site')
    return ls
def narrow(d):
    keys=['method','source_key','source_sha256','group_names','construction_type','subtype','parent','model','type','vehicle_type','part_index','assembly','template','class','body_id','mount','group','role','part','material_basis','source_note','material_confidence','geometry_source','height_source','bare_soil_height','observed_definition','material_identification','support','provenance','evidence_source','origin_id','suspension','evidence','source_id','roof_type','source_name','component','family','decision','confidence']
    return {k:d[k] for k in keys if k in d and (k=='group_names'or len(str(d[k]))<800)and not str(d[k]).startswith('/')}
def sections(d):
    g=d['groups'];q=d['meta'].get('group_names')or {}
    if not isinstance(q,dict):return np.zeros(len(g),np.uint8)
    if g.min()>=0 and g.max()<1000000:
        m=np.zeros(int(g.max())+1,np.uint8)
        for a,k in q.items():
            if str(a).isdigit()and int(a)<len(m):m[int(a)]=part(k)
        return m[g]
    return np.asarray([part(q.get(str(i),''))for i in g],np.uint8)
def build(site,dest,stage,base,terrain,extra,probe=False,objects=P/'objects/out'):
    dest=Path(dest)/site
    req(not dest.exists(),str(dest)+' exists, use a fresh output directory')
    work=dest.with_name('.'+dest.name+'.assembling')
    req(not work.exists(),'uncommitted work in '+str(work))
    r=work/'rt';r.mkdir(exist_ok=False,parents=True)
    for n in ('geo.py','scene_tools.py','rtmodel.py','contrast.py'):
        shutil.copyfile(P/'src'/n,r/n)
    (r/'__init__.py').write_text('"""One complete unmerged local scene. See README.md."""\n',encoding='utf8')
    shutil.copyfile(P/'src/rt_readme.md',r/'README.md')
    shutil.copyfile(P/'inputs'/site/'geo_transform.json',r/'geo_transform.json')
    m=palette();save(r/'materials.json',m)
    ground=paths(terrain,site);req(len(ground)==1 and ground[0].name=='Terrain.npz','terrain missing')
    b={f.stem:f for f in paths(base,site)}
    approved=set()
    if stage==2:
        replacements=paths(extra,site)
        approved={p.stem for p in replacements}
        req(approved<=set(b),'missing parent')
        for p in replacements:b[p.stem]=p
    obj=paths(objects,site) if not probe else sorted((objects/site).glob('*.npz'))
    sealed={}
    if not probe:
        terrain_ref=sha(ground[0]);req(terrain_ref==load(ground[0].parent/'ready.json')['sha256'],'terrain identity')
        sealed['Terrain']=terrain_ref
        for root in (base,objects):
            book=load(Path(root)/site/'ready.json')
            req(book['terrain_sha']==terrain_ref and len(book['objects'])==book['n']==len(paths(root,site)),'inconsistent scope or terrain '+str(root))
            for row in book['objects']:
                oid=row['id']
                req(oid not in sealed,'duplicate builder ID')
                sealed[oid]=row['sha256']
        if stage==2:
            decisions=load(Path(extra)/site/'ready.json')
            req(decisions['terrain_sha']==terrain_ref,'building update is for another terrain')
            updates={a['id']:a['sha256']for a in decisions['objects']}
            req(set(updates)==approved,'replacement receipt')
            decision_path=Path(extra)/site/'decisions.json'
            req(sha(decision_path)==decisions['decision_sha'],'changed decision trace')
            from ground_link import current
            proof=current(site,load(decision_path),decisions,load(Path(base)/site/'ready.json'),terrain_ref)
            req(proof['site']==site and proof['terrain_sha']==terrain_ref,'decision frame')
            source_buildings={r['id']for r in load(Path(base)/site/'ready.json')['objects']if r['kind']=='building'}
            req(len(proof['decisions'])==decisions['n_source']==len(source_buildings),'missing building decisions')
            req({record['id']for record in proof['decisions']}==source_buildings,'different building roster')
            req({record['id']for record in proof['decisions']if record['replace']}==approved,'representation mismatch')
            for rec in proof['decisions']:
                req(rec['base_sha']==sealed[rec['id']],('stale baseline decision',site,rec['id']))
                if rec['replace']:req(rec['sha256']==updates[rec['id']],'replacement changed')
            sealed.update(updates)
    sources=ground+list(b.values())+obj
    req(len({p.stem for p in sources})==len(sources),'overlapping IDs')
    mask={};records=[];master=None;gi={};protos={};trace={};evidence_totals={};bbox=[]
    st=0;terrain_maps={};meta_index={};Q=Counter()
    with (r/'faces.bin').open('wb')as labels:
        for p in sources:
            stamp=sha(p);d=read(p,coded=True);req(stamp==sha(p),'changed while reading')
            oid=d['oid'];kind=d['kind'];src=d['meta']
            req(site==d['site']and p.stem==oid and kind in KINDS,'object metadata mismatch')
            if not probe:req(sealed[oid]==stamp,(site,oid,'builder snapshot mismatch'))
            trace[oid]=dict(path=str(p),sha256=stamp,meta=src)
            m0=d['mat'];groups=d['groups'];ev=d['evidence'];roles=sections(d)
            v=d['v'].astype('<f4');v[v==0]=0.;f=d['f'].astype('<i4',copy=False)
            req(np.isfinite(v).all() and 0<=f.min()and f.max()<len(v),'bad positions or faces')
            lo=v.min(0);hi=v.max(0);area=stats_of_area(v,f)
            req(area.min()>0,(site,oid,'zero area',int((area==0).sum())))
            tag='regularized'if oid in approved else ('base'if oid in b else 'inherited')
            q={'kind':kind,'assembly':tag,'meta':narrow(src),'primary':None,'children':[],'source_hash':stamp,'faces':len(f),'vertices':len(v)}
            q['bbox_m']=[lo,hi]
            meta_index[oid]=q
            if kind=='terrain':
                master=storemesh(r/'topology/Terrain.ply',v,f)
                master.update(id=oid,file='topology/Terrain.ply',evidence=evidence_report(area,ev),bbox_m=[lo,hi])
                multiples=np.unique(m0)
                terrain_maps['material']=m0;terrain_maps['evidence']=ev;terrain_maps['groups']=groups
                terrain_maps['role']=roles
            else:
                topo=edges(v.astype('f8'),f)
                req(topo['open_edges']==topo['non_manifold_edges']==topo['repeated_direction']==0 and topo['signed_volume_m3']>0,(site,oid,'bad RT topology',topo))
                q['solid']=topo;Q[kind]+=1
                multiples=[np.bincount(m0,weights=area,minlength=len(MAT)).argmax()]
            q['evidence']=evidence_report(area,ev)
            q['primary']=MAT[np.bincount(m0,weights=area,minlength=len(MAT)).argmax()]
            for mid in multiples:
                material=MAT[mid]
                if kind=='terrain':
                    name=oid+'_'+material;ids=np.flatnonzero(m0==mid).astype('<i4')
                    vv,ff,orig=derive(v,f,ids)
                    terrain_maps[name+'_index']=orig;terrain_maps[name+'_faces']=ids
                else:
                    name=oid;vv=v;ff=f;ids=slice(None)
                filename='meshes/'+name+'.ply';stats=storemesh(r/filename,vv,ff)
                slab=np.empty(len(ff),dtype=FACETS)
                for key,val in zip(('group','evidence','role','material'),(groups,ev,roles,m0)):
                    slab[key]=val[ids]
                slab.tofile(labels)
                q['children'].append(name)
                item=dict(id=name,entity=oid,kind=kind,mesh=filename,material=material,radio_material='field_'+material,shape_id='mesh-'+name,
                    evidence=evidence_report(area[ids],ev[ids]),bbox_m=[vv.min(0),vv.max(0)],surface_m2=float(area[ids].sum()),face_start=st,face_labels_sha256=digest(slab),
                    prototype=d['prototype'],assembly=tag,edge_diffraction=False,**stats)
                if d['prototype']:
                    item['transform']=d['transform'].tolist();t=d['transform']
                    left=t[:3,:3];center=t[:3,3]
                    key=d['prototype'];arr=((d['v']-center)@np.linalg.inv(left).T).astype('f4')
                    if 'part_index'in src and 'template'in src:
                        with np.load(Path(objects).parent/'library'/(src['template']+'.npz'))as zz:
                            idx=str(src['part_index'])
                            original=zz['v'+idx].astype('f4')
                            req(np.array_equal(zz['f'+idx],ff) and original.shape==arr.shape,(key,'reference topology'))
                            arr=original
                    if key not in protos:protos[key]=(arr,stats['tri_sha256'],digest(slab))
                    first,c,h=protos[key]
                    req(first.shape==arr.shape and stats['tri_sha256']==c and digest(slab)==h,(site,name,'shared prototype topology/material differs',key))
                    err=float(np.max(np.linalg.norm(first@left.T+center-vv,axis=1)))
                    req(err<.0005,(site,name,'prototype',key,err))
                    item['instance_residual_m']=err
                st+=len(ff);records.append(item)
            bbox.append([lo,hi])
    np.savez(r/'topology/surface.npz',**terrain_maps)
    np.savez(r/'topology/prototypes.npz',**{k:x[0]for k,x in protos.items()})
    req(master is not None and len(records)==len({t['id']for t in records})and st==(r/'faces.bin').stat().st_size//FACETS.itemsize,'totals')
    emit_xml(r,records,m);validate_xml(r,records)
    data=dict(schema='nuaa.scene.1',site=site,title=sites[site]['title'],stage=stage,export_scope='testing_subset'if probe else 'scene',units='metres',axes='XYZ Z-up',
       scene='scene.xml',mode='welded',merge_shapes=False,solver_options=dict(diffraction=True,edge_diffraction=False),
       origin='geo_transform.json',material_library='materials.json',physical_baseline='engineering_proxy',acceptance='see delivery gate report',
       bbox_m=[np.min(np.asarray(bbox)[:,0],axis=0),np.max(np.asarray(bbox)[:,1],axis=0)],
       entities=meta_index,objects=records,object_count=len(records),entity_count=len(meta_index),solid_counts=dict(Q),faces=st,
       building_updates=sorted(approved),source_labels=list(EV),material_names=MAT,roles=PARTS,terrain=master,face_schema=FACETS.descr,
       face_labels='faces.bin',face_count=st,face_hash=sha(r/'faces.bin'),terrain_index_sha256=sha(r/'topology/surface.npz'),prototypes_sha256=sha(r/'topology/prototypes.npz'))
    if not probe:
        data['assembly_receipts']={'building':sha(Path(base)/site/'ready.json'),'objects':sha(Path(objects)/site/'ready.json'),'terrain':sha(Path(terrain)/site/'ready.json')}
        if stage==2:
            data['assembly_receipts']['replacement']=sha(Path(extra)/site/'ready.json')
            data['building_decision_sha256']=sha(decision_path)
            if 'recheck_sha' in proof:
                data['decision_terrain_replay']={k:proof[k] for k in ('source_terrain_sha','terrain_sha','recheck_sha')}
            for record in proof['decisions']:
                update={'updated':bool(record['replace']),'baseline_sha256':record['base_sha'],'reasons':record['reasons']}
                if record['replace']:
                    update.update(method=record['method'],mode=record['mode'])
                meta_index[record['id']]['stage2']=update
    save(r/'manifest.json',data)
    save(work/'load_options.json',dict(xml='rt/scene.xml',merge_shapes=False,path_solver=data['solver_options'],scene_sha256=sha(r/'scene.xml'),manifest_sha256=sha(r/'manifest.json')))
    ledger=Path(os.environ.get('P12_TRACE_ROOT',P/'qa/assembly'))/sha(r/'manifest.json')
    save(ledger/'links.json',dict(site=site,sources=trace,probe=probe))
    work.replace(dest)
    print('compiled',site,stage,len(records),st,dict(Q),len(approved),sha(dest/'rt/manifest.json')[:12])
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dest',type=Path);ap.add_argument('sites',nargs='+',choices=list(sites));ap.add_argument('--stage',type=int,choices=[1,2],default=1)
    ap.add_argument('--base',type=Path,default=P/'buildings/release_base/base');ap.add_argument('--terrain',type=Path,default=P/'terrain/out');ap.add_argument('--extra',type=Path,default=P/'buildings/lod22')
    ap.add_argument('--objects',type=Path,default=P/'objects/out')
    ap.add_argument('--probe',action='store_true',help='Label as an engineering check. May use incomplete object sets. Cannot pass product gates.')
    args=ap.parse_args()
    for k in args.sites:build(k,args.dest,args.stage,args.base,args.terrain,args.extra,args.probe,args.objects)
