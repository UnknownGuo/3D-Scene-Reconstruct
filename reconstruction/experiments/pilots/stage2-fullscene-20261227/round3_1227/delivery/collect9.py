from core import *
from pathlib import Path
import sys,io,json,base64,shutil,collections
from PIL import Image
X=Path(__file__).resolve().parents[1];A=X/'assess8';Y=X/'matched9';B=Path('assembled_d5');R=X/'private';T=X/'delivery'/sys.argv[1];T.mkdir(parents=True,exist_ok=False);(T/'blender').mkdir()
for n in ['photo','before','after']:(T/'views'/n).mkdir(parents=True)
def copy(path,dest):
 shutil.copyfile(path,dest);h=sha(path);assert sha(dest)==h;return h
def jpeg(p,q=84,dim=None):
 with Image.open(p)as im:
  v=im.convert('RGB');buf=io.BytesIO();assert (dim is None or list(v.size)==dim);v.save(buf,'JPEG',quality=q,optimize=True,subsampling=0);return 'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()
def truth(z,*keys):return {k:z[k]for k in keys}
placed=load(A/'placed.json');dual=load(A/'cross9/dual.json');rep=load(A/'aligned_replay.json');cold=load(Y/'rt_summary.json');cache=load(A/'rerun.json');census=load(X/'checks/joint_total.json');secondary=load(X/'vision/secondary.json');own=load(A/'ownership.json');zones=load(X/'vision/zones.json');guard=load(X/'vision/guardrails.json');old=load(X/'vision/water.json');more=load(X/'extra_matched9/summary.json');tested=load(X/'rf_matched9/checked.json');ledgers=load(A/'checks_a/status.json');proofs=load(X/'archlab/evidence/votes.json');arm=load(X/'archlab/evidence/additional.json');RT=load(Y/'rt_summary.json');models={};buildings=[];lights=[];cases=[];probes=[];trial=[];names=['42','73'];front=load(R/'joint_view/aligned.json');rows=secondary['buildings'];supp=load(R/'facades/manifest.json');prior=load(A/'cross_a/dual.json');assert set(cold)==set(sites)==set(rep['by']);assert len(ledgers)==21 and sum(q['status']!=0 for q in ledgers.values())==3
for s in sites:
 d=Y/s;source=d/'model.blend';f='blender/'+s+'_R3.blend';h=copy(source,T/f);v=load(d/'verified.json');q=v['n'];radio=d/'rt/manifest.json';m=load(radio);ch=load(d/'rt_check.json');a=load(d/'delta.json');o=B/s;row=placed['by'][s];ref=load(o/'proof.json')['sha'];assert sha(o/'model.blend')==ref['blend'] and sha(o/'rt/manifest.json')==ref['radio'];assert row['display']==h==dual[s]['display']==v['model']==m['bundle']['display']==sha(X/'joined8'/s/'model.blend');assert sha(radio)==ch['file_sha256']['manifest.json']==cold[s]['sha']==dual[s]['rt']==rep['by'][s]['rt']['primary']==tested['inputs'][s]['new'];assert ch['status']=='pass'and ch['all_positions_bitwise'] and ch['all_indices_bitwise'] and not ch['merge_shapes'];assert sha(d/'delta.json')==v['changes']==m['bundle']['delta'];assert q['nondefault']==len(m['split_entities']);
 geo=load(d/'geometry.json');stats=census['sites'][s]['stats'];models[s]=dict(q,file=f,hash=h,rtsha=sha(radio),size=source.stat().st_size,rt=cold[s],land=stats,cache=cache['per_scene'][s],touches=cache['calls_involving'].get(s,0),tight=len(geo['selected'])-q['changed'],old=ref['blend'],wet=guard['checks'][s]['wet_cells'],gaps=load(X/'joined8'/s/'contact.json')['walls']['max_gap']);
 for z in placed['fixtures']:
  if z['site']!=s:continue
  if z['changed']:
   k=z['id'];t=dual[s]['rows'][k];orig=prior[s]['rows'][k];assert t['display_clear']==t['clear'] and t['clear'][0] and z['hits']==sum(t['clear']) and t['cgal_display']and t['cgal_rt'];z.update(rt_hits=sum(t['clear']),overlap=t['overlap'],old_overlap=orig['overlap'],test=t['clear'],blocked=t['blocked'])
  lights.append(z)
 bld=load(X/'arch'/('release_'+s+'.json'))['buildings'];assert len(bld)==q['buildings'];
 for k,b in bld.items():
  key=s+'/'+k;note=rows[key];simple=(k not in m['split_entities']);assert (set(b['after'])=={'concrete'})==simple;assert simple or b['after']==m['split_entities'][k]['materials'];seg=note['role'];g=note['group'];z=b['segments'].get(str(seg)+'/'+str(g))if seg else None;buildings.append(dict(site=s,id=k,simple=simple,mat=b['after'],part=len(b['extras']),vote=note['category'],labels=note['labels'],seg=seg,group=g,forward=bool(note['for_inspection']),seen=own['review'].get(key,{}).get('pass_both'),reason=z[3]if z else '',change=[(t['group'],t['material'])for t in a['arch']['changes']if t['id']==k]))
 for extra in (False,True):
  oplan=load(o/'eaves/plan.json');p=d/'eaves/plan.json';new=load(p);ids={r['name']for r in oplan['edges']if 'probe'in r};assert new['radio']==sha(radio);edges=[v for v in (new if extra else oplan)['edges']if 'probe'in v and (not extra or v['name']not in ids)]
  for edge in edges:
   k=edge['name'];file=k+'.json';path=X/('extra_matched9'if extra else 'rf_matched9')/s/file;z=load(path);t=z['trials'];assert z['probe']==edge['probe'];
   if extra:assert z['plan']==sha(p)and z['code']==sha(X/'checks/extra_matched9.py');b=[[int(t[n][j]['pass_physics'])for j in ('welded','split')]for n in names]
   else:
    f=Path('control7',s,file);assert z['inputs']==tested['inputs'][s] and sha(f)==z['old']and z['runner']==sha(X/'checks/rf_match9.py');raw=load(f)['trials'];b=[[int(raw[n]['parent']['pass_physics']),int(t[n]['pass_physics']),int(raw[n]['split']['pass_physics'])]for n in names]
   probes.append(dict(site=s,id=k,extra=extra,scores=b,lost=any(i[0]and not i[1]for i in b),digest=sha(path)))
for key,t in proofs.items():
 images=[jpeg(R/'facades'/u['file'],87) for u in supp[key]['pairs']];trial.append(dict(t,photoset=images))
for tag in ['joint_view','detail8']:
 root=R/tag
 for t in load(root/'registry.json'):
  s=t['site'];k=t['key'];d5=B/s;assert t['role']=='modeling';b=root/'before';c=root/'after';
  if tag=='joint_view':b=next(Path('private',u,'after') for u in ['clean5','clean_attach5']if Path('private',u,'after',k+'.png').is_file());c=root/'model'
  r=dict(k=k,site=s,tag=tag,frame=t['frame_name'],detail=t.get('feature')or '',support=t['depth_status'],delta=t.get('delta_z'),width=t['width'],xyz=t['xyz'],pose=t['pose_hash'],hashes={},ncc=t['photo_ncc'],raw=t['raw_sha256'],maxpx=0)
  for label,folder in [('photo',root/'photo'),('before',b),('after',c)]+([('exp',R/'robust9/model')]if k in ['shore','car','natural','riser','shoal']else []):
   image=folder/(k+'.png');d=sha(image)
   if label=='photo':assert d==t['photo_sha']
   else:
    receipt=load(image.with_suffix('.json'));h=models[s]['hash'] if label=='after' else (models[s]['old'] if label=='before' else sha(X/'landexp/robust'/s/'model.blend'));assert receipt['pose_hash']==r['pose'] and receipt['sha256']==d and receipt['model_sha']==h and receipt['max_KRT_px']<.05 and receipt['samples']==64;r['maxpx']=max(r['maxpx'],receipt['max_KRT_px'])
   if label!='exp':r['hashes'][label]=copy(image,T/'views'/label/image.name)
   r[label]=jpeg(image,84,t['size'])
  if 'exp'in r:
   r['grad']=load(root/'line'/(k+'.json'));r['gradient_trial']=load(R/'robust9/line'/(k+'.json'));r['fair']=load(X/'landexp/robust'/s/'metrics.json')['targets'][k];r['pairs']=load(root/'line'/(k+'_by_pair.json'))
  if tag=='joint_view':r['dry']=front[k]['common_dry'];r['dryEdges']=front[k]['after']['samples']
  cases.append(r)
for i,seed in enumerate(names):
 for extra in (False,True):
  score=[p['scores'][i]for p in probes if p['extra']==extra];z=more['results'][seed]if extra else tested['stats'][seed];assert len(score)==z['n'] and sum(a and not b for a,b,*_ in score)==z['lost' if extra else 'loss_vs_parent'];assert sum(t[1]for t in score)==z['split'if extra else 'r3']
assert all(len(collect)==n for collect,n in [(cases,47),(models,7),(lights,251),(probes,981),(buildings,258),(trial,7)]);assert sum(b['simple']for b in buildings)==208;ab=collections.Counter(k['support']for k in cases);assert ab['depth_consistent']==39
q=dict(sites=models,cases=cases,lights=lights,buildings=buildings,trial=trial,wall=placed['totals'],cache=truth(cache,'tickets','stages','per_scene','calls_involving','counts','corrupted_answer_rejected'),water=zones['items'],high=guard['prior'],probes=probes,rf=tested['stats'],plus=more['results'],arm=arm['results'],overlap=own['totals'],land=census['total'],rays=load(X/'rays_motion/changes.json')['total'],lamps=dict(collections.Counter(t['decision']for t in lights)),support=ab,reviewed=rep['files'],gates={k:v['status']for k,v in ledgers.items()},checks={str(p.relative_to(X)):sha(p)for p in [A/'rerun.json',A/'ownership.json',A/'aligned_replay.json',A/'cross9/dual.json',X/'rf_matched9/checked.json',X/'extra_matched9/summary.json',X/'archlab/evidence/additional.json',X/'vision/zones.json']});data=json.dumps(q,separators=(',',':'),ensure_ascii=False,allow_nan=False).replace('</','<\\/');(T.parent/(T.name+'.payload')).write_text(data);print('READY',len(data),len(probes),len(cases),len(lights),sum(x['size']for x in models.values()),flush=True)
