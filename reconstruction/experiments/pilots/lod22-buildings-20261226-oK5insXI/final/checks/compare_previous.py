"""Compare an updated development run with its previous version, on identical registered inputs.
This is deliberately outside the fitting workflow. It inspects the delivered files without reading photos.
"""
from foundation import *
from collections import Counter
import csv,argparse
def run(ref):
    release=load(ROOT/'result.json');previous=load(ref/'result.json')
    need(release['verified']and previous['verified'],'unverified batch')
    def take(p):return {(x['site'],x['id']):x for x in csv.DictReader(open(p/'buildings.csv',encoding='utf-8-sig'))}
    rows=take(ROOT);controls=take(ref)
    changed={k for k,r in rows.items() if r!=controls[k]}
    need(set(rows)==set(controls) and changed=={('plymouth','B014')},'unexpected change in per-building records')
    need(controls['plymouth','B014']['candidate']==''and rows['plymouth','B014']['candidate']=='adjacent','unexpected candidate change')
    receipt=dict(affected=[list(k)for k in changed],control=ref.name,run=ROOT.name,original_objects=0,original_mesh_arrays=0,
                 rows=len(rows),pilots={},sites={},comparability='Each .blend is checked against its own hash. Geometry, scene membership, numerical scores and RT payloads are compared across runs. Only one additional optional hypothesis is expected.')
    for tag in ['objects','roles','buildings','main','bins','registered','registered_bins','reduced_first_oof_against_frozen','secondary','paired_views','rt']:
        need(release[tag]==previous[tag],'batch denominator or source drift '+tag)
    for layout in ['hall','tower','village','home']:
        k='runs/'+layout
        identical=['readback.npz','readback.json','readlayers.json','decision.json','depth.json','coverage.npz','cv/predictions.npz','binding.json']
        need(all(digest(ROOT/k/f)==digest(ref/k/f)for f in identical),'changed pilot '+k)
        receipt['pilots'][layout]=dict(identical=identical)
    for site in release['scenes']:
        a=ROOT/'batch'/site;b=ref/'batch'/site
        old=lambda s:load(b/s)
        now=lambda s:load(a/s)
        need(all(digest(a/file)==digest(b/file)for file in ['binding.json','consumed.json','inventory.json','rt/scene.xml','rt/faces.npz','rt/gaps.npz']),'source or EM drift '+site)
        old_rt=old('rt/manifest.json');new_rt=now('rt/manifest.json')
        need(old_rt['objects']==new_rt['objects'] and old_rt['offset']==new_rt['offset'] and old_rt['lock']==new_rt['lock'],'changed EM hierarchy')
        for name in old_rt['files']:
            if name=='gaps.json':continue
            need(digest(a/'rt'/name)==new_rt['files'][name]==old_rt['files'][name]==digest(b/'rt'/name),'EM input changed')
        for p in [a,b]:
            need(digest(p/'model.blend')==load(p/'blender_check.json')['sha256'],'unsigned .blend')
        m1=old('readback.json');m2=now('readback.json');added=set(m2)-set(m1)
        extra={'B014.outline.wall','B014.outline.roof'} if site=='plymouth' else set()
        need(added==extra and all(m2[k]==v for k,v in m1.items()),'changed prior object metadata '+site)
        need(all(m2[u]['source']=='inferred'and m2[u]['variant']=='candidate'for u in added),'incorrect label')
        with np.load(a/'readback.npz')as cur,np.load(b/'readback.npz')as prior:
            n=len(prior.files)
            need(set(prior)<=set(cur) and all(np.array_equal(cur[k],prior[k])for k in prior),'changed existing buffer')
            newbuffers=set(cur)-set(prior)
            need(all(any(k.startswith(u+'_')for u in added)for k in newbuffers),'unexpected buffer')
        g1=old('rt/gaps.json');g2=now('rt/gaps.json')
        drop=[q for q in g2['excluded']if q['uid']in added]
        g2['excluded']=[q for q in g2['excluded']if q['uid']not in added]
        need(g1==g2 and {r['uid']for r in drop}==added and all(r['source']=='inferred'and r['reason']=='candidate'for r in drop),'gap differences')
        l1=old('readlayers.json');l2=now('readlayers.json')
        need(l2[:7]==l1[:7],'changed standard views')
        if extra:
            need(set(l2[7])==(set(l1[7])-{'B014.wall','B014.roof'})|extra and set(l2[8])==set(l1[8])|extra,'unexpected change in alternate views')
        else:need(l1==l2,'changed alternate layer')
        before=old('display_book.json')['entries'];after=now('display_book.json')['entries']
        need(set(before)==set(after),'camera inventory')
        for k,v in before.items():
            if (site,k)not in changed:need(v==after[k],'changed camera scores '+k)
            else:
                for role in ['primary','review']:
                    s=after[k]['summary'][role]
                    need(all(s[t]==u for t,u in v['summary'][role].items()),'comparison drift')
                    need(s['enabled']['n']==s['frozen']['n'] and all(s['enabled']['within'+h]>=s['actual']['within'+h]for h in ['30','50','80']),'lower than main')
                need(now('objects/'+k+'/continuous_guard/evaluation.json')['guard']==old('objects/'+k+'/adjacent.json')['guard'],'lost rejection')
                need(all(digest(a/'objects'/k/t)==digest(b/'objects'/k/t)for t in ['oof.npz','samples.npz']),'first-pass altered')
        receipt['sites'][site]=dict(original_unchanged=len(m1),unchanged_mesh_arrays=n,appended=sorted(added),
            unchanged_main_and_em=True,unchanged_inputs=True,unchanged_existing_camera_scores=True,em_inventory=len(new_rt['objects']),
            new_gap_exclusions=drop)
        receipt['original_objects']+=len(m1);receipt['original_mesh_arrays']+=n
        print('COMPARE',site,len(m1),n,sorted(added),flush=True)
    receipt.update(old_options=previous['options'],new_options=release['options'],all_inputs_unchanged=True)
    save(ROOT/'checks/previous_comparison.json',receipt)
    print('ISOLATED_UPDATE',len(rows),len(changed),receipt['original_objects'],receipt['original_mesh_arrays'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--control',required=True,type=Path);args=p.parse_args();run(args.control.resolve())
