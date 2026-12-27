"""Compare full offline rebuilds with the frozen development releases.
Compare geometry and the evidence fields separately. Identity of the test-score inputs is irrelevant here.
Never feeds back to construction. Require actual verified native files and the original run roster.
"""
from audit4 import verify_file
from registry4 import *
from ownership4 import write
def group_sig(o):
    return [o['id'],o['kind'],o['candidate'],o['parts'],o['contacts'],o['choice']['selected']]
def assemble(p,k,entry):
    path=p/k/'assembly.json'
    need(digest(path)==entry['assembly'],'assembly hash')
    item=load(path)
    need(item['geometry']==entry['geometry']==digest(p/k/'geometry.npz'),'host hash')
    need(item['key']==k and item['modeling_only']and not item['formal'],'role or key')
    objs=[o for o in item['objects']if o['active']]
    need(len(objs)==item['group_count']==entry['active'] and sum(len(o['parts'])for o in objs)==item['parts']==entry['parts'],'object ledger')
    need(len({o['id']for o in objs})==len(objs),'duplicate id')
    return {o['id']:o for o in objs}
def lock(folder,label,prior,required,roster):
    p=folder/'delivery'/label
    release=digest(p/'locked.json')
    f=load(p/'locked.json')
    need(digest(folder/'inventory/cohort.json')==f['cohort'] and set(f['keys'])==set(roster),'requested roster')
    need(set(required)<=set(f['keys']) and f['modeling_only']and not f['formal'],'scope')
    if prior:
        s=load(p/'verified.json')
        key={'hardware':'parent_lock','detailed':'hardware_parent','envelope':'envelope_parent'}[label]
        need(prior==s['source']==f[key]and s['lock']==release and not s['formal'],'derivative link')
        need(s['files']==len(roster)+len({k.split('/')[0]for k in roster}),'Blender count')
    return p,f,release
def phase(lab,work,ref0,redo0,registered,targets):
    ref,a,src=lock(SOURCE,lab,ref0,targets,registered)
    dst,b,reb=lock(work,lab,redo0,targets,targets)
    rows={};diff=[];proofs=[]
    for index,k in enumerate(targets):
        ar=a['keys'][k];br=b['keys'][k]
        left=assemble(ref,k,ar);right=assemble(dst,k,br)
        proofs.append(verify_file(dst/k/'Building.blend',b,reb,[k]))
        overlap=set(left)&set(right)
        mismatches=[i for i in sorted(overlap)if group_sig(left[i])!=group_sig(right[i])]
        changed=[i for i in sorted(overlap)if left[i]['evidence']!=right[i]['evidence']]
        h=ar['geometry']==br['geometry']
        ok=h and list(left)==list(right) and not mismatches
        rows[k]=dict(host_equal=h,groups_equal=ok,active=len(right),parts=br['parts'],missing=sorted(set(left)-overlap),
                     added=sorted(set(right)-overlap),order_equal=list(left)==list(right),
                     differences=mismatches,metadata_changed=changed)
        if not ok:diff.append(k)
        if (index+1)%30==0:print(now(),lab,index+1,'of',len(targets),'differing',len(diff),flush=True)
    for site in sorted({k.split('/')[0] for k in b['keys']}):
        proofs.append(verify_file(dst/site/'Scene.blend',b,reb,[k for k in b['keys']if k.startswith(site+'/')]))
    result=dict(release=src,trial=reb,vertices_io_m=max(max(r['max_part_io_m'],r['max_host_io_m'])for r in proofs),
        files=len(proofs),same=len(targets)-len(diff),diffs=diff,rows=rows,
        coverage=sum(bool(r['active'])for r in rows.values()),groups=sum(r['active']for r in rows.values()),
        parts=sum(r['parts']for r in rows.values()),changed_evidence=sum(len(r['metadata_changed'])for r in rows.values()))
    print('ASSEMBLIES',lab,{k:v for k,v in result.items()if k not in ('rows','trial','release')},flush=True)
    return result
def compare(tag):
    need(D==SOURCE and re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,60}',tag),'isolated run name')
    work=D/'work'/tag
    need(not work.is_symlink()and (work/'.delivered').is_file() and (work/'.offline').is_file(),'offline delivery required')
    reg=readlist();targets=load(work/'requested_buildings.json');primary=load(work/'source_check.json')
    need(set(targets)<=set(reg) and len(targets)==len(set(targets))==primary['cohort'],'cohort')
    need(list(load(work/'inventory/cohort.json')['rows'])==targets and all(o['verified']for o in primary['rows']),'run registration')
    need(primary['trial']==digest(work/'delivery/result/locked.json')and primary['release']==digest(D/'delivery/physical/locked.json'),'primary identity')
    prior=primary;out={}
    for lab in ['hardware','detailed']:
        prior=out[lab]=phase(lab,work,prior['release'],prior['trial'],reg,targets)
    summary=dict(tag=tag,keys=targets,primary=digest(work/'source_check.json'),reply_matches=primary['reply_matches'],
        layers=out,same_all=sorted(set(targets)-set(primary['diffs'])-set(out['hardware']['diffs'])-set(out['detailed']['diffs'])),
        cohort=len(targets),formal=False,modeling_only=True,checked=now())
    write(work/'derivative_check.json',summary)
    print('THREE STAGES',len(summary['same_all']),'of',len(targets),'fully reproduced',flush=True)
if __name__=='__main__':compare(sys.argv[1])
