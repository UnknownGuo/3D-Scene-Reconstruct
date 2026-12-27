"""Verify each visual receipt, delivery and primitive after new source processing."""
from offline4 import *
from collections import Counter
def compare(root,reference):
    st=read(root/'inventory/cohort.json');out=root/'delivery/result';seal=read(out/'locked.json')
    baseline=read(reference/'locked.json');responses=Counter();diffs=[];rows=[]
    for ack in root.glob('*/*/*/vision/*/offline.json'):
        request0=read(ack.parent/'request.json');source=read(ack);key=signature(request0)
        require(key==source['key'] and source['modeling_only'] and not source['online'],'offline identity')
        require(all(sha(ack.parents[2]/name)==h for name,h in request0['images']),'new image drift')
        orig=PARENT/source['source'];obj,b,c=match(orig,request0)
        require((b,c)==(source['reply'],source['response'])and obj==read(ack.parent/(key+'.json')),'response mismatch')
        d=ack.relative_to(root);k='/'.join(d.parts[1:3]);require(k in st['rows'],'unknown image reference')
        responses[k]+=1
    require(not list(root.glob('*/*/*/vision/*/*.log'))and set(responses)==set(st['rows']),'incomplete offline path')
    for k in st['rows']:
        require(sha(out/k/'assembly.json')==seal['keys'][k]['assembly'],'bad repeat')
        require(sha(reference/k/'assembly.json')==baseline['keys'][k]['assembly'],'bad reference')
        a=read(reference/k/'assembly.json');b=read(out/k/'assembly.json')
        eq=sha(reference/k/'geometry.npz')==sha(out/k/'geometry.npz')
        aa=[o for o in a['objects']if o['active']];bb=[o for o in b['objects']if o['active']]
        def collect(obj):
            return [[o['id'],o['kind'],o['candidate'],o['parts'],o['contacts'],o['choice']['selected']]for o in obj]
        same=collect(aa)==collect(bb)
        notes=sum(u['evidence']!=v['evidence']for u,v in zip(aa,bb))
        verified=read(out/k/'Building.verified.json')
        require(verified['sha']==sha(out/k/'Building.blend')and verified['parts']==b['parts'],'repeat verification')
        rows.append(dict(key=k,requests=responses[k],host_equal=eq,parts_equal=same,primary_metadata_changed=notes,n=b['group_count'],parts=b['parts'],verified=True))
        if not (eq and same):diffs.append(k)
    for s in st['sites']:
        require(read(out/s/'Scene.verified.json')['sha']==sha(out/s/'Scene.blend'),'unverified scene')
    result=dict(cohort=len(rows),reply_matches=sum(responses.values()),same=len(rows)-len(diffs),diffs=diffs,groups=sum(d['n']for d in rows),parts=sum(d['parts']for d in rows),rows=rows,release=sha(reference/'locked.json'),trial=sha(out/'locked.json'))
    print(json.dumps(result,ensure_ascii=False))
    (root/'source_check.json').write_text(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':
    name=sys.argv[1];require(re.fullmatch('[A-Za-z0-9_-]+',name),'tag')
    compare(ROOT/'work'/name,ROOT/'delivery/physical')
