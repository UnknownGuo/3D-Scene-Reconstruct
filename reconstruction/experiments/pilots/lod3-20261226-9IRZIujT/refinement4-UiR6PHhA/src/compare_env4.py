"""Check the whole four-phase chain, including the identities of rerendered sources.
Differences in evidence metadata are itemized separately and never counted as geometry matches by themselves.
"""
from compare_ext4 import *
def diffs(left,right,path=''):
    if isinstance(left,dict)and isinstance(right,dict):
        for k in sorted(set(left)|set(right)):
            label=path+'.'+k if path else k
            if k not in left or k not in right:yield label
            else:yield from diffs(left[k],right[k],label)
    elif isinstance(left,list) and isinstance(right,list) and len(left)==len(right):
        for a,b in zip(left,right):yield from diffs(a,b,path+'[]')
    elif left!=right:yield path
def compare_last(tag):
    need(D==SOURCE and re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,60}',tag),'bad run name')
    folder=D/'work'/tag
    need(not folder.is_symlink()and (folder/'.offline').exists() and (folder/'.delivered').is_file(),'expected verified offline run')
    old=load(folder/'derivative_check.json');targets=load(folder/'requested_buildings.json');reg=readlist()
    need(old['keys']==targets==list(load(folder/'inventory/cohort.json')['rows'])and len(targets)==len(set(targets))==old['cohort'],'roster change')
    need(old['primary']==digest(folder/'source_check.json') and old['modeling_only'] and not old['formal'],'stale peer')
    link=old['layers']['detailed']
    need(link['release']==digest(D/'delivery/detailed/locked.json')and link['trial']==digest(folder/'delivery/detailed/locked.json'),'prior identity')
    result=phase('envelope',folder,link['release'],link['trial'],reg,targets)
    counts=Counter();by={};label='envelope'
    for k,r in result['rows'].items():
        if not r['metadata_changed']:continue
        def obj(where):
            return {o['id']:o['evidence']for o in load(where/'delivery'/label/k/'assembly.json')['objects']if o['active']}
        ref=obj(D);redo=obj(folder);sub={}
        for uid in r['metadata_changed']:
            fields=sorted(set(diffs(ref[uid],redo[uid])))
            need(fields,'missing changed field')
            counts.update(fields);sub[uid]=fields
        by[k]=sub
    same=sorted(set(old['same_all'])-set(result['diffs']))
    summary=dict(tag=tag,cohort=len(targets),previous=digest(folder/'derivative_check.json'),keys=targets,reply_matches=old['reply_matches'],
        final=result,metadata=dict(counts=counts,by_key=by),same_all=same,modeling_only=True,formal=False,checked=now())
    write(folder/'envelope_check.json',summary)
    print('FOUR STAGES',len(same),'of',len(targets),'same geometry, fittings and choices across four versions',counts,flush=True)
if __name__=='__main__':compare_last(sys.argv[1])
