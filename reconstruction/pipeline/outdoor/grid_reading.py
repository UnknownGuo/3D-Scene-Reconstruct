"""Publish private test evidence only after all three label sets have been sealed."""
from coreio import *
from witness import confirm
def grid_result(sites,run,push):
    require(re.fullmatch('[a-zA-Z0-9_-]+',run),'trial key')
    root=X/'witnessed'/(run+'-grid')
    ref=X/'witnessed'/(run+'.json');witness=confirm(ref)
    evaluations=load(root/'score.json')
    labels=load(root/'labels.json')
    sheet=load(root/'sheet.json')
    require(sheet['releases']==evaluations['release']==sha(ref) and labels['sheet']==sha(root/'sheet.json'),'incorrect image evidence')
    require(evaluations['labels']==sha(root/'labels.json') and sheet['policy']==sha(X/'PHOTO_GRID.md'),'unsealed checks')
    require(sheet['code']==sha(X/'grid_check.py'),'wrong check version')
    require(set(evaluations['sites'])==set(s['code']for s in sites),'incomplete site collection')
    for d in sites:
        k=d['code'];trial=witness['sites'][k]
        require(trial['batch']==d['batch'],'incorrect evaluated scene')
        audit=sheet['batches'][k];source=path_for(k,d['batch'])
        require(audit['query']==sha(source/'evaluation/result.json'),'poses changed')
        grid=evaluations['sites'][k].copy();samples=[]
        frames=grid.pop('frames')
        require(len(frames)==len(audit['frames']),'skipped checks')
        for i,(t,u)in enumerate(zip(frames,audit['frames'])):
            require(t['name']==u['name'] and t['labels']==labels['answers'][k][t['name']],'image labels')
            tag=dict(frame=t['name'])
            for f,v in [('media',t),('markers',u)]:
                path=root/k/v['file'];require(path.parent==(root/k)and sha(path)==v['digest'],'evidence changed')
                key='grid-'+f+'-'+str(i);tag[f]=key
                d['files'][key]=push(path,'assets/'+k+'-'+key+'.jpg')
            samples.append(tag)
        d['grid']=dict(grid,samples=samples)
