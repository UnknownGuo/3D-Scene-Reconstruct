"""Use the exact same verified coarse model for a new building-review protocol. Keep earlier attempts intact."""
from coreio import *
from lock_scene import mutable
from competition import run
def fork(root,dest):
    require(root!=dest,'input must stay intact')
    require(not (root/'evaluation').exists() and not (root/'freeze.json').exists(),'no post-audit forks')
    mutable(dest)
    require((root/'assembly/qa.json').is_file(),'unfinished scene')
    qa=load(root/'assembly/qa.json')
    require(not qa['errors'] and sha(root/'assembly/Scene.blend')==qa['sha'],'unchecked scene')
    plan=dict(source=str(root),coarse=qa['sha'],controller=sha(X/'competition.py'),initial_agent=sha(X/'architect.py'),protocol=sha(X/'AGENT_REVIEW.md'))
    if (dest/'fork.json').exists():require(load(dest/'fork.json')==plan,'new folder required')
    else:save(dest/'fork.json',plan)
    for n in ['source.json','alignment.json','matches.db','dense_plan.json','depth.json','fusion.json','undistorted.json','semantic.json','models.json','matches.json','features.json','mvs','photos','sparse','metric','masks','geometry','map','assembly','diagnostics']:
        p=dest/n
        if not p.is_symlink():
            require(not p.exists(),'existing unrelated assets');p.symlink_to(root/n)
        require(p.resolve()==(root/n).resolve(),'changed upstream stage')
if __name__=='__main__':
    s,b,c,*target=sys.argv[1:]
    source=path_for(s,b);dest=path_for(s,c)
    with exclusive(dest,'agent'):
        fork(source,dest)
        run(dest,target[0] if target else None)
