from foundation import *
from meshcraft import *
from audit import *
from collections import Counter
for tag in ['village_farm','plymouth','b_block']:
 os.chdir(ROOT/'batch'/tag);b=load('inventory.json');db=bundles(src(load('scene.json')['coarse']))
 for k,c in b.items():
    d=Path('objects')/k
    if not (d/'fit_report.json').is_file():continue
    q=load(d/'fit_report.json')
    if not q.get('issues'):continue
    c['movable_intermediate']=True
    try:
        if tag=='b_block' or not (d/'fit.json').exists():continue
        R=load(d/'fit.json')
        roof,opt,walls,qa=assemble(R,c)
        def t(x):return x[0][x[1]].astype(float)
        S=np.vstack([t(walls['.wall']),t(roof)])
        print(tag,k,'ok',qa['.wall']['min_area_m2'],len(checks.intersect(S,S,True)[0]))
    except Exception as e:print(tag,k,'rejected',str(e)[:110])
