from tile_views import *
from adaptive import tools,clone
from bake import layout
import evidence_tools
from architect import detail_image
if __name__=='__main__':
    q=Scene(path_for(*sys.argv[1:3]),False)
    where=X/'checks'/q.key/sys.argv[3]
    out=where/sys.argv[4]
    require(not out.exists(),'fresh output')
    out.mkdir()
    test=clone(evidence_tools,toolset=tools)
    for score,r,plan in load(where/'cameras.json'):
        k=r['id'];v=TileEvidence(q,r,plan);a,b=test.analyze(v)
        save(out/(k+'-analysis.json'),a)
        log(k,'base',round(a['original']['loss'],3),{n:(round(row['score'],3),row['valid'])for n,row in a['options'].items()},a['rejected'])
        for n,body in b.items():
            if n!='facets':continue
            checks=body.checks()
            log(k,n,checks['faces'],body.details['profile'],body.details['fit'],layout(body,72,2304)[-3:])
            body.export(out/k)
            writepic(out/(k+'.png'),detail_image(body,[31,46],910,680))
        del v
