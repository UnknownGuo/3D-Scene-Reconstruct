"""Geometry and UV smoke test. Does not claim an agent decision."""
from bake import *
from wall_tools import propose_wall
if __name__=='__main__':
    q=Scene(path_for(*sys.argv[1:3]),False)
    _,rec,cs=candidates(q)[0];e=Evidence(q,rec,cs)
    info,bodies=analyze(e)
    for tool in sys.argv[3:]:
        if tool not in bodies:continue
        b=bodies[tool];n,p=propose_wall(e,b)
        if p['valid']:b=n
        out=q.root/'previews'/b.name
        c,r=bake(e,b,out)
        save(out/'wall_test.json',p)
        for angle in [32,-46]:
            img=paint(c.tri,look(c.tri,angle,38),uv=c.color_uv,atlas=c.atlas,ortho=True)[0]
            writepic(out/('look%d.png'%angle),img)
        writepic(out/'comparison.png',e.pair(e.initial,c,3))
        log(b.name,r['roof'],r['walls'],e.compare(c)['mae'])
