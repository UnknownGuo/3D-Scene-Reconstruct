from pathlib import Path
from core import *
import sys
from materialize import build
X=Path(__file__).resolve().parents[1]
for s in sys.argv[1:]:
 d=X/'joined8'/s;source=d/'patches/plan.json';a=load(source);assert sha(source)==load(d/'rt/manifest.json')['bundle']['patch'];a['assignments']=[];plan=source.with_name('uniform.json');assert not plan.exists();save(plan,a);build(d/'carrier/rt',d/'welded/rt',[plan]);assert load(d/'welded/rt/manifest.json')['mode']=='welded'
