"""Only the intersection of the former modeling register and the official
modeling records is eligible. No access to archived held-out/reserve images."""
from coreio import *
import itertools
from collections import Counter
from pathlib import Path
B=Path(os.environ['B']);W=Path(os.environ['W']);BASE=W/'meta/stage3'
def run():
    s='plymouth';d=P/'outdoor/jobs'/s/'first'
    original=load(d/'source.json');require(fingerprint(original['files'])==original['digest'],'old source modified')
    groups=load(B/'batch'/s/'job.json')
    allowed={t['name']for t in groups['frames'] if t['role']=='modeling'}
    verified=load(B/'batch'/s/'scene.json');require(verified['binding']['modeling_only'],'unregistered imagery')
    names=load(d/'undistorted.json')['images']
    center=np.array([68.,-90.]);radius=48.
    eligible=[]
    for t in original['files']:
        if t['role']!='model'or t['name']not in allowed or t['name']not in names:continue
        pitch=np.radians(t['gimbal_pitch']);yaw=np.radians(t['gimbal_yaw']);xy=np.r_[t['x'],t['y']]+max(t['z']-8.,0.)/np.tan(-pitch)*np.r_[np.sin(yaw),np.cos(yaw)]
        if np.linalg.norm(xy-center)>radius:continue
        eligible.append(t)
    runs=[]
    for _,q in itertools.groupby(enumerate(eligible),lambda v:int(v[1]['name'][1:7])-v[0]):
        runs.append([v for i,v in q])
    hold=[j for j,r in enumerate(runs) if len(r)>=5 and np.mean([t['gimbal_pitch']for t in r])<-80]
    require(len(hold)>1,'insufficient known-view test')
    rows=[]
    for j,records in enumerate(runs):
        for t in records:
            role='check'if j==hold[0]else 'reserve'if j==hold[-1]else 'model'
            rows.append(dict(rel_path=t['rel_path'],sha256=t['sha256'],role=role,flight_group=j,old_id=t['name'],dt=t['dt']))
    source=dict(root=original['root'],source_type='prior modeling-only intersection',authorization=[str(d/'source.json'),str(d/'undistorted.json'),str(B/'batch'/s/'job.json')],source_digests=[sha(d/'source.json'),sha(d/'undistorted.json'),sha(B/'batch'/s/'job.json')],selection=dict(reference_offset_m=center,radius_m=radius),rows=rows)
    file=BASE/'known.catalog.json';save(file,source)
    cfg=dict(key='control_raw',run='v1',catalog=file.name,catalog_sha256=sha(file),scope='development',coordinate_offset='median camera GPS',require_raw=True)
    save(BASE/'known.json',cfg)
    log('approved prior modeling inputs',len(rows),Counter(r['role']for r in rows),'cross-check',hold[0],hold[-1])
if __name__=='__main__':run()
