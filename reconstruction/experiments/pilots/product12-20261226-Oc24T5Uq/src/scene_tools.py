"""Local package quick start for sionna-rt 2.2. Run inside the RT directory or import this module."""
from pathlib import Path
import json,math
import numpy as np
if __package__:
    from .rtmodel import FACETS,frequency_params
    from .geo import to_local,from_local,to_enu,enu_to_local
else:
    from rtmodel import FACETS,frequency_params
    from geo import to_local,from_local,to_enu,enu_to_local
HERE=Path(__file__).resolve().parent
def info(path=None):
    return json.loads((Path(path or HERE)/'manifest.json').read_text(encoding='utf8'))
def load(directory=None,frequency_hz=None,*,exclude=()):
    """Configured radio properties from materials.json overwrite the XML defaults at load time."""
    from sionna.rt import load_scene
    d=Path(directory or HERE).resolve();meta=info(d)
    cfg=json.loads((d/'materials.json').read_text(encoding='utf8'))
    f=float(cfg['reference_frequency_hz'] if frequency_hz is None else frequency_hz)
    if not math.isfinite(f) or f<=0:raise ValueError('Positive frequency required')
    scene=load_scene(str(d/meta['scene']),merge_shapes=False)
    scene.frequency=f
    for name in {row['material']for row in meta['objects']}:
        bsdf=scene.radio_materials['field_'+name]
        for k,val in frequency_params(cfg,name,f).items():setattr(bsdf,k,val)
    if set(scene.objects)!={r['id']for r in meta['objects']}:raise ValueError('Object registration mismatch')
    if isinstance(exclude,str):exclude=(exclude,)
    names=set()
    for identifier in exclude:
        names.update(_family(meta,identifier))
    if names:
        original=set(scene.objects)
        scene.edit(remove=sorted(names))
        if set(scene.objects)!=original-names:raise ValueError('In-memory ablation changed additional IDs')
    return scene
def _family(meta,object_id):
    if object_id not in meta['entities']:raise KeyError(object_id)
    ids={object_id};changed=True
    while changed:
        before=len(ids)
        for key,data in meta['entities'].items():
            link=data['meta']
            if link.get('parent')in ids or link.get('assembly')in ids:ids.add(key)
        changed=len(ids)>before
    return sorted({k for name in ids for k in meta['entities'][name]['children']})
def assembly(object_id,directory=None):
    """Expand a body, crown or bridge into the shapes of all of its physical parts."""
    return _family(info(directory),object_id)
def components(object_id,directory=None):
    m=info(directory)
    if object_id not in m['entities']:raise KeyError(object_id)
    return m['entities'][object_id]['children']
def groups(object_id,directory=None):
    d=Path(directory or HERE)
    m=info(d);it=next(r for r in m['objects']if r['id']==object_id)
    return np.memmap(d/m['face_labels'],mode='r',dtype=FACETS,offset=it['face_start']*FACETS.itemsize,shape=(it['faces'],))
def solver_options(directory=None):
    return info(directory)['solver_options'].copy()
def scoped_mask(scene,paths,with_edge,directory=None):
    """Separate disjoint sets for single-interaction traces with/without free-edge diffraction.
    With edge=True keep only diffraction on registered halves. On the other pass keep everything else.
    This does not combine channel coefficients or enable free edges globally in the welded package.
    """
    from sionna.rt import InteractionType
    cfg=info(directory)
    if cfg['mode']!='material_split':raise ValueError('Expected a split variant')
    obj=paths.objects.numpy();kind=paths.interactions.numpy();valid=paths.valid.numpy()
    if len(obj)!=1:raise ValueError('Single-interaction test, max_depth must be one')
    keys=[int(scene.objects[q].object_id)for rec in cfg['split_entities'].values()for q in rec['shape_ids']if q in scene.objects]
    wanted=(kind[0]==InteractionType.DIFFRACTION)&np.isin(obj[0],keys)
    return valid&(wanted if with_edge else ~wanted)
if __name__=='__main__':
    s=load()
    print('Loaded',len(s.objects),'objects with',len(s.radio_materials),'radio materials.')
    print('PathSolver options',solver_options())
