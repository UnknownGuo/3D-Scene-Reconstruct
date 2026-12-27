"""Immutable Poly Haven input locks and our normalized geometry cache."""
import re,json
from pathlib import Path
import polyhaven_cache as ph

ROOT=Path(__file__).resolve().parent
LOCAL=ROOT/'cc0'
FIRST=ROOT.parents[1]/'assets/cache'

def fetch(identifier,online):
    if not re.fullmatch('[a-z0-9_]+',identifier): raise ValueError('invalid model key')
    root=FIRST if (FIRST/identifier/'gltf/1k/asset-lock.json').is_file() else LOCAL
    rec=ph.download(identifier,root,'gltf','1k',online and root==LOCAL)
    if rec['id']!=identifier or rec['license']!='CC0-1.0':raise ValueError('unverified license')
    return rec,root/identifier/'gltf/1k'/ph.safe_path(rec['entry'])

MODELS=['street_lamp_01','modular_chainlink_fence','modular_electricity_poles','street_lamp_02',
        'painted_wooden_bench','wooden_picnic_table','large_iron_gate','concrete_road_barrier','modular_street_seating']

def prefetch(keys,online):
    results=[];catalog=None
    for key in keys:
        try:
            try:
                rec,p=fetch(key,False)
                how='cached'
            except FileNotFoundError:
                if not online:raise
                if catalog is None:catalog=ph.query('/assets?t=models')
                if key not in catalog:raise FileNotFoundError('no exact CC0 catalog match')
                rec,p=fetch(key,True);how='downloaded'
            row=dict(id=key,status=how,lock=str(p.parent/'asset-lock.json'),license=rec['license'],page=rec['page'])
        except Exception as e:
            row=dict(id=key,status='unavailable',reason=repr(e))
        results.append(row)
    return results

if __name__=='__main__':
    rows=prefetch(MODELS,True)
    (ROOT/'catalog.json').write_text(json.dumps(rows,indent=2))
    print(json.dumps(rows))


import sys,hashlib
sys.path.insert(0,str(ROOT/'vendor'))
import numpy as np
import trimesh as tm

SPECS={
    'lamp':('street_lamp_01','metal',4100),
    'pole':('modular_electricity_poles','metal',3800),
    'fence':('modular_chainlink_fence','metal',600),
    'post':('modular_chainlink_fence','metal',240),
    'gate':('large_iron_gate','metal',8000),
    'bench':('painted_wooden_bench','wood',800),
    'low_bench':('modular_street_seating','wood',7200),
    'picnic_table':('wooden_picnic_table','wood',4200),
    'barrier':('concrete_road_barrier','concrete',1600)}


def clean(m):
    m.update_faces(m.nondegenerate_faces(height=1e-6)&m.unique_faces());m.remove_unreferenced_vertices()
    return m


def topology(m):
    n=np.bincount(m.edges_unique_inverse)
    return dict(nonmanifold_edges=int(sum(n>2)),open_edges=int(sum(n==1)),degenerate=int(sum(m.area_faces<1e-12)),
                vertices=len(m.vertices),triangles=len(m.faces),oriented=bool(m.is_winding_consistent))


def normalize(kind,folder,online=False):
    key,material,target=SPECS[kind];rec,p=fetch(key,online)
    a=tm.load_scene(p,skip_materials=True);pieces=[];names=[]
    # Node suffixes in multi-material imports may be random: process ordered glTF geometry IDs.
    for n in sorted(a.graph.nodes_geometry,key=lambda x:a.graph[x][1]):
        mat,g=a.graph[n];piece=a.geometry[g].copy().apply_transform(mat)
        if kind=='low_bench':
            if n not in ('seat_bench','legs_single'):continue
            piece.apply_translation([-piece.bounds[:,0].mean(),0.,0.])
            if n=='legs_single':
                piece.vertices[:,1]*=.425/piece.bounds[1,1]
                pieces.append(piece.copy().apply_translation([-.79,0,0]));names.append(g)
                piece.apply_translation([.79,0,0])
        if kind=='pole' and (not n.startswith('preset_02_') or n.startswith(('preset_02_connection_large','preset_02_connection_small'))):continue
        if kind=='post' and n!='modular_chainlink_fence_post':continue
        # Only retain the metallic frame, not the opaque textured alpha plane across the whole span.
        if kind=='fence' and not (n.startswith('modular_chainlink_fence_double') and len(piece.faces)>100):continue
        pieces.append(piece);names.append(g)
    if not pieces:raise ValueError('no matching submesh')
    mesh=tm.util.concatenate(pieces);mesh.merge_vertices(digits_vertex=6);clean(mesh)
    full=topology(mesh)
    if kind=='gate':
        # Discard ornamental subassemblies, never a whole leaf; avoid collapsing filigree into non-manifold steel.
        mesh=tm.util.concatenate([c for c in mesh.split(only_watertight=False,repair=False) if c.extents.max()>.5])
    if len(mesh.faces)>target:
        mesh=clean(mesh.simplify_quadric_decimation(face_count=target,aggression=5))
    topo=topology(mesh)
    v=np.ascontiguousarray(mesh.vertices[:,[0,2,1]],dtype='f8');v[:,1]*=-1
    if kind=='picnic_table':v[:,:2]=v[:,[1,0]]*[1,-1]
    origin=(v.min(0)+v.max(0))*.5;origin[2]=v[:,2].min();v-=origin
    if not np.isfinite(v).all() or topo['degenerate'] or topo['nonmanifold_edges']:raise ValueError((kind,full,topo))
    out=folder/(kind+'.npz');folder.mkdir(exist_ok=True)
    np.savez_compressed(out,v=v,f=mesh.faces.astype('i4'))
    row=dict(id=key,kind=kind,material=material,provider=rec['provider'],license=rec['license'],authors=rec['authors'],
        terms=rec['terms_url'],link=rec['page'],source_lock=str(p.parent/'asset-lock.json'),selected_geometry=names,
        units='m',up='+Z',axis='long dimension +X, front +Y (canonical)',origin='bottom center',
        sha256=hashlib.sha256(out.read_bytes()).hexdigest(),dimensions=np.ptp(v,axis=0).tolist(),
        registration='external_open_visual_components',source_topology=full,topology=topo)
    out.with_suffix('.json').write_text(json.dumps(row,ensure_ascii=False,indent=2))
    return row


KEYWORDS={'lamp':['street lamp','street light'],'pole':['electricity poles','utility pole'],
          'fence':['fence','guardrail','railing'],'gate':['gate'], 'bench':['bench','street seating'],
          'picnic_table':['picnic table'],'barrier':['road barrier','barricade']}

def shortlist(online=False):
    # An explicit catalog refresh does not make an unregistered style placeable.
    local={}
    for k in MODELS:
        try:local[k]=fetch(k,False)[0]
        except FileNotFoundError:pass
    net=ph.query('/assets?t=models') if online else {}
    matches={}
    for label,queries in KEYWORDS.items():
        rows=[]
        for k in sorted(set(net)|set(local)):
            header=net.get(k,local.get(k,{}));title=header.get('name',header.get('title',k))
            direct=set(re.findall('[a-z0-9]+',(k+' '+title).lower()))
            tags=set(re.findall('[a-z0-9]+',' '.join(header.get('tags',[])).lower()))
            level=max([2 if set(q.split())<=direct else 1 if set(q.split())<=direct|tags else 0 for q in queries])
            if not level:continue
            rows.append(dict(id=k,source='locked' if k in local else 'catalog',provider='Poly Haven',
                url='https://polyhaven.com/a/'+k,license=ph.LICENSE,registered=k in {s[0] for s in SPECS.values()},match=level))
        matches[label]=sorted(rows,key=lambda r:(not r['registered'],-r['match'],r['id']))
    return dict(keywords=KEYWORDS,api=ph.API+'/assets?t=models',queried_models=len(net),local_models=len(local),matches=matches,
                terms=ph.TERMS_URL,license=ph.LICENSE_URL,unmapped='manual registration required for unvalidated component layout')
