"""Bake isolated candidate Blender scenes and test the local edit boundary."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import bpy
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
P12=ROOT.parents[3]/"pipeline/pilots/product12-20261226-Oc24T5Uq"
PALETTE={
    "concrete":(.56,.54,.48),"brick":(.39,.19,.11),"roof_metal":(.36,.42,.46),
    "tile":(.44,.19,.13),"metal":(.36,.43,.47),"glass":(.10,.19,.25),
    "frame":(.69,.69,.65),"door":(.30,.18,.11),"steel":(.37,.43,.47),
    "solar":(.04,.11,.18),"enamel":(.70,.73,.70),"dark":(.12,.14,.14),
}

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def read(p):
    return json.loads(p.read_text())

def primitive(kind):
    if kind=="box":
        xy=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*.5
    else:
        t=np.arange(24)*np.pi/12
        xy=np.c_[np.cos(t),np.sin(t)]*.5
    n=len(xy)
    v=np.r_[np.c_[xy,np.full(n,-.5)],np.c_[xy,np.full(n,.5)]]
    f=[]
    for i in range(1,n-1):
        f.extend([[0,i+1,i],[n,n+i,n+i+1]])
    for i in range(n):
        j=(i+1)%n
        f.extend([[i,j,j+n],[i,j+n,i+n]])
    return v,f

PRIMS={k:primitive(k) for k in ("box","cylinder")}

def color(key):
    name="LoD3 "+key
    m=bpy.data.materials.get(name)
    if m is None:
        m=bpy.data.materials.new(name)
        m.diffuse_color=(*PALETTE.get(key,PALETTE["concrete"]),1)
        if key in {"glass","steel","metal"}:
            m.metallic=.15 if key=="glass" else .45
        m.roughness=.24 if key in {"glass","metal","steel"} else .60
    return m

def collection(parent,name):
    c=bpy.data.collections.new(name)
    parent.children.link(c)
    return c

def add_mesh(p,collection,name,vertices,faces,material):
    mesh=bpy.data.meshes.new(name)
    mesh.from_pydata(vertices,[],faces)
    mesh.update()
    ob=bpy.data.objects.new(name,mesh)
    if material:
        mesh.materials.append(color(material))
    collection.objects.link(ob)
    if p is not None:
        ob.parent=p
    return ob

def signature(ob):
    a=np.empty(16,"f")
    a[:]=[v for row in ob.matrix_world for v in row]
    data=a.tobytes()
    if ob.type=="MESH":
        points=np.empty(3*len(ob.data.vertices),"f")
        ob.data.vertices.foreach_get("co",points)
        loops=np.empty(len(ob.data.loops),"i")
        ob.data.loops.foreach_get("vertex_index",loops)
        data+=points.tobytes()+loops.tobytes()
    data+=json.dumps({k:ob[k] for k in ob.keys() if isinstance(ob[k],(str,float,int,bool))},sort_keys=True).encode()
    return hashlib.sha256(data).hexdigest()

def verify(path,result,source_hash,key):
    bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False)
    ons=bpy.context.scene
    locked=bpy.data.scenes["02 · Sealed host reference"]
    assert ons["host_source_sha"]==source_hash
    assert len(locked.objects)==1
    groups={o["stable_id"]:o for o in ons.objects if o.type=="EMPTY" and "stable_id" in o}
    assert set(groups)=={o["id"] for o in result["objects"]}
    total=0
    for q in result["objects"]:
        o=groups[q["id"]]
        assert len(o.children)==len(q["parts"])
        assert all(p.data.users==1 and p.parent==o for p in o.children)
        total+=len(o.children)
    check={"sealed_host_file_sha":source_hash,"mesh_and_group_readback":True,"parts":total}
    if result["arm"].startswith("G3") and groups:
        target=next(iter(groups.values()))
        keep=[o for o in ons.objects if o!=target and o.parent!=target]
        before={o.name:signature(o) for o in keep}
        keep_sealed={o.name:signature(o) for o in locked.objects}
        uid=target["stable_id"]
        # Test actual editing on a separate copy. The parent and all its child
        # pieces can be moved together. Every non-target object must round-trip.
        target.location.x+=.12
        bpy.context.view_layer.update()
        with tempfile.TemporaryDirectory(dir=ROOT/"logs") as tmp:
            trial=Path(tmp)/"edit-test.blend"
            bpy.ops.wm.save_as_mainfile(filepath=str(trial),compress=True)
            bpy.ops.wm.open_mainfile(filepath=str(trial),load_ui=False)
            scene=bpy.context.scene
            changed=next(o for o in scene.objects if o.type=="EMPTY" and o.get("stable_id")==uid)
            assert abs(changed.location.x-.12)<1e-6
            after={o.name:signature(o) for o in scene.objects if o!=changed and o.parent!=changed}
            assert before==after
            assert keep_sealed=={o.name:signature(o) for o in bpy.data.scenes["02 · Sealed host reference"].objects}
        check["edit_save_reopen"]=dict(id=uid,changed_group_m=.12,untouched_objects=len(before),
                                       result="passed",scope="parts parent transform; does not relocate wall hole")
    return check

def export(folder):
    q=read(folder/"result.json")
    key=q["key"]
    baseline=P12/"buildings/final4h/lod22"/(key+".npz")
    seal=read(P12/"revision2/takeover_r5/evidence/stage2_receipt.json")
    site,bid=key.split("/")
    digest=sha(baseline)
    assert seal["sites"][site]["planes"][bid]["source_sha"]==digest
    bpy.ops.wm.read_factory_settings(use_empty=True)
    active=bpy.context.scene
    active.name="01 · Pilot "+q["arm"]
    active["host_source_sha"]=digest
    active["scope"]="engineering development ablation"
    active["key"]=key
    active.unit_settings.system="METRIC"
    active.unit_settings.length_unit="METERS"
    pristine=bpy.data.scenes.new("02 · Sealed host reference")
    pristine.unit_settings.system="METRIC"
    pristine["host_source_sha"]=digest
    with np.load(baseline,allow_pickle=False) as g:
        transform=g["transform"]
        xyz=g["v"]@transform[:3,:3].T+transform[:3,3]
        body=add_mesh(None,pristine.collection,"P12 source shell",xyz,g["f"],None)
        header=json.loads(str(g["header"]))
        for k in header["materials"]:
            body.data.materials.append(color(k))
        body.data.polygons.foreach_set("material_index",g["mat"].astype("i"))
        source=body.data.attributes.new(name="source_code",type="INT",domain="FACE")
        source.data.foreach_set("value",g["evidence"].astype("i"))
        region=body.data.attributes.new(name="region_id",type="INT",domain="FACE")
        region.data.foreach_set("value",g["groups"].astype("i"))
    cs=collection(active.collection,"00 · Derived host")
    modeled=collection(active.collection,"01 · Photo-supported objects")
    inferred=collection(active.collection,"02 · Pattern-inferred objects")
    with np.load(folder/"mesh.npz",allow_pickle=False) as g:
        ob=add_mesh(None,cs,"Modeling shell",g["xyz"],g["f"],"concrete")
        ob["host_source_sha"]=digest
        ob["derived"]=True
        ob["apertures"]=json.dumps(q["openings"])
    for o in q["objects"]:
        name=o["id"]+" · "+o["kind"]
        layer=inferred if o.get("source")=="pattern_inferred" else modeled
        group=bpy.data.objects.new(name,None)
        layer.objects.link(group)
        group["stable_id"]=o["id"]
        group["kind"]=o["kind"]
        group["geometry_source"]="inferred"
        group["evidence_role"]="pattern" if layer is inferred else "photo_supported_candidate"
        group["host_key"]=key
        group["requires_aperture"]=bool(o.get("cut"))
        for i,p in enumerate(o["parts"]):
            if p["shape"]=="mesh":
                v=np.asarray(p["vertices"])
                faces=p["triangles"]
            else:
                v,faces=PRIMS[p["shape"]]
                v=v*np.asarray(p["size"])
            xyz=v@np.asarray(p["rotation"]).T+p["pos"]
            ob=add_mesh(group,layer,f"{o['id']}.{i:03}.{p['name']}",xyz,faces,p["mat"])
            ob["geometry_source"]=p.get("source","inferred")
            ob["basis"]=p.get("basis","prior")
    path=folder/"candidate.blend"
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(path),compress=True)
    check=verify(path,q,digest,key)
    check["blend_sha"]=sha(path)
    (folder/"reopen.json").write_text(json.dumps(check,indent=2)+"\n")
    print(key,q["arm"],len(q["objects"]),check,flush=True)

def main(last):
    allowed=["G0","G1","G2","G3"]
    allowed={"G3_preview"} if last=="G3_preview" else set(allowed[:allowed.index(last)+1])
    for folder in sorted((ROOT/"results").glob("*/*/G*")):
        if folder.name not in allowed or not (folder/"result.json").is_file():
            continue
        export(folder)

if __name__=="__main__":
    main(sys.argv[sys.argv.index("--")+1])
