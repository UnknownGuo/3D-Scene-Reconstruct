"""Independent default-off / all-layer readback for every object (no save)."""
import bpy,sys,json,hashlib,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path('../blender').resolve()));from model_contract import attribute,record,require
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();s=bpy.context.scene;path=Path(bpy.data.filepath);man=path.parent/'rt/manifest.json';m=json.loads(man.read_text());ev=record(s.view_layers[2]);bpy.context.window.view_layer=s.view_layers[2];v=bpy.context.view_layer;v.update();g=bpy.data.node_groups['R2 · 来源分层开关'];dest=Path('audit/switch5',m['site']+'.json');dest.parent.mkdir(parents=True,exist_ok=True);assert not dest.exists();ids=sorted(ev);assert ids==sorted(m['entities']) and s['radio_hash']==sha(man) and all(x.modifiers['R2 provenance'].node_group==g for x in ev.values());labels=m['source_labels'];assert not any(g.nodes['hide_'+x].boolean for x in labels)
rows={};errors=[]
for code,t in list(enumerate(labels))+[(-1,'restore')]:
 if code>=0:g.nodes['hide_'+t].boolean=True
 v.update();ng=bpy.context.evaluated_depsgraph_get();total=0;kept=0;tested=0
 for k in ids:
  obj=ev[k];tag=attribute(obj.data,'source_code');want=tag[tag!=code];actual=obj.evaluated_get(ng).data;total+=len(tag);kept+=len(actual.polygons);tested+=1
  if len(actual.polygons)!=len(want) or (len(want) and not np.array_equal(np.bincount(attribute(actual,'source_code'),minlength=len(labels)),np.bincount(want,minlength=len(labels)))):errors.append([k,t,len(want),len(actual.polygons)])
 if code>=0:rows[t]=dict(tested=tested,total=total,kept=kept);g.nodes['hide_'+t].boolean=False
 print(t,tested,total,kept,len(errors),flush=True)
dest.write_text(json.dumps(dict(hash=sha(path),radio=sha(man),ids=ids,code=sha(__file__),tests=rows,can_restore=total==kept and all(not g.nodes['hide_'+x].boolean for x in labels),errors=errors),indent=1));assert not errors,errors[:6]
