from foundation import *
for tag,az,el,scale,ids in [('tower',-23,26,22,['0055','0072','0058']),('village',167,35,20,['0444','0485','0097']),('home',-57,38,60,['0292','1335','0289'])]:
 p=ROOT/'runs'/tag
 c=load(p/'case.json');P=sh.from_geojson(c['roof']);coords=np.array(P.bounds).reshape(2,2)
 views=[r['id']for r in load(p/'frames.json')['frames']if r['id'][-4:] in ids];need(len(views)==len(ids),'display views')
 save(p/'display.json',dict(az=az,el=el,scale=scale,centre=[*coords.mean(0),.61*c['z0']+.39*c['base']],frames=views))
for tag in ['tower','home','village','hall']:
 shutil.copyfile(ROOT/'runs'/tag/'display.json',ROOT/'config'/(tag+'_display.json'))
p=ROOT/'src/product.py'
s=p.read_text().replace("pack(c,load('bays.json'))","pack(c,load('shape.json' if Path('shape.json').exists() else 'bays.json'))")
p.write_text(s)
p=ROOT/'src/blend.py';s=p.read_text()
s=s.replace("rot=Quaternion((0,0,1),float(np.radians(159)))@Quaternion((1,0,0),float(np.radians(53)))","""disp=json.loads(Path('display.json').read_text())
rot=Quaternion((0,0,1),float(np.radians(disp['az'])))@Quaternion((1,0,0),float(np.radians(90.-disp['el'])))
for mat in bpy.data.materials:
    color=tuple(mat.diffuse_color)
    mat.use_nodes=True
    for node in mat.node_tree.nodes:
        if node.type=='BSDF_PRINCIPLED':
            node.inputs['Base Color'].default_value=color
            node.inputs['Roughness'].default_value=.8
""")
p.write_text(s)
p=ROOT/'native.sh'
s=p.read_text().replace('"$SIONNA_PY"','t=$(mktemp -d "$PWD/tmp/audit.XXXXXX")\n"$SIONNA_PY"').replace('--report verified_rt.json','--report "$t/verified_rt.json"\nmv "$t/verified_rt.json" verified_rt.json; rmdir "$t"')
p.write_text(s)
