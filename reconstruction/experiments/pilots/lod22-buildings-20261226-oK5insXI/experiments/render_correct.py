from pathlib import Path
p=Path('src/render.py')
s=p.read_text().replace("K=d['K'];assert abs(K[0,0]-K[1,1])<.01","""K=d['K'];aspect=float(K[0,0]/K[1,1])
        assert .90<aspect<1.1
        sc.render.pixel_aspect_x=max(1.,1./aspect);sc.render.pixel_aspect_y=max(1.,aspect)""").replace("float((K[1,2]-h*.5)/w)","float((K[1,2]-h*.5)*aspect/w)")
s=s.replace("    for o in sc.objects:\n        if o.type=='LIGHT'", """    for m in bpy.data.materials:
        rgba=tuple(m.diffuse_color)
        m.use_nodes=True
        for node in m.node_tree.nodes:
            if node.type=='BSDF_PRINCIPLED':
                node.inputs['Base Color'].default_value=rgba
                node.inputs['Roughness'].default_value=.8
    sc.render.pixel_aspect_x=1.;sc.render.pixel_aspect_y=1.
    for o in sc.objects:
        if o.type=='LIGHT'""").replace('(-.35,.72,-1)','(-.42,.95,-.76)').replace("default_value=.66","default_value=.55")
p.write_text(s)
