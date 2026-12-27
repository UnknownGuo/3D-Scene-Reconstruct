from foundation import *
p=ROOT/'src/hypothesis.py'
s=p.read_text().replace('def relief(c,R,P,X):','''def veg_check(primary,xy,z):
    import views
    scores=[]
    for r in primary:
        cam,im=views.read(r)
        uv,d=views.project(cam,np.c_[xy,z])
        x,y=np.rint(uv).astype(int).T
        h,w=im.shape[:2]
        ok=(x>=0)&(x<w)&(y>=0)&(y<h)&(d>0)
        if ok.mean()<.66:continue
        b,g,r=im[y[ok],x[ok]].astype(float).T
        # Reject possible tree crowns when the proposed level is both weak and repeatedly leaf-coloured.
        scores.append(float(np.mean((2*g-r-b)/(r+g+b+1)>.08)))
    return scores
def relief(c,R,P,X):''')
s=s.replace("        boxes.append(dict(foot=sh.to_geojson(p),elevation=top,n=int(high.sum()),agree2=nviews,source='inferred',","""        greens=veg_check(primary,xy,Z)
        green_med=float(np.median(greens)) if greens else None
        q=dict(foot=sh.to_geojson(p),elevation=top,n=int(high.sum()),agree2=nviews,excess_green=green_med,source='inferred',""").replace("equipment class assigned.'))","""equipment class assigned.')
        if nviews<.75 and green_med is not None and green_med>.4:
            R.setdefault('blocked_relief',[]).append(dict(**q,reason='weak consistency and high green fraction across primary views'))
            continue
        boxes.append(q)""")
s=s.replace('B.update(roof_boxes=features','B.update(blocked_relief=R.get("blocked_relief",[]),roof_boxes=features')
p.write_text(s)
p=ROOT/'src/product.py';s=p.read_text()
mark=s.index("    plan['numbers'].update")
s=s[:mark]+"""    if Path('proposal.json').is_file():
        need(opt is None,'overlay and substitution must be disjoint')
        S=load('proposal.json')
        B=np.load('proposal.npz')
        plan['layers'].extend(['08 原场景与边界候选','09 只看候选单体'])
        for d in db.values():
            if 1 in d['layers'] and d['parent_id']!=k:d['layers'].append(8)
        for kind in ['wall','roof']:
            name=k+'.outline.'+kind
            db[name]=dict(uid=name,parent_id=k,cls='building',role=kind,source='inferred',status='development',variant='candidate',group=name,M=db[k+'.roof']['M'],layers=[8,9],frame_index=inputs,detail={})
            tag=B[kind+'_tag']
            ids=np.full(len(tag),slots.index('wall' if kind=='wall' else 'option'))
            if kind=='roof':
                ids[tag==900]=slots.index('wall')
                ids[(tag>=100)&(tag<500)]=slots.index('light_cap')
                ids[tag==904]=slots.index('curb')
            install(name,B[kind+'_v'],B[kind+'_f'],ids,{'segment':tag},dict(candidate_only=True,reason=S['infer_basis'],uncertain_wall_m=S['unsupported_wall_m'],
                evidence='proposal.json',em=False,ground_missing_m2=S['foundation']['missing_m2']))
        R['boundary_alternative']=True
        plan['numbers']['boundary_candidate']=k
"""+s[mark:]
s=s.replace("    install(k+'.roof',v,f,col","    if R['kind']!='parallel':col[tag==900]=slots.index('wall')\n    install(k+'.roof',v,f,col")
p.write_text(s)
p=ROOT/'src/blend.py';s=p.read_text()
s=s.replace('runpy.run_path(os.path.join(os.environ["CORE"],\'pack.py\'),run_name="__main__")','''# The frozen writer groups every roof of a common source together. When the alternate
# boundary occupies the same coordinates, isolate the subject from its neighbours in view 08.
writer=Path(os.environ['CORE'])/'pack.py'
code=writer.read_text()
keyline='g = collection(name, d["layers"])'
assert code.count(keyline)==1
code=code.replace(keyline,'g = collection(name + (" · "+u if len(p["layers"])>7 and d["parent_id"]==p.get("focus") else ""), d["layers"])')
exec(compile(code,str(writer),'exec'),dict(__name__="__main__"))''')
s=s.replace('if len(p[\'layers\'])>7:',"""if p['numbers'].get('boundary_candidate'):
    txt.write('08 将主模型中本栋替换为独立边界候选。09 仅看该候选。原模型、场景其他对象和电磁包保持隔离。橙色为待核屋盖，墙体同属推断。\\n')
elif len(p['layers'])>7:""")
s=s.replace("c.view_layer.objects.active=obj","""for o in sc.objects:
    if o.type=='MESH' and o.get('parent_id')==key:
        o.data.polygons.foreach_set('use_smooth',np.zeros(len(o.data.polygons),dtype=bool))
        o.data.update()
c.view_layer.objects.active=obj""")
p.write_text(s)
p=ROOT/'src/reopen.py';s=p.read_text()
s=s.replace("cand=[o for o in s.objects if o.name.startswith(k+'.hypothesis.')]","""alt=p['numbers'].get('boundary_candidate')==k
cand=[o for o in s.objects if o.name.startswith(k+'.hypothesis.') or o.name.startswith(k+'.outline.')]""")
s=s.replace('    assert v8-v1=={o.name for o in cand} and not v1-v8',"""    assert v8-v1=={o.name for o in cand}
    assert v1-v8==({k+'.wall',k+'.roof'} if alt else set())
    assert {o.name for o in s.view_layers[8].objects if o.type=='MESH'}=={o.name for o in cand}""")
p.write_text(s)
p=ROOT/'src/render.py';s=p.read_text().replace("extra=read('fit.json').get('optional')","extra=len(read('plan.json')['layers'])>7")
s=s.replace("    for o in sc.objects:\n        if o.type=='LIGHT'", """    for o in sc.objects:
        if o.type=='MESH' and o.get('parent_id')==k:
            o.data.polygons.foreach_set('use_smooth',np.zeros(len(o.data.polygons),dtype=bool))
            o.data.update()
        if o.type=='LIGHT'""")
p.write_text(s)
p=ROOT/'src/pixelcheck.py';s=p.read_text()
s=s.replace("    if extra:sel.extend([o for o,d in db.items() if o.startswith(k+'.hypothesis.')])","""    if extra and k+'.outline.roof' in db:sel=[k+'.outline.wall',k+'.outline.roof']
    elif extra:sel.extend([o for o,d in db.items() if o.startswith(k+'.hypothesis.')])""")
s=s.replace("    return models","    if load('fit.json').get('boundary_alternative'):models['boundary']=model('.',c,True)\n    return models")
p.write_text(s)
p=ROOT/'src/sections.py';s=p.read_text().replace("    data=sections(c,R,A,models)","    models.pop('boundary',None)\n    data=sections(c,R,A,models)")
p.write_text(s)
for name in ['tower','village','home']:
 p=ROOT/'runs'/name/'display.json';q=load(p)
 if name=='tower':q.update(az=146,el=34,scale=23.6,centre=[67.55,73.07,8.84])
 if name=='village':q.update(az=204,el=47,scale=21.)
 if name=='home':q.update(az=57,el=52,scale=64,centre=[268.7,113.2,13.2])
 save(p,q);save(ROOT/'config'/(name+'_display.json'),q)
