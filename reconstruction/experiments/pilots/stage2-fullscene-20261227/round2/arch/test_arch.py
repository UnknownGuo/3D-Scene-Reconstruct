import unittest, importlib.util, types, os, json, tempfile
from pathlib import Path
import numpy as np
if importlib.util.find_spec("arch"):
    import arch as a
else:
    a=types.SimpleNamespace()

class Arch(unittest.TestCase):

    def test_first_round_uncertain_registered_table(self):
        self.assertTrue(hasattr(a,"review_table"), "缺少疑难多视表")
        with tempfile.TemporaryDirectory(dir=".") as d:
            records=a.review_table(Path(d))
            self.assertTrue(len(records)>=6)
            self.assertEqual(records,json.loads((Path(d)/"pi_review.json").read_text()))
            for r in records:
                self.assertGreaterEqual(len(r['views']),2)
                self.assertIn("unknown",r['options'])
                for v in r['views']:
                    self.assertEqual('modeling',v['role']);self.assertTrue(Path(v['crop']).is_absolute())
                    self.assertEqual(a.sha(v['crop']),v['crop_sha256'])
                    self.assertEqual(len(v['R']),3)

    def test_unbroken_groups_and_face_identity(self):
        self.assertTrue(hasattr(a,'buildings'), '未构建整块屋段墙段')
        n=0
        for s in a.sites:
            for b in a.buildings(s):
                n+=1
                self.assertEqual(list(range(len(b.f))),sorted(i for g in b.groups for i in g.faces))
                self.assertEqual(len(set((g.role,g.key) for g in b.groups)),len(b.groups))
                self.assertAlmostEqual(sum(g.area for g in b.groups),b.obj['surface_m2'],places=3)
                self.assertEqual(a.digest(b.f),b.row['triangle_sha256'])
                self.assertEqual(a.digest(b.v.astype('<f4')),b.row['vertex_sha256'])
                for g in b.groups:
                    self.assertAlmostEqual(np.linalg.norm(g.n),1,places=5)
        self.assertEqual(n,258)

    def test_registered_camera_view_selection(self):
        self.assertTrue(hasattr(a,'choose'),'缺少同点覆盖及方向差选择')
        cs=[dict(name=str(i),C=np.array([x,0.,10.]),R=np.diag([1.,-1.,-1.]),K=np.array([[120.,0.,100.],[0.,120.,100.],[0.,0.,1.]]),sequence=i,shape=(200,200),role='modeling') for i,x in enumerate([0.,.05,4.,55.])]
        xyz=np.array([[0,0,0],[1.,1.,0],[-1.,-1.,0]])
        uv,z=a.project(cs[0],xyz)
        np.testing.assert_allclose(uv,[[100,100],[112,88],[88,112]])
        np.testing.assert_allclose(z,10)
        selected=a.choose(a.camera_arrays(cs),xyz,np.array([0.,0.,1.]))
        self.assertEqual(selected,[0,2])
        self.assertFalse(a.choose(a.camera_arrays(cs),xyz,np.array([0.,0.,-1.])))
        with self.assertRaises(ValueError): a.camera_arrays(cs+[dict(cs[0],role='unregistered')])

    def test_metric_wall_and_depth_cache(self):
        self.assertTrue(hasattr(a,'extract'),'缺少多视同点深度和图像取样')
        s=next(s for s in a.sites if len(a.load(a.B/'crops'/s/'review.json')['rows'])==1)
        b=next(a.buildings(s)); g=max((g for g in b.groups if g.role=='wall'),key=lambda g:g.area)
        p=a.points(b,g)
        self.assertGreater(len(p.xyz),500);self.assertLess(np.ptp(p.xyz@g.n),.001)
        self.assertTrue(np.all(np.diff(p.xyz[:,2])>=0))
        with tempfile.TemporaryDirectory(dir='.') as d:
            a.extract(s,Path(d))
            cs,obs=a.reopen(s,Path(d)); pos,inds,data=obs(b,next(x for x in b.groups if x.role=='roof'))
            self.assertGreaterEqual(len(inds),2)
            self.assertGreater(np.isfinite(data['dz']).sum(),15)
            self.assertEqual(data.shape,(len(inds),len(pos.xyz)))
            self.assertGreater(data['bgr'].max(),30)
            self.assertTrue(all(cs[j]['role']=='modeling' for j in inds))

    def test_behind_camera_is_not_a_huge_pixel(self):
        c={'C':np.zeros(3),'R':np.eye(3),'K':np.diag([1300,1300,1]),'role':'modeling'}
        uv,z=a.project(c,np.array([[120.,-20.,-.01]]))
        self.assertTrue((uv==-1).all(),'相机后方投影须标无效，避免转整型溢出')

    def test_same_sample_two_view_voting(self):
        self.assertTrue(hasattr(a,'votes'),'缺同一空间点多视投票与回退')
        cs=[{'name':str(i),'C':np.array([i*5.,0.,10.]),'role':'modeling'} for i in range(3)]
        xyz=np.zeros((100,3)); data=np.zeros((3,100),a.SAMPLE);data['bgr']=[71,164,170]
        g=a.NS(role='roof',key=1,n=np.array([.1,.1,.99]),area=25,faces=np.arange(3));p=a.NS(xyz=xyz,mask=None)
        v=a.votes(cs,g,p,[0,1,2],data,'roof_metal')
        self.assertEqual((v['material'],v['shared_samples']),('roof_metal',100))
        data['dz']=4;data['dz'][0,:50]=0;data['dz'][1,50:]=0
        v=a.votes(cs,g,p,[0,1,2],data,'roof_metal')
        self.assertIsNone(v['material']);self.assertEqual(v['shared_samples'],0)
        self.assertIn('depth',v['reason'])
        v=a.votes(cs,g,p,[0],data[:1],'tile');self.assertIsNone(v['material'])
        data['dz']=0;data['bgr']=[85,67,52]
        self.assertEqual(a.votes(cs,g,p,[0,1,2],data,'roof_metal')['material'],'glass')
        self.assertIsNone(a.votes(cs,g,p,[0,1,2],data,'photovoltaic_occlusion')['material'])

    def test_wall_shadows_vs_glazing_and_roof_slope(self):
        self.assertTrue(hasattr(a,'resolve'),'缺少材质判别及面组连通约束')
        def classify(role,tilt,pixels,prior=None):
            g=a.NS(role=role,key=0,n=np.array([0.,np.sqrt(1-tilt**2),tilt]),area=72.,faces=np.arange(2))
            p=a.NS(xyz=np.zeros((100,3)),mask=None)
            cs=[{'name':str(i),'C':np.array([i*5.,0.,10.]),'role':'modeling'} for i in range(2)]
            data=np.zeros((2,100),a.SAMPLE);data['bgr']=pixels
            v=a.votes(cs,g,p,[0,1],data,prior)
            b=a.NS(groups=[g],f=np.array([[0,1,2],[0,2,3]]),note={'category':prior})
            return a.resolve(b,[v])[0]['material']
        tex=np.array([[50,75,144],[59,102,170]]*50)
        self.assertEqual('tile',classify('roof',.91,tex))
        self.assertIsNone(classify('roof',1.,tex))
        self.assertIsNone(classify('roof',.91,tex,'photovoltaic_occlusion'))
        self.assertIsNone(classify('wall',0.,[55,48,40]))
        self.assertEqual('glass',classify('skylight',.9,[188,198,199],'repeated_skylight_rows'))
        self.assertEqual('roof_metal',classify('roof',.996,np.array([[151,98,62],[180,110,50]]*50)))

    def test_group_no_isolated_fleck(self):
        self.assertTrue(hasattr(a,'clean_segments'),'缺连通小片拦截')
        b=a.NS(groups=[a.NS(role='roof',key=i,faces=np.array([i]),area=sz) for i,sz in enumerate([100.,.35,.1,.5])],f=np.array([[0,1,2],[1,3,2],[4,5,6],[5,6,7]]))
        rs=[dict(material='tile',reason='positive',shared_samples=30) for _ in b.groups]
        self.assertEqual([r['material'] for r in a.clean_segments(b,rs)],['tile','tile',None,None])

    def test_per_building_multi_view_ledger(self):
        self.assertTrue(hasattr(a,'bind'),'缺逐栋记录及完整可复核面索引')
        s=min((s for s in a.sites if len(a.load(a.B/'crops'/s/'review.json')['rows'])>1 and (a.ROOT/'samples'/(s+'.json')).exists()), key=lambda s:len(a.load(a.B/'crops'/s/'review.json')['rows']))
        cs,obs=a.reopen(s,a.ROOT/'samples')
        b=max(a.buildings(s),key=lambda b:len(b.groups));asgn,rec=a.bind(b,cs,obs)
        self.assertEqual(sum(len(t['faces']) for t in asgn),len(b.f))
        self.assertEqual(sorted(i for t in asgn for i in t['faces']),list(range(len(b.f))))
        for g,r in zip(b.groups,rec['segments'],strict=True):
            mat=r['applied'];k=next(t for t in asgn if t['material']==mat)
            self.assertTrue(set(g.faces)<=set(k['faces']))
            self.assertTrue(r['reason'])
            if mat!='concrete':self.assertGreaterEqual(sum(bool(t['shared']) for t in r['views']),2)
        self.assertEqual(rec['id'],b.id)

    def test_raised_skylight_measured_attachment(self):
        self.assertTrue(hasattr(a,'roof_relief'),'未提取多视测得的屋面凸起')
        s=next(s for s in a.sites if any(r['category']=='roof_metal' for r in a.load(a.B/'observations.json').get(s,{}).values()))
        cs,obs=a.reopen(s,a.ROOT/'samples');count=0
        for b in a.buildings(s):
            if b.note.get('category')!='roof_metal':continue
            for g in b.groups:
                if g.area<70 or g.role!='roof':continue
                p,j,d=obs(b,g)
                self.assertFalse(a.roof_relief(b,g,cs,p,j[:1],d[:1]))
                for item in a.roof_relief(b,g,cs,p,j,d):
                    count+=1;self.assertEqual(item.kind,'skylight');self.assertEqual(item.mat,'glass')
                    self.assertGreaterEqual(len(item.ev['views']),2)
                    dist=(item.v-b.tri[g.faces[0],0])@g.n
                    self.assertLess(abs(dist.min()),.0002);self.assertGreater(dist.max(),.12)
                    self.assertGreater(item.ev['footprint_m2'],6.)
                    self.assertTrue(all(np.max(dist[face])>.03 for face in item.f))
        self.assertGreater(count,0)

    def test_facade_parallax_rectification(self):
        self.assertTrue(hasattr(a,'rectify'),'缺少外廊深度立面反投影')
        P=np.array([1.,2.,0.]);u=np.array([1.,0.,0.]);n=np.array([0.,-1.,0.]); y,x=np.indices((40,45));x=x.ravel();y=y.ravel()
        p=a.NS(mask=np.ones((40,45),'u1'),x=x,y=y,u=u,origin=P,xyz=P+(x+.5)[:,None]*u*a.PITCH+(y+.5)[:,None]*a.Z*a.PITCH)
        g=a.NS(n=n);cs=[dict(C=P+np.array([2, -10,4.]),R=np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]]),role='modeling')]
        d=np.zeros((1,len(x)),a.SAMPLE);d['dz']=np.nan;d['dz'][0,(x==12)&(y==12)]=1;d['bgr']=191
        v=a.rectify(cs,g,p,[0],d)
        self.assertAlmostEqual(v.offset[0,14,12],1,places=4)
        self.assertEqual(v.lum[0,14,12],191)
        self.assertFalse(v.hit[0,12,12])

    def test_repeated_projecting_slab_not_painted_stripes(self):
        self.assertTrue(hasattr(a,'ledge_spans'),'缺多视投影凸出平台定位')
        h,w=120,114;off=np.zeros((3,h,w),'f4');lum=np.full_like(off,60,dtype='u1');hit=np.ones_like(off,bool)
        for k in (28,52,76):
            off[:,k:k+3,8:100]=1.12;lum[:,k:k+3,8:100]=162
            off[:,k+9:k+11,8:100]=1.06;lum[:,k+9:k+11,8:100]=149
        items=a.ledge_spans(a.NS(hit=hit,lum=lum,offset=off))
        self.assertEqual(len(items),3)
        self.assertTrue(all(i['end']-i['start']>75 and i['rail'] and .9<i['depth']<1.3 for i in items))
        off[1:]=0
        self.assertFalse(a.ledge_spans(a.NS(hit=hit,lum=lum,offset=off)))

    def test_attached_slab_and_rail_no_back_skin(self):
        self.assertTrue(hasattr(a,'platform'),'外廊阳台装配缺失')
        p=a.NS(origin=np.array([0.,0.,1.]),u=np.array([1.,0.,0.]));g=a.NS(n=np.array([0.,-1.,0.]),key=12)
        cs=[dict(name=str(i),C=np.array([i*7.,-15.,7.]),K=np.eye(3),R=np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]]),role='modeling') for i in range(2)]
        r={'y':27,'start':2,'end':82,'depth':1.13,'mad':.02,'back_delta':1.3,'contrast':34,'views':[0,1],'rail':{'rise':1,'common':.65,'edge_contrast':33,'views':[0,1]}}
        slab,rail=a.platform(p,g,cs,[0,1],r)
        self.assertEqual((slab.kind,rail.kind),('exterior_corridor','railing'))
        self.assertAlmostEqual(rail.v[:,2].min(),slab.v[:,2].max())
        self.assertLess(rail.v[:,1].max(),0)
        self.assertFalse(np.any((slab.v[slab.f,1]==0).all(1)))
        self.assertFalse(np.any((rail.v[rail.f,2]==slab.v[:,2].max()).all(1)))
        self.assertGreater(rail.ev['bays'],3)
        bal=a.platform(p,g,cs,[0,1],dict(r,end=31,rail=None))
        self.assertEqual([t.kind for t in bal],['balcony'])

    def test_glass_requires_rectangular_shared_boundary(self):
        self.assertTrue(hasattr(a,'glass_panes'),'缺多视大窗区边界')
        h,w=90,105;y,x=np.indices((h,w));y=y.ravel();x=x.ravel();p=a.NS(mask=np.ones((h,w),'u1'),x=x,y=y,u=np.array([1.,0.,0.]),origin=np.zeros(3));g=a.NS(n=np.array([0.,-1.,0.]),key=2)
        cs=[dict(name=str(i),C=np.array([i*7.,-15.,7.]),K=np.eye(3),R=np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]]),role='modeling') for i in range(2)]
        d=np.zeros((2,h*w),a.SAMPLE);d['bgr']=160
        m=(x>=11)&(x<55)&(y>=20)&(y<40)
        d['bgr'][0,m]=[126,97,66];d['bgr'][1,m]=[144,117,85]
        items=a.glass_panes(g,p,cs,[0,1],d)
        self.assertEqual(len(items),1);self.assertEqual(items[0].mat,'glass')
        self.assertAlmostEqual(items[0].v[:,1].max(),0.)
        self.assertGreater(np.ptp(items[0].v[:,0]),4.9)
        d['dz'][1,m]=1.8;self.assertFalse(a.glass_panes(g,p,cs,[0,1],d))
        d['dz']=0;d['bgr'][:]=[120,96,77];self.assertFalse(a.glass_panes(g,p,cs,[0,1],d))

    def test_reject_floating_or_occupied_facade(self):
        self.assertTrue(hasattr(a,'contact'),'未检查附墙接触和穿墙')
        p=a.NS(origin=np.zeros(3),u=np.array([1.,0.,0.]));g=a.NS(n=np.array([0.,-1.,0.]),key=1,role='wall',faces=np.array([0,1]))
        tri=np.array([[[0.,0.,0.],[5.,0.,0.],[5.,0.,5.]],[[0.,0.,0.],[5.,0.,5.],[0.,0.,5.]]]);b=a.NS(tri=tri)
        v,f=a.wall_mesh(p,g,a.box(1.,1.,4.,3.),0.,.8);e=a.NS(v=v,f=f,kind='balcony',ev={})
        self.assertIsNone(a.contact([b],b,g,p,[e],[]))
        self.assertTrue(a.contact([b],b,g,p,[e],[e]))
        other=a.NS(tri=np.array([[[2.,-3,0.],[2.,1,0],[2.,1,4.]]]))
        self.assertTrue(a.contact([b,other],b,g,p,[e],[]))
        e.v=v+np.array([0.,-.25,0.]);self.assertTrue(a.contact([b],b,g,p,[e],[]))
        e.v=v+np.array([0.,.02,0.]);self.assertTrue(a.contact([b],b,g,p,[e],[]))
        e.v=v+np.array([2.,0.,0.]);self.assertTrue(a.contact([b],b,g,p,[e],[]))

    def test_publish_site_welded_patch(self):
        self.assertTrue(hasattr(a,'deliver'),'七景交付缺失')
        s=next(s for s in a.sites if any(r['category']=='roof_metal' for r in a.load(a.B/'observations.json').get(s,{}).values()))
        with tempfile.TemporaryDirectory(dir='.') as d:
            root=Path(d);summary=a.deliver(s,root);patch=a.load(root/s/'patch.json')
            self.assertEqual(set(patch),{'site','assignments','extras'})
            self.assertGreater(summary['buildings'],0);self.assertTrue(any(t['kind']=='skylight' for t in patch['extras']))
            self.assertEqual(set(t['id'] for t in patch['assignments']),set(b.id for b in a.buildings(s)))
            self.assertTrue(any(t['material']=='glass' for t in patch['assignments']))
            for t in patch['extras']:
                self.assertEqual(t['evidence']['source'],'inferred')
                with np.load(root/s/t['mesh']) as mesh:
                    self.assertEqual(mesh['v'].shape[1],3);self.assertEqual(mesh['f'].shape[1],3)
            self.assertTrue(a.load(root/s/'render_views.json'))

    def test_seven_scene_run_and_hash_receipt(self):
        self.assertTrue(hasattr(a,'run'),'缺少可复跑入口')
        with tempfile.TemporaryDirectory(dir='.') as d:
            root=Path(d)/'verify'
            empty=[s for s in a.sites if not a.load(a.B/'crops'/s/'review.json')['rows']]
            self.assertEqual(len(empty),1)
            a.run(root,empty);rec=a.load(root/'index.json');self.assertEqual(len(rec),1)
            self.assertEqual(a.sha(root/empty[0]/'patch.json'),rec[0]['patch_sha256'])
            with self.assertRaises(FileExistsError):a.run(root,empty)

    def test_reviewed_roof_domains_have_no_proxy_flecks(self):
        s=next(s for s in a.sites if any(r['category']=='roof_metal' for r in a.load(a.B/'observations.json').get(s,{}).values()))
        cs,obs=a.reopen(s,a.ROOT/'samples')
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        for b in a.buildings(s):
            if b.note.get('category')!='roof_metal':continue
            _,rec=a.bind(b,cs,obs)
            for mat in ('roof_metal','glass','concrete'):
                kk=[g.faces for g,r in zip(b.groups,rec['segments']) if g.role=='roof' and r['applied']==mat]
                if not kk:continue
                idx=np.concatenate(kk);f=b.f[idx];n=len(f)
                edges=np.sort(np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1);order=np.lexsort(edges.T);same=np.all(np.diff(edges[order],axis=0)==0,axis=1)
                i,j=order[:-1][same]%n,order[1:][same]%n
                _,cc=connected_components(coo_matrix((np.ones(len(i)),(i,j)),shape=(n,n)),directed=False)
                self.assertGreaterEqual(np.bincount(cc,weights=b.area[idx]).min(),2.,(b.id,mat))

    def test_stationary_fluted_metal_vs_glass(self):
        self.assertTrue(hasattr(a,'fluting'),'缺彩钢外墙平行肋判据')
        y,x=np.indices((28,45));p=a.NS(mask=np.ones_like(y),x=x.ravel(),y=y.ravel());d=np.zeros((3,len(p.x)),a.SAMPLE)
        d['bgr']=[138,91,60];d['bgr'][:,p.x%4==0]=[98,62,30]
        ev=a.fluting(p,d);self.assertGreaterEqual(ev['rib_views'],2)
        d['bgr']=[138,91,60];self.assertEqual(a.fluting(p,d)['rib_views'],0)
        cs=[dict(name=str(i),C=np.array([i*5.,0.,10.]),role='modeling') for i in range(3)]
        g=a.NS(role='wall',area=75.,n=np.array([0.,-1.,0.]),key=2,faces=np.arange(2));p.xyz=np.zeros((len(p.x),3));b=a.NS(groups=[g],note={})
        d['bgr'][:,p.x%4==0]=[98,62,30]
        rs=a.resolve(b,[a.votes(cs,g,p,[0,1,2],d,None)])
        self.assertEqual(rs[0]['material'],'metal')

    def test_mesh_guard_and_incomplete_partition(self):
        self.assertTrue(importlib.util.find_spec('verify'), '缺独立回读验收程序')
        import verify as v
        verts=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[1.,1.,0.]])
        f=np.array([[0,1,2],[1,3,2]])
        self.assertEqual(v.topology(verts,f)['open_edges'],4)
        for invalid in (np.array([[0,1,2],[2,1,0]]),np.array([[0,0,2]]),np.array([[0,1,2],[2,3,1]])):
            with self.assertRaises(ValueError):v.topology(verts,invalid)
        with self.assertRaises(ValueError):v.partition(2,[{'faces':[0]},{'faces':[0]}])
        with self.assertRaises(ValueError):v.partition(2,[{'faces':[0]}])
        v.partition(2,[{'faces':[1]},{'faces':[0]}])

    def test_verify_patch_readback(self):
        import verify as v
        self.assertTrue(hasattr(v,'audit_site'), '需逐栋复核原母网格和建模影像')
        root=a.ROOT/'samples';s=next(s for s in a.sites if len(a.load(a.B/'crops'/s/'review.json')['rows'])==1)
        with tempfile.TemporaryDirectory(dir='.') as d:
            out=Path(d);a.deliver(s,out);check=v.audit_site(s,out)
            self.assertEqual(check['buildings'],1);self.assertGreater(check['faces'],0)
            path=out/s/'patch.json';m=a.load(path);m['assignments'][0]['faces'].append(0);a.save(path,m)
            with self.assertRaises(ValueError):v.audit_site(s,out)

    def test_rollup_and_render_view_paths(self):
        import verify as v
        self.assertTrue(hasattr(v,'rollup'),'缺总表和建模相机出图路径')
        with tempfile.TemporaryDirectory(dir='.') as d:
            root=Path(d)/'run';s=next(s for s in a.sites if len(a.load(a.B/'crops'/s/'review.json')['rows'])==1)
            a.run(root,[s]);summary=v.rollup(root,[s]);self.assertEqual(summary['buildings'],1)
            self.assertTrue((root/'render_views.tsv').is_file());self.assertTrue((root/'verification.json').is_file())
            self.assertTrue((root/'pi_review.tsv').is_file())

    def test_welded_skylight_geometry_not_duplicated(self):
        self.assertTrue(importlib.util.find_spec('welded_proof'),'缺钢屋面已焊接采光顶空间证据')
        import welded_proof as w
        s=next(s for s in a.sites if any(r['category']=='roof_metal' for r in a.load(a.B/'observations.json').get(s,{}).values()))
        with tempfile.TemporaryDirectory(dir='.') as d:
            out=Path(d);a.deliver(s,out);rows=w.proof(out,s)
            self.assertGreaterEqual(len(rows),2)
            for r in rows:
                self.assertGreater(r['area_m2'],10);self.assertGreater(len(r['views']),1)
                self.assertGreater(r['delta_z_m'],.1);self.assertGreater(r['sampled_depth_hits'],10)
                self.assertTrue(all(Path(v['original']).exists() for v in r['views']))

    def test_fresh_recollection_refuses_existing_cache(self):
        import collect
        self.assertTrue(hasattr(collect,'recollect'),'重采样需隔离目录和禁止覆盖')
        s=next(s for s in a.sites if not a.load(a.B/'crops'/s/'review.json')['rows'])
        with tempfile.TemporaryDirectory(dir='.') as d:
            path=Path(d)/'sample_again';collect.recollect(path,[s]);self.assertTrue((path/(s+'.json')).exists())
            with self.assertRaises(FileExistsError):collect.recollect(path,[s])
            with self.assertRaises(ValueError):collect.recollect(a.ROOT.parent/'forbidden',[s])
