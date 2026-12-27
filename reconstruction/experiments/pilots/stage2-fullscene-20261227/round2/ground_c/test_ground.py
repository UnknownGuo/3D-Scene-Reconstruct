import unittest, importlib.util, os
from pathlib import Path
import numpy as np
from exchange import MAT

class Ground(unittest.TestCase):
    def test_cdt_forces_long_diagonal_not_natural(self):
        self.assertIsNotNone(importlib.util.find_spec('ground'), 'missing CDT module')
        from ground import cdt
        p=np.array([[0,0],[2,0],[2,2],[0,1],[.1,.05]])
        f=cdt(p, np.array([1,1,1,1,0], bool), np.array([[0,2]]))
        self.assertEqual({tuple(sorted(x)) for x in f}, {(0,1,2),(0,2,3)})
        self.assertTrue(np.all(np.linalg.det(p[f[:,1:]]-p[f[:,:1]])>0))

    def test_noise_eaten_only_into_connected_dry_surround(self):
        import ground as g
        self.assertTrue(hasattr(g,'despeckle'))
        c=np.full((20,20),g.ROADS,'u1'); c[1:4,1:3]=g.GREEN[0]
        c[5,5]=g.WATER; c[9:16,9:16]=g.WATER; c[12,12]=g.GREEN[0]
        c[8:10,4:8]=g.GREEN[1]; c[-2,-2]=g.GREEN[1]
        lock=np.zeros_like(c,bool);lock[-2,-2]=True
        d,a=g.despeckle(c,lock)
        self.assertEqual(int((d!=c).sum()),6)
        self.assertTrue(np.array_equal(c==g.WATER,d==g.WATER))
        self.assertEqual(d[12,12],g.GREEN[0]);self.assertEqual(a['components_changed'],1)

    def test_shared_bank_and_landuse_stairs(self):
        import ground as g
        self.assertTrue(hasattr(g,'fair'))
        y,x=np.mgrid[:42,:42]; grid=np.arange(43*43).reshape(43,43);lock=grid<0
        m=np.where(x<y-3,g.WATER,np.where(x<y+3,g.ROADS,g.GREEN[0])); lock[14,11]=True
        cliff=g.edges(m==g.WATER)
        shift,stats=g.fair(m,cliff,lock)
        self.assertTrue(np.all(shift[lock.ravel()]==0))
        for key in ('shoreline','road','green','steps'):
            self.assertLess(stats[key]['turn_after_rad'],stats[key]['turn_before_rad']*.3)
        self.assertLess(np.abs(shift).max(),.25)
        self.assertTrue(np.any(abs(shift[cliff])>.1))
        self.assertTrue(np.array_equal(shift[cliff],shift[np.repeat(cliff,2,axis=0)][::2]))

    def test_filter_is_bounded_on_an_unbroken_slope(self):
        import ground as g
        self.assertTrue(hasattr(g,'diffuse'))
        y,x=np.mgrid[:50,:70]; z=.06*y+.04*x+.019*(-1.)**(y+x)+3*(x>31)
        lock=y<0;lock[:,31:33]=True;lock[:5]=True
        out=g.diffuse(z,lock)
        self.assertTrue(np.array_equal(out[lock],z[lock]));self.assertLessEqual(abs(out-z).max(),.025)
        self.assertLess(np.abs(np.diff(out[9:45,5:25],n=2,axis=1)).mean(),.006)
        self.assertGreater(np.min(np.diff(out[:,31:33],axis=1)),2.95)

    def test_cdt_residual_checked_at_crossings_not_only_vertices(self):
        import ground as g
        self.assertTrue(hasattr(g,'envelope'))
        xy=np.array([[0,0],[.5,0],[0,.5],[.5,.5]]); z=np.array([0,0,0,.10]); code=np.array([[2]])
        right=np.array([[0,1,3],[0,3,2]]); wrong=np.array([[0,1,2],[2,1,3]])
        owner,fail,dev=g.envelope(xy,z,z,code,right)
        np.testing.assert_array_equal(owner,[0,1]);self.assertFalse(fail.any());self.assertAlmostEqual(dev,0)
        owner,fail,dev=g.envelope(xy,z,z,code,wrong)
        self.assertTrue(fail[0,0]);self.assertAlmostEqual(dev,.05)

    def test_whole_sheet_locked_cells_sharp_step_and_adaptive_sparse_cover(self):
        import ground as g
        self.assertTrue(hasattr(g,'surface'))
        y,x=np.mgrid[:68,:80]; h,w=x.shape; mask=x>=22+y//2
        m=np.where(mask,g.ROADS,g.WATER).astype('u1')
        group=np.where(mask,0,101);ev=np.where(mask,0,1)
        grid=np.arange((w+1)*(h+1)).reshape(h+1,w+1)
        a=grid[:-1,:-1].ravel();n=grid.size
        t=np.stack((np.c_[a,a+1,a+w+2],np.c_[a,a+w+2,a+w+1]),1)
        top=(t+n*mask.reshape(-1,1,1)).reshape(-1,3)
        faces=[top]
        for left,right in ((grid[:-1,1:-1][mask[:,1:]!=mask[:,:-1]],grid[1:,1:-1][mask[:,1:]!=mask[:,:-1]]),
                           (grid[1:-1,:-1][mask[1:]!=mask[:-1]],grid[1:-1,1:][mask[1:]!=mask[:-1]])):
            faces.extend([np.c_[right,left,left+n],np.c_[left+n,right+n,right]])
        xy=np.c_[grid.ravel()%(w+1),grid.ravel()//(w+1)]*.5
        v=np.vstack([np.c_[xy,xy[:,1]*0],np.c_[xy,3+.018*(-1.)**grid.ravel()]])
        take,f=np.unique(np.vstack(faces),return_inverse=True);v=v[take];f=f.reshape(-1,3).astype('i4')
        lock=m<0;lock[6:11,70:78]=True
        raw=dict(v=v,f=f)
        for k,labels,riser in [('groups',group,11),('evidence',ev,1),('mat',m,0)]:
            raw[k]=np.r_[np.repeat(labels.ravel(),2),np.full(len(f)-2*m.size,riser)].astype('i4' if k=='groups' else 'u1')
        bounds=np.array([0,0,w/2,h/2]); out,report,review=g.surface(raw,m,group,ev,bounds,lock)
        self.assertLess(len(out['f']),len(f)*.45)
        self.assertEqual(report['protected_top_faces_exact'],2*lock.sum())
        self.assertLessEqual(report['height_only_delta_bound_m'],.025)
        self.assertEqual(report['internal_open_edges'],0)
        before=v[f[2*m.size:]]; after=out['v'][out['f'][out['groups']==11]]
        np.testing.assert_array_equal(after[:,:,2],before[:,:,2])
        self.assertGreater(np.count_nonzero(after[:,:,0]!=before[:,:,0]),60)
        self.assertTrue(np.all(out['v'][out['f'][out['mat']==g.WATER],2]==0.))
        self.assertTrue(np.all(out['evidence'][out['groups']==101]==1))

    def test_bound_real_sheet_and_frozen_guard(self):
        import ground as g
        self.assertTrue(hasattr(g,'prepare'))
        site=os.environ['SITES'].split()[-1]
        out,r,review,header,md=g.prepare(site)
        self.assertEqual(r['source_sha256'],md['entities']['Terrain']['source_hash'])
        self.assertEqual(header['site'],site)
        self.assertEqual(r['internal_open_edges'],0)
        self.assertEqual(r['non_manifold_edges'],0)
        self.assertLess(r['faces_after'],r['faces_before'])
        self.assertLess(r['materials']['turn_after_rad'],r['materials']['turn_before_rad'])
        self.assertEqual(r['dry_riser_faces_z_exact'],header['meta']['frozen_topology']['riser_terrain'])
        self.assertGreater(r['protected_top_faces_exact'],0)

    def test_no_new_raw_or_dual_view_interception(self):
        self.assertIsNotNone(importlib.util.find_spec('rays_gate'))
        from rays_gate import compare
        cases=dict(wheel=dict(rays=12,early=[3,8],dual=[]),wall_foot=dict(rays=99,early=[20],dual=[]))
        self.assertTrue(compare(cases,cases))
        for bad in (dict(rays=11,early=[],dual=[]),dict(rays=12,early=[7],dual=[]),dict(rays=12,early=[3],dual=[3])):
            self.assertFalse(compare(cases,dict(cases,wheel=bad)))

    def test_frozen_early_contact_ids_and_roster(self):
        import rays_gate as gates
        self.assertTrue(hasattr(gates,'contact'))
        site=os.environ['SITES'].split()[0]
        src=gates.P/'qa/clear4h'/site
        a,b=gates.contact(src)
        frozen=gates.load(gates.P/'work/lines'/site/'rays.json')['groups']
        self.assertEqual(a['wheel']['rays'],frozen['wheel']['rays'])
        self.assertEqual(a['wall_foot']['rays'],frozen['wall_foot']['rays'])
        self.assertEqual(b['observations'],gates.sha(gates.P/'work/lines'/site/'rays.json'))

    def test_same_cpu_kernel_replays_rays_against_original_mesh(self):
        import rays_gate as gates
        self.assertTrue(hasattr(gates,'cast'))
        site=os.environ['SITES'].split()[-1]; base=gates.P/'revision2/terrain/out'
        import tempfile
        with tempfile.TemporaryDirectory(dir=gates.HERE/'tmp') as td:
            a,b=gates.cast(site,base,Path(td))
            x,y=gates.contact(gates.P/'qa/clear4h'/site)
            self.assertEqual(a,x);self.assertEqual(b['mesh'],y['mesh']);self.assertEqual(b['total'],y['total'])

    def test_queries_do_not_skip_long_faces_or_vertical_breaks(self):
        self.assertIsNotNone(importlib.util.find_spec('geometry'))
        from geometry import Sheet,clip
        vertices=np.array([[0,0,0],[20,0,0],[0,20,0],[0,0,1],[20,0,1]])
        s=Sheet(vertices,np.array([[0,1,2],[0,1,3],[3,1,4]]))
        probe=np.array([[[19,0,1.2],[19.5,0,1.5],[19,.5,1.4]]])
        idx,x,w=s.under(probe);self.assertEqual(len(w),2);self.assertEqual(len(x),1)
        self.assertAlmostEqual(clip(probe,x)[0],1.2)
        np.testing.assert_allclose(s.at(np.array([[18.,.2],[19.5,.01]]))[0],[0,0])
        self.assertTrue(np.isnan(s.at(np.array([[0.,21.]]))[0][0]))

    def test_airborne_canopy_does_not_freeze_safe_area_but_clearance_is_enforced(self):
        import geometry as gg
        import ground as g
        self.assertTrue(hasattr(gg,'canopies') and hasattr(g,'support_locks'))
        group=np.zeros((40,50),'i4');bounds=np.array([0,0,25,20])
        md={'entities':{'floating':{'kind':'canopy','bbox_m':[[6.,5.,2.5],[10.,15.,4.]]},
                         'root':{'kind':'trunk','bbox_m':[[7.,6.,0.],[7.2,6.2,3.]]}}}
        frozen,lock=g.support_locks(group,bounds,md,[])
        self.assertTrue(lock[12,14]);self.assertTrue(frozen[28,18]);self.assertFalse(lock[28,18])
        _,pinned=g.support_locks(group,bounds,md,['floating']);np.testing.assert_array_equal(frozen,pinned)
        site=os.environ['SITES'].split()[-1];raw,sample,manifest,md=g.inputs(site)
        v=g.read(raw,True);table,fail=gg.canopies(site,gg.Sheet(v['v'],v['f']),md)
        self.assertGreater(len(table),0);self.assertFalse(fail)
        self.assertTrue(all(2<=x<=3 for x in table.values()))

    def test_frozen_support_matches_recorded_world_triangles(self):
        import geometry as gg,ground as g
        self.assertTrue(hasattr(gg,'support'))
        site=os.environ['SITES'].split()[-1];raw,_,_,md=g.inputs(site)
        d=g.read(raw,True);s=gg.Sheet(d['v'],d['f']);r,rows=gg.support(site,s,d,md)
        self.assertGreater(r['vehicles'],0);self.assertEqual(r['vehicles']*4,r['supports'])
        self.assertEqual(r['warnings'],0); self.assertLess(r['max_gap_delta_m'],1.e-7)
        self.assertLessEqual(r['max_tilt_deg'],10);self.assertGreaterEqual(r['physical_m']['min'],0.)
        self.assertEqual(len(rows),r['vehicles'])

    def test_full_roster_centres_and_frozen_comparator(self):
        import ground as g, geometry as gg
        self.assertTrue(hasattr(gg,'metrics'))
        site=os.environ['SITES'].split()[-1]
        out,r,rev,header,md=g.prepare(site)
        m,detail=gg.metrics(site,gg.Sheet(out['v'],out['f']),out,rev,r)
        self.assertEqual(m['all_centres'],rev['before'].size);self.assertEqual(m['missing'],0)
        self.assertLess(m['roughness']['round2']['mean'],m['roughness']['round1']['mean'])
        self.assertGreater(m['roughness']['round2']['n'],0)
        self.assertEqual(m['contact_targets']['wall_foot']['count'],m['contact_targets']['wall_foot']['exact'])
        self.assertEqual(m['matched_vector_edges'],r['materials']['segments'])
        self.assertEqual(m['prior_triangles'],g.load(g.PRIOR/site/'audit.json')['faces_after'])

    def test_water_risers_and_fake_island_roster(self):
        import ground as g, geometry as gg
        self.assertTrue(hasattr(gg,'hydrology'))
        label=g.load(g.P/'terrain/qa/cross/dam.json')['site']
        out,r,rev,head,md=g.prepare(label);s=gg.Sheet(out['v'],out['f'])
        m=gg.hydrology(label,s,out,rev,r)
        self.assertEqual(m['high_islands'],0);self.assertGreater(m['previously_filled_checked'],0)
        self.assertEqual(m['dam']['stations'],300);self.assertGreater(m['dam']['minimum_m'],.30)
        self.assertEqual(m['level_change_m'],0.)
        tri=np.flatnonzero(out['mat']==g.WATER)[0]; s.v[s.f[tri,0],2]+=.02
        with self.assertRaises(ValueError):gg.hydrology(label,s,out,rev,r)

    def test_smoothing_xy_respects_a_tilted_plane_not_only_node_height(self):
        import ground as g
        y,x=np.mgrid[:30,:40];mask=x>y+1; m=np.where(mask,g.ROADS,g.GREEN[0]).astype('u1')
        y,x=np.mgrid[:31,:41];grid=y*41+x;a=grid[:-1,:-1].ravel()
        f=np.stack((np.c_[a,a+1,a+42],np.c_[a,a+42,a+41]),1).reshape(-1,3).astype('i4')
        raw=dict(v=np.c_[.5*x.ravel(),.5*y.ravel(),(.118*x-.08*y).ravel()],f=f,
                 groups=np.zeros(len(f),'i4'),mat=np.repeat(m.ravel(),2),evidence=np.zeros(len(f),'u1'))
        out,r,review=g.surface(raw,m,raw['groups'][::2].reshape(m.shape),m*0,np.array([0.,0.,20.,15.]),m<0)
        v=out['v'];delta=abs(v[:,2]-(.236*v[:,0]-.16*v[:,1]))
        self.assertLess(delta.max(),2.e-6)
        self.assertGreater(r['road']['moved_vertices'],30)
        self.assertLessEqual(abs(v[:,2]-raw['v'][review['old_vertex_id'],2]).max(),.025)

    def test_steep_edges_do_not_create_new_thirty_degree_washboards(self):
        import ground as g, geometry as gg
        self.assertTrue(hasattr(g,'crease_guard'))
        mid=np.ones((11,11))*3.;mid[5,5]+=.19;corners=np.repeat(mid[:,:,None],4,axis=2)
        mask=g.crease_guard(corners,np.full_like(mid,g.ROADS),np.zeros_like(mid,dtype=bool))
        self.assertTrue(mask[4:7,4:7].all());self.assertFalse(mask[0,0])

    def test_vertex_fan_or_geometric_intersection_invalidates_surface(self):
        import geometry as gg
        self.assertTrue(hasattr(gg,'topology'))
        v=np.array([[0.,0.,0.],[0.,-1.,0.],[1.,0.,0.],[0.,1.,0.],[-1.,0.,0.]])
        f=np.array([[0,1,2],[0,2,3],[0,3,4]])
        self.assertTrue(gg.topology(v,f)['single_sheet'])
        with self.assertRaises(ValueError):gg.topology(v,f[[0,2]])
        v[4,:2]=[.5,-.5]
        with self.assertRaises(ValueError):gg.topology(v,f)

    def test_new_hard_fold_on_gentle_stencil_forces_rebuild(self):
        import geometry as gg
        self.assertTrue(hasattr(gg,'new_folds'))
        z=np.zeros((10,10));proposed=z.copy();proposed[5,5]=.16
        mask=gg.new_folds(z,proposed,np.ones((8,8),bool))
        self.assertTrue(mask[5,5]);self.assertFalse(gg.new_folds(z,z,np.ones((8,8),bool)).any())

    def test_real_output_reopens_rejects_occupied_target_and_hits(self):
        self.assertIsNotNone(importlib.util.find_spec('produce'))
        import tempfile,produce as p
        from exchange import read
        site=os.environ['SITES'].split()[-1]
        with tempfile.TemporaryDirectory(dir=p.HERE/'tmp') as d:
            root=Path(d);a=p.build(site,root)
            written=read(root/site/'Terrain.npz',True)
            self.assertEqual(len(written['f']),a['faces_after'])
            self.assertEqual(p.sha(root/site/'Terrain.npz'),a['candidate_sha256'])
            self.assertTrue(a['contact_gate']['no_new_early'])
            self.assertTrue((root/site/'rays'/'hits.npz').is_file())
            with self.assertRaises(FileExistsError):p.build(site,root)

    def test_runner_rejects_stale_roots_and_unregistered_names(self):
        import subprocess,tempfile,ground as g
        sh=g.HERE/'run.sh';self.assertTrue(sh.is_file())
        with tempfile.TemporaryDirectory(dir=g.HERE/'tmp') as td:
            mark=Path(td)/'existing';mark.write_text('sentinel')
            for args in ([td],[td+'_new','not_a_registered_site']):
                p=subprocess.run(['bash',str(sh),*args],capture_output=True)
                self.assertNotEqual(p.returncode,0)
            self.assertEqual(mark.read_text(),'sentinel')

    def test_stock_fork_on_disjoint_copy_roundtrips_all_labels(self):
        self.assertIsNotNone(importlib.util.find_spec('verify_ground'))
        import verify_ground as v
        root=v.HERE/'out';site=os.environ['SITES'].split()[0];a=v.check_fork(root,site)
        self.assertTrue(a['independent_copy']);self.assertTrue(a['topology_equal'])
        self.assertEqual(a['faces'],v.load(root/site/'audit.json')['faces_after'])

    def test_replay_is_content_relative_not_total_only(self):
        import verify_ground as v,tempfile
        self.assertTrue(hasattr(v,'replay'))
        with tempfile.TemporaryDirectory(dir=v.HERE/'tmp') as scratch:
            a,b=(Path(scratch)/x for x in ['a','b']);a.mkdir();b.mkdir()
            for d in [a,b]:
                (d/'Terrain.npz').write_bytes(b'payload');(d/'audit.json').write_bytes(b'content')
            self.assertTrue(v.replay(a,b))
            (b/'Terrain.npz').write_bytes(b'changed')
            with self.assertRaises(ValueError):v.replay(a,b)

    def test_direct_hinge_uses_real_shared_mesh_edges_not_vertex_normals(self):
        self.assertIsNotNone(importlib.util.find_spec('ground_audit'))
        from ground_audit import hinges
        import ground as g
        v=np.asarray([[0.,0.,0.],[2.,0.,0.],[2.,1.,0.],[1.,-1.,1.]])
        f=np.array([[0,1,2],[1,0,3]],'i4');mat=np.array([g.ROADS,g.ROADS])
        actual=hinges(v,f,mat)
        self.assertEqual(actual['dry_pairs'],1)
        self.assertAlmostEqual(actual['ge30_m'],2.)
        self.assertAlmostEqual(actual['angle_rad_m'],np.pi/2)
        self.assertAlmostEqual(actual['area_xy_m2'],2.)
        mat[1]=g.WATER;self.assertEqual(hinges(v,f,mat)['dry_pairs'],0)
        mat[1]=g.ROADS;v[3]=[1.,0.,1.];self.assertEqual(hinges(v,f,mat)['dry_pairs'],0)

    def test_supplement_checks_registry_and_existing_anomalies(self):
        import ground_audit as j
        from copy import deepcopy
        self.assertTrue(hasattr(j,'paired'))
        roster=j.load(j.P/'revision2/sight/registry.json')
        site=next(s for s,row in roster['hard_zero']['sites'].items() if row['wall_early']>0)
        a=j.load(j.HERE/'out'/site/'audit.json');b=deepcopy(a)
        table=j.paired(a,roster)
        self.assertGreater(table['wall_foot']['early'],0)
        b['contact_gate']['comparisons']['round2']['wall_foot']['early'][0]=-1
        with self.assertRaises(ValueError):j.paired(b,roster)
        a['measure']['all_centres']-=1
        with self.assertRaises(ValueError):j.paired(a,roster)

    def test_checked_terrain_supplement_has_all_versions_centres_and_gaps(self):
        import ground_audit as j
        self.assertTrue(hasattr(j,'site_evidence'))
        root=j.HERE/'out';site=os.environ['SITES'].split()[0]
        info=j.site_evidence(site,root,j.load(j.P/'revision2/sight/registry.json'))
        self.assertEqual(set(info['dihedral']),set(j.VERSIONS))
        self.assertGreater(info['dihedral']['round2']['dry_pairs'],0)
        self.assertEqual(info['support']['max_vs_round1_m'],0.)
        self.assertGreater(len(info['canopy_zones']),0)
        self.assertGreater(info['stencils']['all_continuous']['round1']['n'],0)
        self.assertEqual(info['ledger']['wheel']['exact'],info['support']['supports'])

    def test_dry_edge_tail_is_not_hidden_by_better_centre_averages(self):
        import ground_audit as j
        import ground as g
        site=os.environ['SITES'].split()[0];data=g.prepare(site)[0]
        old,_,_,_=g.inputs(site)
        with np.load(old) as frozen:
            limit=j.hinges(frozen['v'],frozen['f'],frozen['mat'])['ge30_m']
        post=j.hinges(data['v'],data['f'],data['mat'])
        self.assertLessEqual(post['ge30_m'],limit)

    def test_signed_off_supplement_rejects_long_high_dihedrals(self):
        import ground_audit as j
        self.assertTrue(hasattr(j,'gate_hinges'))
        p={v:dict(rad_per_m=1.,ge30_m=5.,ge15_m=12.) for v in j.VERSIONS}
        p['round2'].update(rad_per_m=.8,ge15_m=10.,ge30_m=6.)
        with self.assertRaises(ValueError):j.gate_hinges(p)
        p['round2']['ge30_m']=4.;self.assertTrue(j.gate_hinges(p))

    def test_background_screen_keeps_fresh_cases_and_changes_of_evidence(self):
        import ground_audit as j
        self.assertTrue(hasattr(j,'background_diff'))
        a=dict(index=np.array([10,12,45]),type=np.zeros(3),source=np.array([0,1,2]),
               confirmed=np.array([True,True,False]),z_gap=np.array([3.,4.,4.]))
        b=dict(index=np.array([10,15,45]),type=np.zeros(3),source=np.ones(3),
               confirmed=np.array([True,True,True]),z_gap=np.array([3.,4.,4.]))
        delta=j.background_diff(a,b,0)
        self.assertEqual(delta['new_early'],1);self.assertEqual(delta['lost_early'],1)
        self.assertEqual(delta['fresh_above2_ids'],[15]);self.assertEqual(delta['now_nonobserved_ids'],[10])
        self.assertEqual(delta['changed_confirmation_or_margin_ids'],[45]);self.assertEqual(delta['retired_above2_ids'],[12])
