import unittest, os, json, tempfile
from pathlib import Path
import numpy as np
import observations as ob
import importlib.util
ax=None
if importlib.util.find_spec('axis'):
    import axis as ax

from functools import lru_cache
@lru_cache(1)
def real():
    s=next(s for s in ob.sites if ob.sites[s]['adapter']=='public_project' and 300<len(ob.geometry(s))<600)
    a=ax.raster(s);return s,a,ax.tracks(a)

@lru_cache(1)
def raw():
    s,a,r=real();pairs=ax.pairs(a);tracks=pairs+r['tracks']
    return tracks,ax.survey(s,tracks),len(pairs)

@lru_cache(1)
def fits():
    tracks,clouds,n=raw()
    return [ax.fit(t,x) for t,(x,i) in zip(tracks,clouds)]

@lru_cache(1)
def photos():
    s,a,r=real();cams=ob.geometry(s);images=ax.ModelingImages()
    return [(f,ax.photo(f,cams,images)) for f in fits() if not f['reject']]

@lru_cache(1)
def routes():
    s,a,r=real();rows=[(f,p) for f,p in photos() if not p['reject']]
    return [(f,p,t) for (f,p),t in zip(rows,ax.turns(s,rows))]

@lru_cache(1)
def supported():
    s,a,r=real();return [(f,p,t,ax.brackets(s,f,p,t)) for f,p,t in routes()]

@lru_cache(1)
def models():
    return [ax.loft(real()[0],f,p,t,m) for f,p,t,m in supported()]

class Tests(unittest.TestCase):

    def test_raster(self):
        self.assertTrue(hasattr(ax,"raster"),"missing raster")
        s=next(s for s in ob.sites if ob.sites[s]['adapter']=='public_project' and len(ob.geometry(s))<100)
        a=ax.raster(s)
        self.assertEqual(a['role'],'modeling')
        x=np.vstack([b.xyz for b in ob.Survey(s).surfaces()]);self.assertEqual(a['n'],len(x))
        self.assertEqual(a['source'],ob.clouds(s)[1]);self.assertGreater(np.isfinite(a['high']).sum(),1000)
        i,j=np.floor((x[:,:2]-a['origin'])/a['cell']).astype(int).T
        h,w=a['high'].shape
        valid=(i>=0)&(j>=0)&(i<w)&(j<h)
        self.assertEqual(int(a['count'].sum()),int(valid.sum()))
        for k in np.flatnonzero(valid)[:4]:
         m=(i==i[k])&(j==j[k]);self.assertEqual(x[m,2].max(),a['high'][j[k],i[k]]);self.assertEqual(x[m,2].min(),a['low'][j[k],i[k]])

    def test_tracks(self):
        self.assertTrue(hasattr(ax,"tracks"),"missing tracks")
        s,a,r=real()
        large=[t for t in r['tracks'] if t['span']>67 and t['coverage']>.80 and t['width']>.5]
        self.assertGreaterEqual(len(large),2)
        self.assertEqual(len(r['tracks'])+sum(r['rejects'].values()),r['seeds'])
        for t in large:
         self.assertLess(t['scatter'],.25);self.assertGreater(t['agl'],3);self.assertAlmostEqual(np.linalg.norm(t['d']),1)
        self.assertTrue(any(abs(np.dot(b['d'],c['d']))>.999 and np.linalg.norm(b['p']-c['p'])>65 for b in large for c in large))

    def test_pairs(self):
        self.assertTrue(hasattr(ax,"pairs"),"missing pairs")
        s,a,r=real();pairs=ax.pairs(a)
        # Opposed vertical sides with a narrow flat elevated lid. Not parapets or array gaps.
        self.assertGreaterEqual(len(pairs),4)
        for t in pairs:
         self.assertGreater(t['span'],9);self.assertGreater(t['coverage'],.75);self.assertGreater(t['rise'],.43)
         self.assertLess(t['spread'],.19);self.assertGreater(t['width'],.4)
        self.assertGreaterEqual(sum(t['span']>11 and t['coverage']>.85 and t['width']<1.5 for t in pairs),3)

    def test_survey(self):
        self.assertTrue(hasattr(ax,"survey"),"missing survey")
        s,a,r=real();t,allpts,n=raw();selected=t[:n];out=allpts[:n]
        self.assertEqual(len(out),len(selected))
        for t,(v,ix) in zip(selected,out):
         self.assertGreater(len(v),800);self.assertTrue(np.all(np.diff(ix)>0));self.assertLess(np.max(abs(v[:,2]-t['top'])),3.1)
         v0=next(ob.Survey(s).surfaces()).xyz
         if ix[0]<len(v0): np.testing.assert_array_equal(v[0],v0[ix[0]])

    def test_fit(self):
        self.assertTrue(hasattr(ax,"fit"),"missing fit")
        tracks,clouds,n=raw();rows=fits()
        accepted=[f for f in rows[:n] if not f['reject']]
        self.assertGreaterEqual(len(accepted),3)
        for f in accepted:
         self.assertGreater(f['length'],11);self.assertGreater(f['stations'],10)
         self.assertLess(f['wall_p90'],.13);self.assertLess(f['top_p90'],.09)
         self.assertGreater(f['height'],.45);self.assertGreater(f['width'],.5)
         self.assertLess(f['gap'],.55);self.assertLess(f['center_p90'],.12)
         self.assertLess(f['width_p90'],.16)
        periodic=[i for i,t in enumerate(tracks) if t['span']>65 and t['coverage']<.77]
        self.assertGreaterEqual(len(periodic),2)
        for i in periodic:self.assertTrue(rows[i]['reject'])

    def test_photo(self):
        self.assertTrue(hasattr(ax,"photo"),"missing photo")
        s,a,r=real();cams=ob.geometry(s);images=ax.ModelingImages();active=[f for f in fits()[:raw()[2]] if not f['reject']];reports=[r for f,r in photos() if any(f is g for g in active)]
        ok=[r for r in reports if not r['reject']];self.assertGreaterEqual(len(ok),2)
        for r in ok:
         self.assertGreaterEqual(len(r['joints']),3);self.assertLess(r['pitch_err'],.15)
         self.assertGreater(r['depth_two'],.90);self.assertLess(r['edge_med_px'],4.)
         self.assertGreater(r['angle_deg'],15);self.assertGreaterEqual(len(r['used']),3)
         for v in r['used']:
          self.assertEqual(v['role'],'modeling');self.assertEqual(v['name'],cams[v['sequence']]['name']);self.assertEqual(len(v['sha256']),64)
        wrong=dict(active[0]);wrong['start']=wrong['start']+np.array([0.,1.5,0.]);wrong['end']=wrong['end']+np.array([0.,1.5,0.]);self.assertTrue(ax.photo(wrong,cams,images)['reject'])
        with self.assertRaises((AssertionError,ValueError,RuntimeError)):ax.photo(active[0],[dict(cams[0],role='invalid')],images)

    def test_turns(self):
        self.assertTrue(hasattr(ax,"turns"),"missing turns")
        s,a,r=real();rows=[(f,p) for f,p in photos() if not p['reject']];results=[t for f,p,t in routes()]
        self.assertEqual(len(results),len(rows));ok=[t for t in results if not t['reject']];self.assertGreaterEqual(len(ok),2)
        for t in ok:
         self.assertGreater(t['turn_length'],14);self.assertGreater(t['run_length'],27);self.assertGreater(t['rise'],.45)
         self.assertLess(t['center_p90'],.11);self.assertLess(t['top_p90'],.13)
         self.assertGreater(t['depth_two'],.9);self.assertGreaterEqual(len(t['used']),3)
         self.assertLess(t['edge_med_px'],4.);self.assertLess(t['width_change_p90'],.17)
         self.assertGreaterEqual(t['ramp_cloud'],60);self.assertGreaterEqual(t['ramp_verified'],2)

    def test_round_vote(self):
        self.assertTrue(hasattr(ax,"round_vote"),"missing round_vote")
        t,clouds,n=raw()
        rows=[ax.round_vote(x,cloud[0]) for x,cloud in zip(t,clouds)]
        for r in rows[:n]: self.assertTrue(r['reject'])
        self.assertGreater(sum('radial_p90' in r for r in rows),3)
        for r in rows:
         if not r['reject']:
          self.assertLess(r['radial_p90'],.08); self.assertGreater(r['arc_deg'],125.); self.assertGreater(r['coverage'],.90)

    def test_scan(self):
        self.assertTrue(hasattr(ax,"scan"),"missing scan")
        s=next(s for s in ob.sites if ob.sites[s]['adapter']=='public_project' and len(ob.geometry(s))<100)
        with tempfile.TemporaryDirectory(dir=ax.HERE/'tmp') as work:
         out=Path(work)/s;ax.scan(s,out);j=json.loads((out/'candidates.json').read_text());self.assertEqual(j['site'],s)
         self.assertEqual(j['camera_count'],len(ob.geometry(s)));self.assertEqual(j['split'],'modeling');self.assertGreater(j['point_count'],1000);self.assertEqual(j['source_sha256'],ob.clouds(s)[1]);self.assertEqual(len(j['rows']),j['pairs']+j['tracks']);self.assertEqual(j['vlm_calls'],0)
         for row in j['rows']:self.assertIn('round',row);self.assertIn('fit',row)

    def test_brackets(self):
        self.assertTrue(hasattr(ax,"brackets"),"missing brackets")
        s,a,r=real()
        for f,p,t,m in supported():
         if t['reject']:continue
         self.assertFalse(m['reject']);self.assertGreaterEqual(len(m['arm']),3);self.assertGreaterEqual(len(m['return']),3)
         self.assertGreaterEqual(min(k['views'] for k in m['return']),3)
         self.assertTrue(all(k['under_points']>8 for k in m['return']))
         self.assertGreaterEqual(sum(k['under_points']>=4 for k in m['arm']),2)
         self.assertTrue(all(k['s']<t['ramp_start'] or k['s']>t['ramp_end']+.5 for k in m['return']))

    def test_loft(self):
        self.assertTrue(hasattr(ax,"loft"),"missing loft")
        s,a,r=real();import trimesh as tr
        for f,p,t,m in supported():
         v,faces,meta=ax.loft(s,f,p,t,m);mesh=tr.Trimesh(v,faces,process=False)
         self.assertTrue(mesh.is_volume);self.assertEqual(mesh.body_count,1);self.assertEqual(mesh.euler_number,2)
         self.assertEqual(len(meta['feet']),2*(len(m['arm'])+len(m['return'])))
         self.assertEqual(len(meta['centers']),2 if t['reject'] else 5)
         self.assertLessEqual(max(x['gap_min'] for x in meta['feet']),.001)
         self.assertGreaterEqual(min(x['gap_min'] for x in meta['feet']),0.)
         self.assertLess(max(x['gap_max'] for x in meta['feet']),.02)
         self.assertLess(abs(np.linalg.norm(np.diff(meta['centers'],axis=0),axis=1).sum()-(p['s1']-p['s0'] if t['reject'] else t['run_length'])),.01)
         self.assertEqual(len(meta['feet']),len({tuple(np.ravel(v[x['base'],:2])) for x in meta['feet']}))

    def test_qa(self):
        self.assertTrue(hasattr(ax,"qa"),"missing qa")
        s,a,r=real();accepted=[]
        for v,f,m in models():
         stats=ax.qa(s,v,f,m,[])
         self.assertFalse(stats['reject'],stats)
         for k in ['axis_breaks','section_changes','open_edges','nonmanifold','self_intersection','host_intersections']:self.assertEqual(stats[k],0)
         self.assertGreater(stats['checked_sections'],12);self.assertLess(stats['max_axis_error_m'],.0001)
         if len(m['centers'])>2:accepted.append((v,f,m))
        self.assertGreaterEqual(len(accepted),2)
        v,f,m=accepted[0];bad=v.copy();bad[0,2]+=.08;self.assertGreater(ax.qa(s,bad,f,m,[])['section_changes'],0)
        self.assertGreater(ax.qa(s,v,f[12:],m,[])['axis_breaks'],0)
        self.assertTrue(ax.qa(s,v,f,m,[(v+.03,f)])['reject'])

    def test_project_mesh(self):
        self.assertTrue(hasattr(ax,"project_mesh"),"missing project_mesh")
        s,a,r=real();cams=ob.geometry(s);imgs=ax.ModelingImages()
        for (f,p,t,m),(v,faces,meta) in zip(supported(),models()):
         j=ax.project_mesh(cams,imgs,v,meta,p,t);self.assertFalse(j['reject'],j['reject'])
         self.assertGreater(j['depth_two'],.90);self.assertLess(j['edge_med_px'],4);self.assertGreaterEqual(len(j['views']),3)
         self.assertGreater(j['stations'],90);self.assertTrue(all(x['camera']==cams[x['sequence']]['name'] for x in j['views']))
         if not t['reject']:self.assertGreater(j['ramp_depth_two'],.65)
        self.assertTrue(ax.project_mesh(cams,imgs,v+[0,0,1.5],meta,p,t)['reject'])

    def test_publish(self):
        self.assertTrue(hasattr(ax,"publish"),"missing publish")
        s,a,r=real();sites=[s,next(s for s in ob.sites if ob.sites[s]['adapter']=='public_project' and len(ob.geometry(s))<100)]
        with tempfile.TemporaryDirectory(dir=ax.HERE/'tmp') as work:
         for site in sites:
          out=Path(work)/site;ax.scan(site,out);ax.publish(out)
          patch=json.loads((out/'patch.json').read_text());self.assertEqual(patch['site'],site)
          report=json.loads((out/'report.json').read_text());self.assertEqual(report['accepted'],len(patch['extras']))
          self.assertEqual(report['accepted']+report['fallback'],len(report['rows']));self.assertEqual(report['vlm_calls'],0)
          if site==s:self.assertGreaterEqual(sum(x['evidence']['length_m']>27 for x in patch['extras']),2)
          else:self.assertEqual(patch['extras'],[])
          for x in patch['extras']:
           e=x['evidence'];self.assertEqual(x['kind'],'pipe');self.assertEqual(x['material'],'metal');self.assertTrue(x['id'].startswith('AX'));self.assertEqual(e['source'],'inferred')
           z=np.load(out/x['mesh']);self.assertEqual(set(z.files),{'v','f'});self.assertEqual(z['v'].shape[1],3);self.assertEqual(z['f'].shape[1],3);self.assertLess(z['f'].max(),len(z['v']))
           self.assertTrue((out/e['detail']).is_file());self.assertTrue((out/e['views']).is_file());self.assertEqual(e['mesh_sha256'],ob.sha(out/x['mesh']))
           views=json.loads((out/e['views']).read_text());self.assertGreaterEqual(len(views),2)
           for view in views[:2]:self.assertTrue((out/view['pair']).is_file());self.assertEqual(view['role'],'modeling')
