import unittest,importlib.util,json,tempfile
from pathlib import Path
import numpy as np

class Release(unittest.TestCase):
    def test_real_patch(self):
        self.assertIsNotNone(importlib.util.find_spec('deliver_fx'),'no evidence sink')
        from deliver_fx import emit, verify
        from core import sites
        with tempfile.TemporaryDirectory(dir='.') as loc:
            counts=[]
            for key in sites:
                stats=emit(key,['part00'],Path(loc))
                p=Path(loc)/key/'patch.json'
                rows=json.loads(p.read_text());self.assertEqual(rows['site'],key)
                self.assertEqual(stats['masks'],stats['mask_ledger_count'])
                self.assertEqual(stats['accepted'],len(rows['extras']))
                self.assertEqual(stats['proposals'],stats['rejected_votes']+stats['votes_in_fused'])
                self.assertEqual(stats['fused'],stats['accepted']+stats['rejected_fused'])
                self.assertGreater(stats['frames'],0)
                self.assertEqual(verify(p),len(rows['extras']))
                for e in rows['extras']:
                    self.assertTrue(e['id'].startswith('FX') and e['inferred'])
                    self.assertGreaterEqual(len(set(e['cameras'])),2)
                    self.assertEqual(len(e['cameras']),len(e['evidence']['supports']))
                    self.assertGreater(len(e['feet_xyz']),0)
                    self.assertEqual(e['evidence']['source'],'inferred')
                    self.assertTrue(e['evidence']['fit']['source'])
                    for f in ['mesh','rt_mesh']:
                        self.assertFalse(Path(e[f]).is_absolute())
                        arr=np.load(p.parent/e[f]);self.assertEqual(arr['v'].shape[1],3)
                        self.assertTrue(np.isfinite(arr['v']).all())
                counts.append(stats['accepted'])
            self.assertGreater(sum(counts),0)

    def test_seat_contact_uses_depth_not_blanket_fill(self):
        import deliver_fx as d
        from mount import assemble
        from observations import geometry,sites
        self.assertTrue(hasattr(d,'contact_depth'),'no alternate measurement at feet')
        valid=0
        for site in sites:
            rows=d.readvotes(site,['part00'])[0]
            fitted=[p for p in d.fuse(rows)[0] if p['kind']=='bench']
            if not fitted:continue
            sc=d.Scene(site);cams=geometry(site)
            for p in fitted:
                try:feet=assemble(p,sc.ground)[4]
                except ValueError:continue
                if all(sc.valid(x[:2]) for x in feet):continue
                hits=d.contact_depth(cams,p,feet)
                self.assertEqual(len(hits),len(feet))
                self.assertEqual(max(map(len,d.contact_depth(cams,p,feet+[0,0,12]))),0)
                if all(len(h)>=2 for h in hits):valid+=1
                with self.assertRaises(ValueError):d.safety(sc,p,feet,assemble(p,sc.ground)[0],[],contact=[[] for _ in feet])
        self.assertGreater(valid,0)

    def test_axis_reprojection_real_controls(self):
        import deliver_fx as d
        from observations import geometry,sites
        self.assertTrue(hasattr(d,'measure'),'no mask reprojection gate')
        rows={r['key']:r for r in map(json.loads,Path('pred/part00.jsonl').read_bytes().splitlines())}
        successes=[]
        for site in sites:
            pts=d.fuse(d.readvotes(site,['part00'])[0])[0]
            if not pts:continue
            cams=geometry(site);sc=d.Scene(site)
            for p in pts[:4]:
                m=d.measure(p,cams,sc.ground,rows)
                self.assertEqual(len(m),len(p['supports']))
                if sum(v['inlier'] for v in m)>=2:successes.append(p)
                wrong=d.measure(dict(p,xy=p['xy']+[300,200]),cams,sc.ground,rows)
                self.assertLess(sum(v['inlier'] for v in wrong),2)
        self.assertGreater(len(successes),0)

    def test_clipping_does_not_bridge_a_gap(self):
        import deliver_fx as d
        self.assertTrue(hasattr(d,'clip_span'),'no support clipping')
        item=dict(kind='fence',length=23.,xy=np.array([0.,0.]),axis=np.array([1.,0.]))
        good=lambda xy:xy[0]<-1 or xy[0]>4
        resolved=d.clip_span(item,good)
        end=resolved['xy'][0]+resolved['length']/2
        self.assertLess(end,-1.)
        self.assertGreater(resolved['length'],9.)
        self.assertEqual(resolved['parent_length'],23.)
        self.assertEqual(d.clip_span(item,lambda p:True)['length'],item['length'])
        with self.assertRaises(ValueError):d.clip_span(item,lambda xy:abs(xy[0])<.5)

    def test_sparse_grid_requires_stereo_contact(self):
        import deliver_fx as d
        self.assertTrue(hasattr(d,'retry_ground'),'no depth-backed recovery')
        from observations import geometry,sites
        n=0
        for s in sites:
            cams=geometry(s)
            if len(cams)>200:continue
            sc=d.Scene(s);parts=['part00','part01']
            accepted,records,_,_,_=d.readvotes(s,parts)
            frames={r['key']:r for part in parts for r in map(json.loads,Path('pred',part+'.jsonl').read_bytes().splitlines()) if r['site']==s}
            extra=d.retry_ground(sc,cams,records,frames,parts)
            ids={(x['name'],x['index']) for x in accepted}
            for row in extra:
                self.assertNotIn((row['name'],row['index']),ids)
                self.assertFalse(sc.valid(row['xy']))
                self.assertTrue(row['requires_depth'])
                self.assertIn(row['k'],[0,1])
            for p in d.fuse(accepted+extra)[0]:
                if not any(v.get('requires_depth') for v in p['supports']):continue
                ft=np.r_[p['xy'],sc.ground(p['xy'])][None]
                with self.assertRaises(ValueError):d.safety(sc,p,ft,ft,[],[[]])
                hits=d.contact_depth(cams,p,ft)
                if len(hits[0])>=2:
                    d.safety(sc,p,ft,ft,[],hits);n+=1
        self.assertGreater(n,0)
