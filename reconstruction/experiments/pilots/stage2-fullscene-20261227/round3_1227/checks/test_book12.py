from core import *
from pathlib import Path
from collections import Counter
import sys,unittest,html.parser,json,hashlib,base64
X=Path(__file__).resolve().parents[1];target=X/'delivery'/sys.argv[1];Y=X/'native11'
class Delivery(unittest.TestCase):
 def test_road_maps(self):
  f=target/'index.html';self.assertTrue(f.exists(),'missing linked dossier');body=f.read_text();j=json.loads(body.split('<script id="payload" type="application/json">')[1].split('</script>')[0]);a=X/'review10';self.assertIn('id="roadPlan"',body);self.assertIn('id="pairDeltas"',body);self.assertEqual(len(j['lane']),106);self.assertEqual(set(j['lane']),{t['site']+'/'+t['id']for t in j['lights']if t['changed']});self.assertEqual(sum(t['part']>0 for t in j['buildings']),27);self.assertEqual(sum(t['simple']and not t['part']for t in j['buildings']),187);self.assertEqual(len(j['high']),29);self.assertEqual(j['visible'],40);self.assertEqual(sum(t['part']>0 and t['id']in ('B009','B005')for t in j['buildings']if t['newpart']),2);self.assertEqual(j['veto']['different'],[])
  for k,v in j['checks'].items():self.assertEqual(v,sha(X/k),k)
  for s in sites:
   r=load(X/'review11'/(s+'-physical.json'));self.assertEqual(j['sites'][s]['rtsha'],r['scope']['rt']['manifest']);self.assertEqual(j['sites'][s]['hash'],r['display']);self.assertEqual(sha(Y/s/'delta.json'),r['delta']);
   for k,t in r['maps'].items():
    self.assertEqual(t,j['lane'][s+'/'+k]);self.assertTrue(t['test'][0] and sum(t['test'])>=4);self.assertTrue(all(q['geometric']in ('observed','inferred') for q in t['points'] if q['clear']));self.assertEqual(len(t['map']),65)
  for z in j['trial']:
   self.assertEqual(len(z['pairkey']),64);self.assertEqual(len(z['photoset']),2)
  print('BOUND',len(j['lane']),len(j['checks']),sum(t['part']>0 for t in j['buildings']))
 def test_contents(self):
  f=target/'index.html';self.assertTrue(f.exists(),'missing private review');html=f.read_text();self.assertIn('HOLD',html);q=json.loads(html.split('<script id="payload" type="application/json">')[1].split('</script>')[0]);self.assertEqual(len(q['cases']),47);self.assertEqual(set(t['k'] for t in q['cases']),set(z['key']for group in ['joint_view','detail8']for z in load(X/'private'/group/'registry.json')));self.assertEqual(set(q['sites']),set(sites));self.assertEqual(len(q['buildings']),258);self.assertEqual(len(q['lights']),251);self.assertEqual(len(q['water']),182);self.assertEqual(len(q['probes']),981);self.assertEqual(len(set((z['site'],z['id'])for z in q['probes'])),981);self.assertEqual(len([z for z in q['probes'] if z['extra']]),42);self.assertEqual(sum(z['changed']for z in q['lights']),106);self.assertEqual(sum(z['simple']for z in q['buildings']),208);self.assertEqual(q['cache']['tickets'],80);self.assertEqual(len(q['trial']),7);self.assertEqual(sum(x['use']for x in q['trial']),3);self.assertEqual(sum(x['hits']for x in q['lights']if x['changed']),524);self.assertTrue(all(t['hits']==t['rt_hits']and not t['overlap'] for t in q['lights'] if t['changed']));self.assertEqual(sum('exp' in r for r in q['cases']),5);self.assertEqual(sum(z['draw']for z in q['water']),70)
  for s,t in q['sites'].items():
   p=target/t['file'];self.assertEqual(sha(p),sha(Y/s/'model.blend'));self.assertEqual(sha(p),t['hash']);self.assertEqual(t['rtsha'],sha(Y/s/'rt/manifest.json'))
  for t in q['cases']:
   for k in ['photo','before','after']:
    url=t[k];self.assertTrue(url.startswith('data:image/jpeg;base64,'));self.assertGreater(len(base64.b64decode(url.split(',')[1],validate=True)),1000);self.assertEqual(sha(target/'views'/k/(t['k']+'.png')),t['hashes'][k])
  n=sum(f.is_file()for f in target.rglob('*'));self.assertEqual(n,149);print('PACKAGE',n,sha(f),f.stat().st_size)
 def test_record(self):
  f=target/'index.html';txt=f.read_text();a=json.loads(txt.split('<script id="payload" type="application/json">')[1].split('</script>')[0]);self.assertIn('native',a,'missing corrected assembly');self.assertEqual(len(a['contacts']['pairs']),11);self.assertIn('T0005',txt);self.assertIn('id="taperPairs"',txt);self.assertIn('id="canopyList"',txt);self.assertEqual(sum(len(v['decisions']) for v in a['strong_validation'].values()),6);self.assertEqual(set(a['native']),set(sites));self.assertEqual(sum(v['n'] for v in a['native'].values()),251);self.assertEqual(sum(v['files']for v in a['native'].values()),17061);self.assertEqual(sum(v['different_source'] for v in a['native'].values()),31);self.assertEqual(sum(v['impacted'] for v in a['native'].values()),46);self.assertEqual(sum(v['weak_count'] for v in a['native'].values()),100)
  for t in a['cases']:
   if t.get('exp'):
    self.assertEqual(t['direct'],load(X/'review11'/(t['k']+'_direct.json')));self.assertEqual(t['direct']['old'],a['native'][t['site']]['source_display']);self.assertEqual(t['grad']['new'],t['direct']['old'])
  for s,v in a['native'].items():
   src=load(X/'review11'/(s+'-replay.json'));self.assertEqual(v['source_display'],src['links']['matched9']['blend']);self.assertEqual(a['sites'][s]['hash'],src['links']['native11']['blend']);self.assertFalse(v['wrong']);self.assertEqual(a['sites'][s]['size'],(Y/s/'model.blend').stat().st_size);self.assertEqual(v['source_rt'],src['links']['matched9']['rt']['manifest'])
  print('VERIFIED NATIVE',len(a['cases']),len(a['checks']))
 def test_cliff(self):
  txt=(target/'index.html').read_text();a=json.loads(txt.split('<script id="payload" type="application/json">')[1].split('</script>')[0]);self.assertTrue('id="wallFocus"' in txt,'missing separate physical and visual controls');n=0
  for card in a['cases']:
   if 'exp'not in card:continue
   n+=1;k=card['k'];s=card['site'];self.assertEqual(card['edgecase'],load(X/'landexp/fillet12b'/s/'metrics.json')['roi'][k]);self.assertEqual(card['hashes']['after'],load(X/'private/wall12_original/model'/(k+'.json'))['sha256'])
   for md in ('coat','shape','both'):
    d=X/'private'/('wall12_'+md);f=d/'model'/(k+'.png');ref=load(f.with_suffix('.json'));self.assertEqual(card['hashes'][md],sha(f));self.assertEqual(ref['model_sha'],sha(X/'landexp/fillet12b'/s/md/'model.blend'));self.assertEqual(ref['pose_hash'],card['pose']);self.assertEqual(card['wall'][md]['r3'],load(d/'line'/(k+'_direct.json')));self.assertEqual(card['wall'][md]['d5'],load(d/'line'/(k+'.json')));self.assertEqual(card['wall'][md]['r3']['old'],a['sites'][s]['hash']);self.assertTrue(len(base64.b64decode(card[md].split(',')[1],validate=True))>5000)
  self.assertEqual(n,5);self.assertEqual(sum(z['weak_large'] for z in a['native'].values()),51);self.assertEqual(sum(bool(x['strong'])for x in a['lights']if x['changed']),6)
if __name__=='__main__':unittest.main(argv=['delivery'])