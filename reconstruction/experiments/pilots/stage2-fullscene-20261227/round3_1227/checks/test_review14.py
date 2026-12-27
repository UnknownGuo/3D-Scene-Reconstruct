import sys,unittest,json
from pathlib import Path
class Review(unittest.TestCase):
 def test_counts_and_disclosure(self):
  text=Path(sys.argv0).read_text();data=json.loads(text.split('<script id="payload" type="application/json">')[1].split('</script>')[0]);rows=data['probes'];self.assertIn('rfCohorts',data,'Missing distinct reference groups and actual intersections');self.assertEqual(len({(c['site'],c['id'])for c in rows}),981)
  for name,extra,expected in [('fixed',False,(939,48,38)),('added',True,(42,3,2)),('combined',None,(981,51,40))]:
   g=[x for x in rows if extra is None or x['extra']==extra];losses=[sum(a and not b for a,b,*_ in r['scores'])for r in g];out=data['rfCohorts'][name];self.assertEqual((len(g),sum(k>=1 for k in losses),losses.count(2)),expected);self.assertEqual((out['n'],out['once_or_more'],out['both']),expected)
  for token in ['历史 parent','51 站至少一次','40 站两次','100 盏','51 盏','5,471','5,625','B009','展示来源','test_no_overlap','仅 1 站','0 站','380 条','未并入七景']:
   self.assertIn(token,text.split('<script id="payload"')[0]+text.split('</script>')[-2],token)
  for s,z in data['sites'].items():self.assertIn('native11/'+s+'/delta.json',data['checks'])
  self.assertNotIn('相对焊接参照，38 站',text.split('<script id="payload"')[0]);self.assertEqual(len(data['rerender']),47);self.assertEqual(sum(x['pixels']for x in data['rerender'].values()),703)
if __name__=='__main__':
 sys.argv0=sys.argv.pop(1);unittest.main()
