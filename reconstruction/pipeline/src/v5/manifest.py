"""Record the actual model inputs and review outputs separately from formal acceptance."""
from core import *
import platform
R=P/'releases/v5-01'
def collect():
 files={};notes={}
 def add(*paths):
  for x in paths:
   x=Path(x)
   assert x.is_file() and x.is_relative_to(P)
   files[str(x.relative_to(P))]=sha(x)
 for path in ['src/v5','src/rc5','configs/v5','tests/v5','tests/rc5','assets/vehicles']:
  add(*(x for x in (P/path).iterdir() if x.is_file() and x.suffix in ['.py','.json','.sh','.npz','.html']))
 add(P/'configs/scene_vocab_macro7.json',P/'releases/rc5-dev/raster.so',R/'viewport.blend',R/'README.md',R/'reader/index.html',*sorted((R/'reader/media').glob('*.webp')))
 nframes=ncamera=0
 for s in sites:
  out=folder(s);prior=work(s);geom=load(out/'domain.json')
  add(P/'configs'/('site_'+s+'.json'),prior/'geometry.json',prior/'dev_input.json',prior/'legacy_masks/views.json',prior/'legacy_masks/UNACCEPTED.blend',prior/'legacy_masks/votes.npz',prior/'legacy_masks/triangles.npz',prior/'legacy_masks/surface.npz',prior/'trial/surface.npz')
  add(*(p for p in out.iterdir() if p.is_file() and p.suffix in ['.blend','.json','.npz','.png','.jpg'] and p.name!='edit-test.blend'))
  add(R/('repeat-'+s+'.json'),R/'before_shore'/s/'one_factor.json',R/'before_shore'/s/'factor.npz')
  it=load(out/'inventory.json');qa=load(out/'qa.json');ui=load(out/'V5.ui.json')
  assert qa['sha']==sha(out/'V5.blend') and not qa['errors']
  assert load(out/'control.json')['identical']
  assert ui['0']['visible']<=ui['2']['visible']==qa['objects']
  assert ui['2']['visible']-ui['0']['visible']==sum(x['status']=='candidate' for x in it)
  assert [ui[str(i)]['shading'] for i in range(3)]==['MATERIAL','MATERIAL','OBJECT']
  assert all((out/f'V5{i}.png').stat().st_mtime>=(out/'V5.blend').stat().st_mtime for i in range(3))
  for x in it:
   if x['status']=='candidate':continue
   refs=set(x['frames'])|set(x.get('mask_frames',[]));assert len(refs)>=2 and refs<=set(geom['views'])
  a=np.load(out/'land.npz');w=np.load(out/'water.npz');p=np.load(out/'plane.npz')
  assert geom['area']==p['e'].sum() and sha(out/'plane.npz')==geom['plane'] and sha(out/'grid.npz')==geom['grid']
  assert geom['e_sha']==hashlib.sha256(p['e'].tobytes()).hexdigest()
  assert not ((a['src']!=0)&(a['w']!=0)).any()
  assert np.array_equal(w['w'],a['w'])
  tested=load(out/'test.json');assert tested['fixed']['total']==90
  assert tested['short_gate'] or not (a['src']==2).any()
  assert np.array_equal(a['h'][a['src']==1],a['a'][a['src']==1])
  stats=load(out/'compare.json')
  assert stats['summary']['n']==np.prod(properties(rect(s))[1])
  assert stats['summary']['all']==int((a['src']>0).sum()+(w['w']>0).sum())
  assert all(f['old']==f['paint'] and f['v5']<=f['off'] for f in stats['frames'])
  assert [i['view'] for i in stats['frames']]==[i['id'] for i in load(prior/'legacy_masks/views.json')]
  rep=load(R/('repeat-'+s+'.json'));assert len(rep)==13 and all(rep.values())
  temp=0
  for i in np.unique(w['body'][w['w']>0]):
   ras=w['body_'+str(i-1)]
   mask=w['body']==i
   assert np.min(ras[mask&(a['w']==2),1],initial=100)>=2
   temp+=int(((ras[:,:,1]<2)&mask&(a['w']==4)).sum())
  assert temp==0
  nframes+=len(geom['views']);ncamera+=len(stats['frames'])
  notes[s]=dict(source=qa['sha'],ui=[row['visible'] for row in ui.values()],confirmed=sum(q['status']!='candidate' for q in it),temporary_water_lt2=temp,reference=stats['summary'])
 assert nframes==360 and ncamera==23
 return dict(scope='V5-01 development only',formal=False,python=platform.python_version(),frames=nframes,comparisons=ncamera,sites=notes,files=files)
if __name__=='__main__':
 result=collect();file=R/'manifest.json'
 if sys.argv[1:]==['--create']:
  with file.open('x') as f:json.dump(result,f,ensure_ascii=False,indent=1,sort_keys=True)
 else:assert result==load(file)
 print('checked',len(result['files']),'files',[(s,val['temporary_water_lt2']) for s,val in result['sites'].items()])
