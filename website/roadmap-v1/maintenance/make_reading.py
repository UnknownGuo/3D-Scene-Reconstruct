"""Produce the two reading files alongside the existing private report. Never send that folder to dist."""
import argparse, re, shutil
from pathlib import Path
doc=Path(__file__).resolve().parents[1]
dest=Path(argparse.ArgumentParser().parse_known_args()[1][0]).resolve()
assets=dest/'技术预研/assets'
assert assets.is_dir()
diagram='fig_object_criteria.svg'
# Preserve files referenced by the original immutable Mac report.
local_names={'fig_region_'+k+'.webp':'fig_region_'+k+'_v2.webp' for k in ('view','plan','other','coverage')}
local_names['fig_region_view.webp']='fig_region_view_v3.webp'
def local_asset(text):
 for old,new in local_names.items():
  text=text.replace('产品实证/'+old,'产品实证/'+new)
 return text
for p in (doc/'site/dist/figures').iterdir():
 if p.name.startswith(("fig_street_","fig_region_")):
  (dest/"产品实证").mkdir(exist_ok=True)
  shutil.copyfile(p,dest/"产品实证"/local_names.get(p.name,p.name))
 elif p.name!=diagram:
  assert (assets/'figures'/p.name).read_bytes()==p.read_bytes(),p
for name in ['l1.html','street.html','view-mesh.js']:
 assert (assets/name).read_bytes()==(doc/'assets'/name).read_bytes()
shutil.copyfile(doc/'assets/figures'/diagram,dest/'粗模验收示意.svg')
content=(doc/'丽水三维重建_进展图谱.html').read_text().replace('assets/figures/'+diagram,'粗模验收示意.svg').replace('assets/figures/fig_region_', '产品实证/fig_region_').replace('assets/figures/fig_street_', '产品实证/fig_street_').replace('assets/','技术预研/assets/')
(dest/'研发进度树.html').write_text(local_asset(content))
md=(doc/'进展章节/06_产品研发路线与粗模验收.md').read_text().replace('](../assets/figures/'+diagram,'](粗模验收示意.svg').replace('](../assets/figures/fig_region_', '](产品实证/fig_region_').replace('](../assets/figures/fig_street_', '](产品实证/fig_street_').replace('](#node=','](研发进度树.html#node=')
def heading(m):
 k=m[1]
 return ('####' if '-' in k else '###' if len(k)>2 else '##')+' '+k+'　'
md=re.sub(r'^## \[(P[\w-]+)\] ',heading,md,flags=re.M)
md=md.replace('\n## P0','\n[在线研发树](https://3d.mingqiguo.com/)　·　[离线研发树](研发进度树.html)　·　[单件验收](研发进度树.html#node=P4A)　·　[分区门槛](研发进度树.html#node=P4A-2)\n\n## P0')
(dest/'研发路线与粗模验收标准.md').write_text(local_asset(md))
