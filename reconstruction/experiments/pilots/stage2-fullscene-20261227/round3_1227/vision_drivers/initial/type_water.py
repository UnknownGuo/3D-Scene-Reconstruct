from receipt import *
from pathlib import Path
import json
s=Path('complement');rows=json.loads((s/'records.json').read_text());os.chdir(s);questions=[]
for q in rows:
 if q['id'].startswith('H'):continue
 assert q['has_three'] and len(q['images'])==3
 questions.append(dict(id=q['id'],site='reservoir',key=key(q),photos=[dict(path=q['file'],sha256=q['sha256'])],prompt='三幅不同方向原片横拼，限定每幅的正中央约1/8宽区域，忽略外围，只选三视共同支持的形态。只能输出一个词：floating_leaf=成簇贴水散布的可辨圆形浮叶、浮萍状颗粒；aquatic_tuft=可辨挺立、细枝状水草；plant_uncertain=能辨水面植物但分不清形态；shoal=可辨连续水下底纹或浅滩；reflection=强耀斑、镜像；open_water=普通水面；solid=明确实物或陆地；unknown=看不清、遮挡、或冲突。水色不是植物或水深依据，不能依据褐色断言浅滩。',choices=['reflection','open_water','floating_leaf','aquatic_tuft','plant_uncertain','shoal','solid','unknown']))
with concurrent.futures.ThreadPoolExecutor(max_workers=2)as ex:items=list(ex.map(lambda x:run(x,'gpt-6.2-sol',sys.argv[1]=='live'),questions))
assert len(items)==6;d=json.dumps(items,sort_keys=True,indent=1,ensure_ascii=False);p=Path('morphology.json')
if not p.exists():p.open('x').write(d)
assert p.read_text()==d;print('verified',sha(p))
