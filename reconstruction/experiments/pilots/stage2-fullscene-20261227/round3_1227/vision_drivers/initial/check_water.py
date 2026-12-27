from receipt import *
from pathlib import Path
import json
s=Path('survey');rows=json.loads((s/'records.json').read_text());os.chdir(s);questions=[]
for q in rows:
 if q['id'].startswith('H'):continue
 assert q['has_three'] and len(q['images'])==3
 questions.append(dict(id=q['id'],site='reservoir',key=key(q),photos=[dict(path=q['file'],sha256=q['sha256'])],prompt='附图由三幅不同拍摄方向的原片横向拼成，只判每幅正中心小区（正中央约1/8宽）的同一水面目标，忽略四周。对波光、色斑与底纹严格区分。只输出一个主类别枚举：open_water 普通水面含波纹；reflection 大块强反光或明显镜像；floating_vegetation 可辨成片水草、浮叶或挺水植物；shoal 可辨浅滩底纹；solid 明确实物结构；unknown 看不清或证据互相冲突。不要把水色本身当证据。',choices=['reflection','open_water','floating_vegetation','shoal','solid','unknown']))
with concurrent.futures.ThreadPoolExecutor(max_workers=2)as ex:items=list(ex.map(lambda x:run(x,'gpt-6.2-sol',sys.argv[1]=='live'),questions))
assert len(items)==6;d=json.dumps(items,sort_keys=True,indent=1,ensure_ascii=False);p=Path('confirmation.json')
if not p.exists():p.open('x').write(d)
assert p.read_text()==d;print('verified',sha(p))
