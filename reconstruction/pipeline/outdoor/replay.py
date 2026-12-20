"""Compact replay of actual accepted, rejected and retried model actions. No fabricated steps."""
from coreio import *
def replay(path,add):
    folder=path/'steps'
    steps=[];failures=[]
    for f in sorted(folder.glob('*.json')):
        item=load(f);d=item['decision'];step=item['step']
        if not d:
            failures.append(dict(stage=step,attempt=item['attempt']))
            continue
        require(step==len(steps)+1 and d['tool']in item['allowed'],'out of order')
        media=[]
        for k,(name,value) in enumerate(item['inputs'].items()):
            source=folder/name;require(source.parent==folder and sha(source)==value,'modified model input')
            label='replay-%02d-%02d'%(step,k)
            add(label,source);media.append(label)
        require(media,'missing visual input')
        steps.append(dict(stage=item['name'],selected=d['tool'],allowed=item['allowed'],seconds=round(item['elapsed'],2),media=media))
    engine=load(path/'engine.json')
    require(engine['revision']==load(X/'models/Qwen3-VL-4B-Instruct/PINNED.json')['revision'],'unsupported checkpoint')
    return dict(calls=steps,rejected=failures,model=engine['model'],revision=engine['revision'])
