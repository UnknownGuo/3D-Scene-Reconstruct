"""Retry only unanswered rows with their original pixels and identifiers."""
from equip_scan4 import *
from machinery4 import volume_decisions
def fill(keys):
    review=[]
    for k in keys:
        q=DATA/k
        for page in load(q/'volumes.json')['pages']:
            p=q/page['file']
            rows=load(p.with_suffix('.json'))['findings']
            for j,t in enumerate(page['tags']):
                if sum(i['id']==t['id']for i in rows)==1:continue
                need(page['sha']==digest(p),'changed page')
                chip=np.split(cv2.imread(str(p)),len(page['tags']))[j]
                path=p.with_name(p.stem+'_row'+str(t['id'])+'.png')
                if not path.exists():need(cv2.imwrite(str(path),chip),'chip save')
                retry=dict(file=path.name,sha=digest(path),tags=[t])
                need(query(q,retry),'recovery failed')
                value=volume_decisions(q,False).get(t['id'])
                need(value,'torn row')
                review.append(dict(key=k,index=t['id'],reply=value,original=page['sha'],receipt=digest(path.with_suffix('.json'))))
                print(k,'row',t['id'],value['kind'],value['evidence'],flush=True)
        volume_decisions(q)
    commit(R/'volume_retries.json',review)
if __name__=='__main__':fill(list(readlist()))
