from foundation import *
from PIL import Image
def verify(dst):
    meta=load(dst/'source.json');check=load(dst/'verified.json');report=load(dst/'metrics.json')
    for k in ('Building.blend','Context.blend'):
        need(digest(dst/k)==check[k]['sha'] and check[k]['toggle'],'verification and output must match')
        need(report['parts']==check[k]['additional_visible'],'reported part count')
    for k in ['aligned.png','detail.png','before.png','overview.png','photo.jpg','overlay.png']:
        with Image.open(dst/k) as im:im.verify()
    refs={}
    for f in ['source.json','side_sources.json','fit_depth_sources.json','review_sources.json','rescan_inputs.json']:
        if not (dst/f).exists(): continue
        r=load(dst/f)
        for name,val in (r['receipts'] if f=='source.json' else r).items():
            for t,sha in val.items():
                if t in refs.get(name,{}):need(refs[name][t]==sha,'evidence drift')
                refs.setdefault(name,{})[t]=sha
    if (dst/'fit_depth_sources.json').exists():
        from receipts import split
        pri=load(dst/'fit_depth_sources.json');review=load(dst/'review_sources.json')
        need(split(meta['framebook'],pri|review)==(pri,review),'mixed role receipts')
    s=meta['site'];job=load(ROOT/'batch'/s/'job.json')
    need(digest(ROOT/'batch'/s/'job.json')==meta['job'] and meta['binding']['modeling_only'],'changed job or role')
    allowed={x['name']for x in job['frames']if x['role']=='modeling'}
    need(set(refs)<=allowed,'unexpected frame')
    result=dict(scene=s,target=meta['bid'],status='development' if report['kept']else 'no_accepted_detail',evidence_frames=len(refs),modeling_only=True,formal=False,outputs={p.name:digest(p)for p in dst.iterdir()if p.is_file()and p.suffix in {'.json','.blend','.jpg','.png','.npz'} and p.name!='delivery.json'})
    save(dst/'delivery.json',result)
    print(s,meta['bid'],result['status'],len(refs),flush=True)
if __name__=='__main__':verify(Path(sys.argv[1]).resolve())
