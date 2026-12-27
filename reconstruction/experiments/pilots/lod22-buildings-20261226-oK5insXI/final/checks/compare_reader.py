"""Optional presentation and saved scene equivalence checks after independent reconstruction."""
from foundation import *
from pathlib import Path
from PIL import Image
import argparse
def compare(control):
    c=load(ROOT/'checks/cross_run.json')
    need(c['all_geometry_scores_equal']and Path(c['control']).resolve()==control,'missing core equality')
    need(digest(control/'checks/lod22-source.tar.gz')==digest(ROOT/'checks/lod22-source.tar.gz'),'application version drift')
    need(load(ROOT/'checks/view10_scores.json')==load(control/'checks/view10_scores.json'),'view 10 recombination mismatch')
    records={};combined=load(ROOT/'checks/view10_scores.json')
    for site,slot in combined['sites'].items():
        a=ROOT/'batch'/site;b=control/'batch'/site
        v=load(a/'review_view.json');u=load(b/'review_view.json')
        need(v['source_sha256']==digest(a/'model.blend')and u['source_sha256']==digest(b/'model.blend'),'stale scene')
        extra=bool(slot['viewing_file'])
        if extra:
            for d,r in ((a,v),(b,u)):need(digest(d/'review.blend')==r['sha256'],'viewing file drift')
            for q in ['readback.json','readback.npz','readlayers.json']:
                f=Path('checks/review')/site/q
                need(digest(ROOT/f)==digest(control/f),'saved mixed scene drift')
        for receipt in [v,u]:
            receipt.pop('source_sha256')
            if extra:receipt.pop('sha256')
        need(v==u,'selection detail drift')
        key=Path('checks/thresholds')/(site+'-reprojected.json')
        r=load(ROOT/key);t=load(control/key)
        for folder,trial in [(a,r),(b,t)]:
            need(digest(folder/trial['file'])==trial.pop('digest'),'reprojection file drift')
        need(r==t,'different registered pixel comparisons')
        records[site]=dict(selected=slot['selected'],reprojected=len(r['checked']),mixed_copy=extra,matched=True)
    print('VIEW_EQUIVALENCE',len(records),sum(len(x['selected'])for x in records.values()),sum(x['reprojected']for x in records.values()))
    d=load(ROOT/'checks/reader_files.json');e=load(control/'checks/reader_files.json')
    need(set(d)==set(e),'different reader inventory')
    need(all(digest(ROOT/'docs'/path)==h for path,h in d.items()),'changed local reader')
    imgs=[k for k in d if k.endswith(('.jpg','.png'))]
    missing=[];changed=[]
    for k in imgs:
        path=ROOT/'docs'/k
        with Image.open(path) as im:
            im.verify()
        if d[k]!=e[k]:
            changed.append(k)
            with Image.open(path)as im, Image.open(control/'docs'/k)as ref:
                need(im.size==ref.size,'wrong image size '+k)
                err=np.abs(np.asarray(im.convert('RGB'),dtype=int)-np.asarray(ref.convert('RGB'),dtype=int))
                if np.any(err):missing.append(dict(name=k,max_abs=int(err.max()),mean_abs=float(err.mean())))
    print('READER_COMPARE',len(d),'images',len(imgs),'different files',len(changed),'decoded image differences',len(missing))
    for path in ['index.html','复核与运行.md']:
        def read(folder):return (folder/'docs'/path).read_text().replace(str(folder),'ROOT_REPLACEMENT')
        need(read(control)==read(ROOT),'unexpected difference in '+path)
    test=load(ROOT/'checks/reader/verification.json')
    need(not(test['errors'] or test['network'] or test['missing'])and test['records']==load(ROOT/'result.json')['objects'],'incomplete browser verification')
    need(digest(ROOT/'checks/bands.json')==digest(control/'checks/bands.json'),'diagnostic mismatch')
    save(ROOT/'checks/supplemental_compare.json',dict(checked=records,control=str(control),source_hash=digest(ROOT/'checks/lod22-source.tar.gz'),
        changed_image_files=changed,pixel_differences=missing,images=len(imgs),same_text_excluding_run_path=True,all_mesh_data_equal=True))
    print('FINAL_CHECKS',len(records),'OK')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--control',type=Path,required=True);args=p.parse_args();compare(args.control.resolve())
