"""Stage a local coarse-only index. No edits to the scenes and no public upload."""
from pathlib import Path
import html
import json
import re
import shutil
import sys
from coreio import X, U, load, sha, require, log, fingerprint, save, path_for, stamp
from scene_view import create


def checked_copy(src, dst):
    digest = sha(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or sha(dst)!=digest:
        tmp=dst.with_suffix(dst.suffix+'.part')
        shutil.copyfile(src,tmp)
        require(sha(tmp)==digest, 'copy changed')
        tmp.replace(dst)
    return digest


def water_receipts(root, model):
    """A missing surface receipt cannot turn a reviewed child into a parent."""
    out = root/'assembly'
    paths = (root/'surface.json', root/'diagnostics/water_checked.json', out/'water_evidence.npz')
    ledger = load(out/'water.json')
    if not any(p.exists() or p.is_symlink() for p in paths) and 'review' not in ledger:
        return None
    require(all(p.is_file() and not p.is_symlink() for p in paths), 'incomplete water review')
    survey, audit = load(paths[0]), load(paths[1])
    from water_review import artifacts, same_record
    require(same_record(ledger.get('review'), survey) and audit.get('artifacts') == artifacts(out)
            and audit['checker'] == sha(X/'check_water_review.py')
            and survey['code'] == sha(X/'water_review.py'), 'water audit expired')
    require(audit['sha'] == model and audit['source'] == sha(paths[0]), 'invalid water release')
    if 'parent' in survey:
        require(audit.get('site') == root.parent.name and audit.get('child') == root.name
                and audit.get('parent') == survey['parent'],
                'wrong water handoff')
    return survey, audit


def water_summary(survey):
    """Use separate denominators for screened disputes and unresolved cells."""
    columns = ('added', 'returned_bed', 'former_ground', 'old_disputed', 'new_disputed',
               'old_ambiguous', 'new_ambiguous', 'direct_preserved', 'shifted')
    require(all(type(survey.get(k)) is int and survey[k] >= 0 for k in columns),
            'invalid water summary')
    row = {k:survey[k] for k in columns}
    changed = [item for item in survey['detail'] if item['add']]
    require(row['shifted'] == 0 and sum(item['add'] for item in changed) == row['added']
            and row['former_ground'] <= row['added'] and row['old_disputed'] == row['new_disputed'],
            'inconsistent water summary')
    row['min_angles'] = min((item['minimum_directions'] for item in changed), default=0)
    lines = [f"复核前后，未决格分别为 {row['old_ambiguous']:,} 和 {row['new_ambiguous']:,} 格。",
             f"争议格均为 {row['old_disputed']:,} 格。"]
    if row['added']:
        lines.append(f"新增 {row['added']:,} 格临时水面，每格至少有 {row['min_angles']} 个方位的分类票，"
                     f"其中 {row['former_ground']:,} 格原按地面处理。")
    if row['returned_bed']:
        lines.append(f"撤回 {row['returned_bed']:,} 格临时水面，恢复的坡面仅用于显示。")
    lines.append(f"保留全部 {row['direct_preserved']:,} 格直接路面参照。未调整原池标高。"
                 "水面与岸线尚无测量真值。")
    row['text'] = ''.join(lines)
    return row


def prepare(key, record, output):
    root = path_for(key,record['batch'])
    source = load(root/'source.json')
    images=load(root/'undistorted.json')['images']
    model = load(root/'models.json')
    plan = load(root/'dense_plan.json')
    mapping = load(root/'alignment.json')
    qa = load(root/'assembly/qa.json')
    receipts = water_receipts(root,qa['sha'])
    if receipts is not None:
        require('survey' in receipts[1]['artifacts'], 'water handoff requires a mapped survey')
    cfg = load(root/'diagnostics/health.json')
    cloud = load(root/'fusion.json')
    brief = load(U/key/'SOURCE.json')
    credit = load(X/'sources.json')[key]
    number = model['registered']
    ordered = plan['images']
    require(source['key']==key and source['digest']==fingerprint(source['files'])==plan['source']==mapping['source']==model['source'],'source mismatch')
    require(brief['sha256']==credit[4] and brief['count']==len(source['files']),'archive mismatch')
    require(brief['license']=='CC BY 4.0','missing source terms')
    require(sorted(images)==ordered and number == len(ordered)==cfg['registered'],'registration count')
    split = {role:{r['name'] for r in source['files'] if r['role']==role} for role in ('check','model')}
    require(len(split['model'])==model['total'] and len(split['check'])==cfg['unused'],'source count')
    require(not split['model'] & split['check'] and set(ordered)<=split['model'],'unapproved exposure')
    for receipt in ('semantic','depth'):
        names=[u['name'] for u in load(root/(receipt+'.json'))['frames']]
        require(sorted(names)==ordered,'inconsistent processing subset')
    require(not qa['errors'] and qa['sha']==cfg['sha']==sha(root/'assembly/Scene.blend'),'unverified model')
    require(cloud['params']==sha(root/'dense_plan.json'),'cloud receipt')
    folder=record['folder']
    require(Path(folder).name==folder and folder not in ('','.','..'),'folder label')
    files={}
    for kind,path in [('scene','assembly/scene.png'),('overhead','assembly/overhead.png'),('map','diagnostics/source.png'),('ui','assembly/Scene0.png')]:
        target='assets/'+key+'-'+kind+'.png'
        checked_copy(root/path,output/target)
        files[kind]=target
    files['blend']=folder+'/场景粗模.blend'
    proof=X/'checks'/key/record.get('support','point01')
    survey=load(proof/'quality.json')
    require(survey['cloud']==cloud['cloud'] and survey['points']==cloud['points'] and
            survey['summary']['registered']==number and survey['view']['points']+survey['view']['excluded']==cloud['points'],'unrelated point preview')
    files['support']='assets/'+key+'-support.png'
    checked_copy(proof/'support.png',output/files['support'])
    files['view']=folder+('/场景检查.html' if record.get('existing') else '/粗模浏览.html')
    checked_copy(root/'assembly/Scene.blend',output/files['blend'])
    target=output/files['view']
    stored=X/'reading'/files['view']
    if record.get('existing'):
        require(stored.is_file(),'missing existing scene browser')
        checked_copy(stored,target)
    else:
        create(root/'assembly',target,folder,'../三地粗模.html#'+key,credit[6]+' · '+brief['license'])
        text=target.read_text().replace('>对照报告</a>','>返回三地粗模</a>').replace('>定位精修楼</button>','>定位建筑</button>')
        text=text.replace('精修件单独展示。','')
        text=re.sub(r'<div id="detail" hidden>.+?</div>', '<div id="detail" hidden></div>',text)
        require('建筑检查.html' not in text,'unexpected extra link')
        target.write_text(text)
    meta=json.JSONDecoder().raw_decode(target.read_text().split('const SC=',1)[1])[0]
    require(meta['scene']==qa['sha'] and meta['full']==cfg['layers']['0'] and
            meta['engineer']==cfg['layers']['1'] and meta['faces']>0, 'stale 3D page')
    rec = dict(cover=survey['view'], observations=survey['summary'], key=key, name=folder, files=files, batch=record['batch'], digest=qa['sha'], bytes=qa['size'],
               ref=cfg['ref'], residual=cfg['camera_fit']['xyz'], total=len(source['files']),
               train=model['total'], held=cfg['unused'], located=number, points=cloud['points'],
               resolution=' / '.join(k.replace('x',' × ')for k in source['resolutions']),
               area=cfg['area_m2'], fill=cfg['fill_share'], ground=cfg['source'],
               objects=cfg['visible'], pending=len(cfg['candidates']), caption=record['caption'],
               credit=credit[6], license=brief['license'], url='https://huggingface.co/datasets/'+credit[0],
               steps=cfg['step_gt1'], no_ground=cfg['no_nearby_anchor'], wheel20=cfg['wheel_gt20cm'],
               missing_contacts=cfg['missing_contacts'], cells=cfg['unclassified_active'], water=cfg['water'],
               provisional=cfg['water_provisional'], faces=meta['faces'], layers=cfg['layers'])
    if receipts is not None:
        survey, audit = receipts
        require(survey['new_water']==rec['water'] and audit['provisional']==rec['provisional'],'water totals')
        rec['review'] = water_summary(survey)
    log(key,rec['digest'],rec['objects'],rec['points'],rec['fill'])
    return rec


def build(config,name):
    require(re.fullmatch(r'[a-zA-Z0-9_-]+',name),'label')
    data=load(X/'report'/config)
    out=X/'reading_coarse'/name
    require(not out.exists(),'keep earlier previews')
    out.mkdir(parents=True)
    scenes=[prepare(key,value,out) for key,value in data.items()]
    page=(X/'report/coarse.template').read_text()
    payload=json.dumps(scenes,ensure_ascii=False,allow_nan=False).replace('<',r'\u003c')
    page=page.replace('__DATA__',payload)
    (out/'三地粗模.html').write_text(page)
    paths=['三地粗模.html']+[p for scene in scenes for p in scene['files'].values()]
    manifest={path:sha(out/path)for path in paths}
    save(out/'checks.json',dict(time=stamp(),files=manifest))
    log('offline models prepared',len(scenes),len(paths))


if __name__=='__main__':
    build(*sys.argv[1:])
