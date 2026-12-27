"""Package matched scenes. Hash every read and extraction. Do not touch source archives."""
from core import *
import zipfile,argparse
def quick(m,info,bad):
    key=m['site']
    dates='2026-12-26'
    return f"""# {m['title']} · 两阶段场景

本包按米计。解压整个目录后使用。文件夹 {key} 对应同一个局部坐标系。

- stage1 是无缝粗模。stage2 是规整屋面装配版。{info}。两版各有 {m['object_count']:,} 个物理形状，地形、车辆、植被和小桥保持相同。
- 用 Blender 5.2 打开相应目录的 model.blend。单独改一辆车请用 02 对象工程编辑。在 03 中，青色代表直接观测，蓝色代表推断，橙色代表占位，灰色代表未知。
- 在装有 Sionna RT 2.2 的环境中进入 stage2，运行 python rt/scene_tools.py。也可在 stage2 中用 from rt import scene_tools 再执行 scene_tools.load()。默认每栋屋墙焊接。切换频率、对象消融、经纬高换算、材质拆分详见同目录 rt/README.md。
- 需要回到原建筑时打开 stage1。逐栋选择与未替换原因见 checks/buildings.json。核验解压完整性可在本目录执行 sha256sum -c SHA256SUMS。

## 适用范围

这是工程交付版，两个阶段尚未整体验收通过。{bad}分材与焊接底面在 CPU 上对特定斜射共边均出现数值漏击。建议用 GPU 复核关键路径。少数估计地面仍有视线提前截断风险。植被、桥梁和车辆尺寸包含推断。材料为工程参数，未经过外业标定。经纬高的数学换算可逆，绝对高程基准还需要实测控制点。屋面误差使用同一批建模证据，不能当作外业独立精度。

checks 下保留两阶段实体判定和地形测试结果。stage1、stage2 内的 blend_check.json 与 rt_check.json 记录对应工程复开和逐对象导入。请勿把两版同时叠加导入。仅供授权范围内研究和核查。

批次 {P.name} · {dates}
"""
def add(root,qa,site,folder,unpack):
    files={};provenance={};info={}
    for stage in ('stage1','stage2'):
        d=root/stage/site
        m=load(d/'rt/manifest.json');a=load(d/'blend_check.json');u=load(d/'rt_check.json')
        req(a['status']==u['status']=='pass' and m['export_scope']=='scene' and m['site']==site and a['stage']==u['stage']==m['stage']==int(stage[-1]),'scope')
        req(a['full']==u['mesh_id_count']==m['object_count']and a['rt_faces']==u['faces']==m['faces'],'roster')
        req(a['model_sha256']==sha(d/'model.blend')and a['manifest_sha256']==sha(d/'rt/manifest.json'),'reopened Blender file')
        for rel,v in u['file_sha256'].items():req(sha(d/'rt'/rel)==v,'RT import matches distribution')
        req((d/'rt/__init__.py').exists()and (d/'rt/README.md').exists(),'API')
        for path in sorted(d.rglob('*')):
            req(not path.is_symlink(),'no linked dependencies')
            if path.is_file():
                req(not any(p.startswith('.')or p=='__pycache__'for p in path.relative_to(d).parts),'unclean export')
                files[stage+'/'+path.relative_to(d).as_posix()]=path
        q=qa/stage/(site+'.json');rec=load(q)
        req(rec['manifest']==a['manifest_sha256'],'mesh audit mismatch')
        files['checks/'+stage+'.json']=q
        if stage=='stage1':initial=m
        else:
            req(m['terrain']==initial['terrain'],'different terrain')
            bad=rec['summary']['all']['roof']['violations']
            n=m['solid_counts'].get('building',0)
            k=len(m['building_updates'])
            info.update(total=n,updated=k,over_mm=bad,shape_count=m['object_count'])
            summary=f'主体共 {n} 栋，其中 {k} 栋已在第二阶段默认替换，{n-k} 栋保留底座' if n else '该场景没有建筑主体，两版均保留完整环境'
    for mode in ['cpu','gpu_ground']:
        q=qa/mode/(site+'.json')
        req(load(q)['manifest']==sha(root/'stage1'/site/'rt/manifest.json'),'ground audit mismatch')
        files['checks/'+mode+'.json']=q
    ledger=[r for r in load(qa/'ledger.json')if r['site']==site]
    req({r['id']for r in ledger if r['updated']}==set(m['building_updates']),'packaged ledger')
    files['checks/buildings.json']=(json.dumps(ledger,ensure_ascii=False,indent=1,allow_nan=False)+'\n').encode()
    files['README.md']=quick(m,summary,'保留底座中 '+ '、'.join(bad)+' 的部分屋面分区仍超过 1 mm 共面门限。'if bad else '').encode()
    def digest(src):
        return hashlib.sha256(src).hexdigest() if isinstance(src,bytes)else sha(src)
    for name,item in files.items():provenance[name]=digest(item)
    files['SHA256SUMS']=''.join(f'{provenance[n]}  {n}\n'for n in sorted(provenance)).encode()
    archive=folder/(site+'.zip');temporary=archive.with_suffix('.part')
    req(not archive.exists(),'use a new distribution directory')
    with zipfile.ZipFile(temporary,mode='x',compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True)as h:
        for n,v in sorted(files.items()):
            rel=site+'/'+n
            if isinstance(v,bytes):h.writestr(rel,v)
            else:h.write(v,rel,compress_type=zipfile.ZIP_STORED if n.endswith('.blend')else zipfile.ZIP_DEFLATED)
    req(not (unpack/site).exists(),'use an empty extraction path')
    with zipfile.ZipFile(temporary,'r')as h:
        req(set(h.namelist())=={site+'/'+n for n in files}and len(h.infolist())==len(files),'archive membership')
        h.extractall(unpack)
    for n,d in provenance.items():req(sha(unpack/site/n)==d,'changed after unzip '+n)
    req(digest(files['SHA256SUMS'])==sha(unpack/site/'SHA256SUMS'),'checksum list')
    temporary.replace(archive)
    info.update(sha256=sha(archive),files=len(files),bytes=archive.stat().st_size,verified=True)
    print('verified',site,info,flush=True)
    return info
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for key in ('root','qa','folder','extracted'):ap.add_argument(key,type=Path)
    ar=ap.parse_args();ar.folder.mkdir(exist_ok=False,parents=True);ar.extracted.mkdir(exist_ok=False,parents=True)
    meta={s:add(ar.root,ar.qa,s,ar.folder,ar.extracted) for s in sites}
    save(ar.folder/'packages.json',meta)
    (ar.folder/'SHA256SUMS').write_text(''.join(x['sha256']+'  '+key+'.zip\n'for key,x in meta.items())+sha(ar.folder/'packages.json')+'  packages.json\n')
