"""Internal six-scene viewing package. Run only in a complete result directory."""
from pathlib import Path
import zipfile,hashlib,os,datetime,json,xml.etree.ElementTree as ET
def sh(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):
    return json.loads(Path(p).read_text())
os.umask(0o077)
files=[]
results=load('result.json')
assert results['verified'] and not results['promoted'] and not results['independent_acceptance']
assert load('checks/cross_run.json')['all_geometry_scores_equal']
assert len(results['scenes'])==6
files.extend([Path('result.json'),Path('buildings.csv'),Path('checks/view10_scores.json')])
counts={}
for site,rec in results['scenes'].items():
    route=Path('batch')/site
    native=route/'model.blend'
    paths=[native]+[route/f for f in ['join.json','verified_rt.json','review_view.json','readlayers.json','local_edit.json']]
    v=load(route/'review_view.json')
    manifest=load(route/'rt/manifest.json')
    assert rec['sha256']==sh(native)==v['source_sha256']==manifest['blend_sha256']
    assert manifest['gap_policy']=='mark_only' and not manifest['merge_shapes']
    if rec['options']:
        assert v['same_buffers'] and v['same_first_nine'] and v['radio_unchanged']
        opt=route/'review.blend'
        assert sh(opt)==v['sha256']
        paths.append(opt)
    folder=route/'rt'
    paths.extend(folder/f for f in ['scene.xml','manifest.json','faces.npz','gaps.json','gaps.npz','lower_walls.json','load_check.json'])
    scene=ET.parse(folder/'scene.xml')
    meshes={x.attrib['value'] for x in scene.findall('.//string[@name="filename"]')}
    assert len(meshes)==rec['rt']['objects'] and meshes=={p.relative_to(folder).as_posix() for p in (folder/'meshes').glob('*.ply')}
    for f in sorted(meshes):
        assert Path(f).parent==Path('meshes') and f.endswith('.ply')
        paths.append(folder/f)
    counts[site]=[rec['tested'],len(v['selected']),len(meshes)]
    files.extend(paths)
assert all(f.is_file() and not f.is_symlink() and f.suffix in ('.blend','.csv','.json','.npz','.xml','.ply') for f in files)
assert len(files)==len(set(files))
intro="""# 六景建筑开发模型 · 仅供内部使用

本包包含六个整景的 Blender 文件、对应的电磁几何和开发复核记录。四个单栋试点、开发航片、重建环境和复跑脚本保留在实验室主机原目录。压缩包不含航片。请先完整解压，保留每个场景自己的 rt 文件夹。

## 先看模型

在 batch 下按场景打开 model.blend。01 为保守回装，02 为电磁几何。08 打开全部可选候选，09 单独查看候选内容。四个有候选的场景还有 review.blend，前九个视图与原件一致。建议在这份副本中切换至 10 查看筛选组合。全部整景只有工业区 B045 和村庄 B035 更新了默认显示，其余默认沿用原楼。10 号视图为按开发资料筛选的效果预览，不能用作独立验收。来源和各楼开关见 join.json、review_view.json 与 buildings.csv。

|目录|登记建筑|10 号视图开启候选|电磁对象|
|---|---:|---:|---:|
""" + ''.join(f'|{site}|{q[0]}|{q[1]}|{q[2]}|\n' for site,q in counts.items()) + """
## 读取电磁几何

Sionna RT 2.2.0，单位为米，Z 轴朝上。使用 rt/manifest.json 中的 offset 回到配准坐标。形状按原对象分开加载。候选补全、占位面和显示裙边已排除，缺口保留标注。材料为未标定代理值，未做信道求解。B045 继承的 16 对墙地相交仍在电磁几何中。详见同目录的 gaps.json。

在解压后的 lod22-scenes 目录内运行以下示例。

```python
import mitsuba as mi
mi.set_variant('llvm_ad_mono_polarized')
from sionna import rt
scene = rt.load_scene('batch/industrial/rt/scene.xml', merge_shapes=False)
print(len(scene.objects))
```

同一目录下可用 `sha256sum -c SHA256SUMS` 校验文件。请保留原件，用另存副本的方式编辑。
"""
by={p.as_posix():sh(p)for p in files}
by['README.md']=hashlib.sha256(intro.encode('utf-8')).hexdigest()
sign=''.join(f'{sha}  {k}\n' for k,sha in sorted(by.items()))
dest=Path('handoff')
dest.mkdir(exist_ok=True)
out=dest/'lod22-scenes.zip'
assert not out.exists()
prefix='lod22-scenes/'
with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED,compresslevel=3)as zipout:
    for f in sorted(files):
        zipout.write(f,prefix+f.as_posix(),compress_type=zipfile.ZIP_STORED if f.suffix in ('.blend','.npz')else zipfile.ZIP_DEFLATED)
    zipout.writestr(prefix+'README.md',intro)
    zipout.writestr(prefix+'SHA256SUMS',sign)
with zipfile.ZipFile(out) as z:
    assert set(z.namelist())=={prefix+k for k in by}|{prefix+'SHA256SUMS'}
    assert all(hashlib.sha256(z.read(prefix+k)).hexdigest()==v for k,v in by.items())
out.with_suffix('.zip.sha256').write_text(sh(out)+'  '+out.name+'\n')
print('PACKAGED',len(by),counts,out.stat().st_size,sh(out))
