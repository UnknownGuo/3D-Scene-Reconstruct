"""One-shot read-only capture for the 2026-12-15 coarse reconstruction queue.

Run with --host labwire after the workspace's link check, or --host lab on fallback.
This command does not deploy or start jobs. Preserve all external annotations.
"""
import argparse, json, os, re, subprocess, tempfile
from pathlib import Path

path=Path(__file__).resolve().with_name("全A运行记录.md")
rows=[["train_depth","3B-03","两遍深度与法线",""],
      ["train_fuse","3B-05","七组几何融合","train_depth"],
      ["surface","3B-07","点云去重、建网与几何核验","train_fuse"],
      ["focus","3B-08","重点区域几何对照","surface"],
      ["semantic","3E-02","七类投票、屋顶复核与分栋","surface"],
      ["review","3E-04","对象包、地形与遮挡检查","semantic"],
      ["area","3C-01","按面积核对未知与缺口","review"],
      ["elev","3C-02","悬空地面复查","review"],
      ["probe","3C-03","训练照片特征核对","area"],
      ["patch","3C-04","修正候选与原票对照","elev probe"],
      ["dev","3D-02","首轮三频敏感性","review"],
      ["dev3","3D-03","多随机种子与路径复查","dev"],
      ["bodies","3E-05","楼体支撑与分栋检查","dev3"],
      ["rf2","3D-04","修正场景电磁分层","patch dev3"],
      ["devfix","3D-05","修正后三频对照","rf2"],
      ["fix3","3D-06","复算与射线路径反查","devfix"],
      ["product","3E-06","全 A 七类网格与清单","rf2 bodies"],
      ["vsem","3C-05","136 张留出图一致性","product"],
      ["vis","3C-06","可见性与投票归因","product"],
      ["sup","3C-07","未知区候选单列","vis"],
      ["class_blend","D-01","Blender 导出与重开检查","product"]]
lookup={k:n for k,_,n,_ in rows}
remote=r'''from pathlib import Path
import json,subprocess,datetime
s=Path('/home/guo/data2/colmap_dense/m3_20261215');r=Path('/home/guo/data/colmap_A_train_20261215')
jobs=["train_depth","train_fuse","surface","focus","semantic","review","area","elev","probe","patch","dev","dev3","bodies","rf2","devfix","fix3","product","vsem","vis","sup","class_blend"]
tm=set(subprocess.check_output(['tmux','list-sessions','-F','#S'],stderr=subprocess.DEVNULL,text=True).splitlines()) if subprocess.run(['tmux','has-session'],capture_output=True).returncode==0 else set()
def get(k):
 p=s/'logs'/('a_'+k+'.exit')
 v=p.read_text().strip() if p.exists() else ''
 return int(v) if v.isdigit() else ('live' if 'a_'+k in tm else 'missing')
def count(t):
 a,b=[{f.name for f in (r/'dense/stereo'/folder).glob('*.'+t+'.bin')} for folder in ('depth_maps','normal_maps')]
 return len(a&b)
raw={j:get(j) for j in jobs}
d=dict(raw=raw,t=datetime.datetime.now().astimezone().strftime('%Y-%m-%d %H:%M'),p=count('photometric'),g=count('geometric'))
if raw['product']==0:
 m=json.loads((r/'train_d11/d11t7/product/manifest.json').read_text())
 d['product']=[m['faces'],m['bodies']['accepted']]
if raw['vsem']==0:
 m=json.loads((r/'train_d11/d11t7/val_consistency/consistency.json').read_text())
 d['vsem']={z:[round(100*m['regions'][z][k]['agree_per_reference'],2) if m['regions'][z][k]['agree_per_reference']!=None else None for k in ['raw','product']] for z in ('EC','E','outside')}
if raw['fix3']==0:
 m=json.loads((r/'train_d11/d11t7/rays2.json').read_text())
 d['rf']=m['summary'].get('complete')
if raw['class_blend']==0:
 m=json.loads((r/'train_d11/d11t7/delivery/A_macro7.json').read_text())
 d["blend"]=m["sha256"][:12]
def scan_groups(folder):
 import re,hashlib
 plan=hashlib.sha256((folder/'plan.json').read_bytes()).hexdigest()
 done=sorted(folder.glob('b??.done.json'))
 if [f.name for f in done]!=[f'b{i:02d}.done.json' for i in range(len(done))]:
    raise ValueError("discontinuous group receipts")
 points=[]
 for i,f in enumerate(done):
    a=json.loads(f.read_text())
    cloud=folder/a["cloud"]
    if (a["binding"]["plan"]!=plan or a['binding']['block']!=f'b{i:02d}'
        or a['cloud'] not in a['artifacts'] or not cloud.resolve().is_relative_to(folder.resolve())):
        raise ValueError("foreign fusion receipt")
    with cloud.open("rb") as stream:
        h,sep,_=stream.read(1024).partition(b"end_header\n")
    match=re.search(rb'(?m)^element vertex (\d+)$',h)
    if (not sep or not match or int(match[1])<=0
          or cloud.stat().st_size!=len(h)+len(sep)+27*int(match[1])):
        raise ValueError("incomplete point file")
    points.append(int(match[1]))
 return points
d['point_counts']=scan_groups(r/'batches')
d['parts']=len(d['point_counts'])
d['inventory']=(r/'dense/inventory.json').is_file()
b=r/'train_d11/d11t7'
d['surface']=(b.parent/'surface.json').exists()
d['mesh']=(b/'bound/mesh_manifest.json').exists()
d['vote']=(b/'semantic/vote/A_04_mesh_attributes.npz').exists()
d['roof']=(b/'semantic/review/A_04_mesh_attributes.npz').exists()
d['notes']={}
ckpt=b/'semantic/vote/checkpoints/A/current.json'
d['voted']=int(json.loads(ckpt.read_text())['frames']) if ckpt.exists() else 0
if d['surface'] and not d['mesh']:
 d['notes']['surface']='体素筛选结束，建网与核验中'
if d['voted'] and not d['vote']:
 d['notes']['semantic']=f"投票断点 {d['voted']:,} / 1,175 张"

if d['mesh']:
 m=json.loads((b/'bound/mesh_manifest.json').read_text())['meshes']['A']
 d['notes']['surface']=f"网格 {m.get('faces',m.get('n_faces','待核'))} 面" if 'faces' in m or 'n_faces' in m else '已绑定网格与坐标'
if d['vote']:
 d['notes']['semantic']='原票已写出' + ('，屋顶证据已写出' if d['roof'] else '')
if raw['train_depth']==0 and (raw['train_fuse'] in [0,'live'] or d['parts']):
 d['notes']['train_fuse']=str(d['parts'])+' / 7 组写出'
if raw['semantic']==0:
 d['notes']['semantic']='七类投票与对象拆分已完成'
if 'product' in d:
 f,n=d['product']; d['notes']['product']=f"{f:,} 面，{n} 栋候选"
if 'rf' in d: d['notes']['fix3']='完整支撑 '+str(d['rf'])+' 条链路'
if 'vsem' in d: d['notes']['vsem']='有效区一致率 '+' → '.join(str(x)+'%' for x in d['vsem']['E'])
if 'blend' in d: d['notes']['class_blend']='文件回读与摘要核对完成'
print(json.dumps(d,ensure_ascii=False))'''

def make(d):
 s=d['raw']; state={};desc={};fail=[];run=[];waiting=[]
 for k,_,name,req in rows:
    deps=req.split()
    if s[k]==0:
        state[k]='已跑完'
    elif s[k]=='missing':
        state[k]='待核查'
        fail.append(name)
    elif s[k]!='live':
        state[k]='异常退出 '+str(s[k])
        fail.append(name)
    elif any(s[y]!=0 for y in deps):
        bad=any(state.get(y,'').startswith(('异常','待核查','受阻')) for y in deps)
        state[k]='受阻' if bad else '等待'
        waiting.append(name)
    else:
        state[k]='执行中'
        run.append(name)
    desc[k]='、'.join(lookup[n] for n in deps if s[n]!=0) if state[k] in ('等待','受阻') else '—'

 if set(s)!=set(lookup) or not (0<=d["g"]<=d["p"]<=1175 and 0<=d["parts"]<=7):
    raise ValueError("inconsistent snapshot")
 desc.update(d.get('notes',{}))
 desc['train_depth']=f"首遍 {d['p']}/1175，几何 {d['g']}/1175 对"
 done=sum(x==0 for x in s.values())
 if fail:
    top='需核查　'+fail[0]
    sub='有 '+str(len(fail))+' 项异常。受影响步骤未放行。'
 elif s['train_depth']=='live' and d['g']<1175:
    top=f"几何深度　{d['g']:,} / 1,175 对　·　{d['g']/1175:.1%}"
    sub=f"首遍 {d['p']:,} 对已写出。第二遍还需 {1175-d['g']:,} 对，随后逐张核验再分七组融合。"
 elif s['train_depth']=='live':
    top='深度与法线逐图校验'
    sub='两遍均已写出 1,175 对，等待完整性回执。'
 elif s['train_fuse']=='live':
    top=f"几何融合　{d['parts']} / 7 组已写出"
    sub='两遍均已完成。每张训练照片只归属一组，邻接视角可跨组使用。'
 elif s['surface']=='live':
    top='点云裁剪与体素去重' if not d['surface'] else ('全区几何核验' if d['mesh'] else '全区曲面建网')
    sub='七组融合已完成。重叠位置按 0.14 m 体素保留实测样本，统一建网。'
 elif s['semantic']=='live':
    top='复核屋顶与拆分对象' if d['vote'] else ('七类投票　已保存 '+format(d['voted'],',')+' / 1,175 张' if d['voted'] else '核对分割缓存与逐面投票')
    sub='全区网格已写出。'+('核心区几何对照同步进行。' if s['focus']=='live' else '')+('投票按每 50 张训练照片记录进度。' if not d['vote'] else '已写出原始投票。复核前后的标签分别留存。')
 elif done==len(rows):
    top=f'{len(rows)} 项粗模主作业已完成'
    sub='全 A 七类粗模可浏览，L3 尚未通过。黑色为未判定，白色为缺面或界外。'
 else:
    top='、'.join(run[:2]) if run else '等待前置作业'
    sub=f"本轮 {len(rows)} 项粗模作业中，{done} 项结束，{len(run)} 项推进中，{len(waiting)} 项等待。验收分项记录。"
 return top,sub,state,desc

def refresh(d,old):
 top,sub,state,desc=make(d)
 lines=old.decode().splitlines()
 if lines[0]!='# 全 A 动态':raise RuntimeError("unrecognized note")
 start=next(i for i,l in enumerate(lines) if l.startswith('|') and "作业" in l and "支线" in l)+2
 end=start
 while end<len(lines) and lines[end].startswith('|'):end+=1
 previous={re.search(r'`a_(\w+)\.log`',l)[1]:l for l in lines[start:end]}
 if not set(lookup)<=previous.keys(): raise ValueError("missing table rows")
 if any('class="ann-' in l for l in lines[2:5]+lines[start:end]):
    raise ValueError("preserve new annotations inside updated fields")
 lines[2:5]=[f"**{top}**  ",sub+'  ',f"[[全A运行记录#任务明细|任务明细]]　·　{d['t']} 上海时间"]
 lines[start:end]=[f"| {branch} | {name} | {state[k]} | {desc[k]} | `a_{k}.log` |" for k,branch,name,req in rows]
 # Bind substeps to the same snapshot, independent of translated labels.
 marker='<!-- coarse-steps '+json.dumps({k:d.get(k) for k in ('parts','point_counts','surface','mesh','voted','vote','roof')},sort_keys=True,separators=(',',':'))+' -->'
 lines=[x for x in lines if not x.startswith('<!-- coarse-steps ')]
 lines.insert(end,marker)
 note='\n'.join(lines)+'\n'
 note=note.replace('[[三维重建进度树.canvas|返回进度树]]　·　[[三维重建任务与验收#验收范围|查看 L3 验收范围]]','[进展图谱](https://3d.mingqiguo.com/)　·　[全区验收](https://3d.mingqiguo.com/#node=L3)')
 note=note.replace('本页只跟踪 12 月 15 日启动的全 A 队列。','本页只跟踪 12 月 15 日启动的全 A 粗模队列。8 项精修作业在计算前撤下，单株、车型和窗区不列入本轮。')
 note=re.sub(r'^本页为自动刷新的本轮作业快照。.*$', '本页为按回执核对的作业快照。请按页首时刻判读，正式结论见进展章节。',note,flags=re.M)
 return note

def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('--host',choices=['labwire','lab'],required=True)
 args=parser.parse_args()
 old=path.read_bytes()
 proc=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=5',args.host,'python3 -'],input=remote,text=True,stdout=subprocess.PIPE,timeout=35)
 if proc.returncode:raise SystemExit(proc.returncode)
 data=json.loads(proc.stdout)
 note=refresh(data,old)
 if path.read_bytes()!=old:raise RuntimeError('concurrent edit')
 with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
    f.write(note.encode())
 os.chmod(f.name,path.stat().st_mode & 0o777)
 os.replace(f.name,path)
 print(note[:175])
 print(' '.join(k for k,v in data.items() if v is True))

if __name__=='__main__':main()

