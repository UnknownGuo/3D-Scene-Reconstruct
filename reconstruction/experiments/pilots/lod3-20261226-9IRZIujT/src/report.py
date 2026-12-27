from pathlib import Path
from collections import Counter
import json,shutil,os
A=Path(os.environ['A']);r=A/'report';r.mkdir(exist_ok=True)
order='B049 B061 B081 B045 B001 B006 B046 B002 B084'.split()
titles={
'B049':('两套太阳能热水器','航片屋脊旁有两套横桶和斜管架。模型按各自宽度补出 20 根和 22 根集热管，管数、端口与支架属推断。屋顶轮廓沿用粗模，可在同机位看到屋檐边界偏差。','photo','detail'),
'B061':('缺角光伏与横筒','分格为 6、7、7，共 20 块，檐口一排的支点向内移动。左上设备先被识别成通风口，多视角复查又判成天窗。横向亮带所在的深度峰比宿主高出约 1 m，下面有倾斜暗面，因此采用热水器假设。可切换到多视角第 1 行核对。','roof','overview'),
'B081':('两排光伏与一套热水器','视觉模型初读为 15 × 3，按可见分缝拟合为 13 × 2。左侧热水器由残差复查补出，另一处过大的候选被拒绝。组件数和支架未逐件测量。','roof','overview'),
'B045':('重复高侧窗','沿抬高屋面的垂直面拟合高侧窗。每段窗框和分格独立可编辑。设备筛选后截断平均误差减小，30 cm 内占比仍低于粗模。建议先看高侧窗，屋面管线需要复核。','photo','detail'),
'B001':('成组屋顶机组','根据局部高度和方形轮廓生成机组箱体。风扇护网与侧面百叶属于典型结构补全。首轮曾保留的通风口未通过当前筛选。立面暗区可能包含阴影。','photo','detail'),
'B006':('从风机到门窗','多视角局部能看到带圆形风扇的方箱。偏向热水器的提示曾将其中两组误判。本版保留空调机组假设，具体用途和品牌没有核实。','photo','overview'),
'B046':('工业设备仍有退化','首轮长管段与机组造成明显退化。收紧设备筛选后仍低于粗模。两处门的有效深度证据不足，保留为低证据候选。复杂交叉管路尚未恢复连续连接。','photo','aligned'),
'B002':('宿主存在高度偏差','连排设备候选跨越约 11–19 m，三个区域的深度中位高度比粗模低约 1.2–2.6 m。没有可靠的逐台支承依据。本栋保留粗模，不能由此推断屋顶无设备。','roof','overview'),
'B084':('冻结后换楼','按上游覆盖值选入，程序冻结后从空目录启动。只生成 4 处窗。右侧疑似热水器被识别成天窗，中央候选与屋面高差连成一片，均未建出。屋顶细节漏建，窗位也需要复核。','roof','overview')}
names={'village_farm':'村庄','industrial':'工业区','b_block':'B 区','plymouth':'Plymouth'}
zh=dict(solar_thermal='太阳能热水器',pv_array='光伏阵列',window='窗',door='门',clerestory='高侧窗',hvac='机组',vent='通风口',tank='储罐',chimney='烟囱',duct='风管')
ph=dict(roof='屋面图与深度',second='多视角补查',geometric_rescan='冲突后几何推断',facade='立面条带',strip='垂面与重复分格')
state=dict(development='显示',insufficient_depth='显示 · 证据少',regression='关闭')
causes={'ambiguous route':'管线路径不明','height not resolved':'高度未解出','unsupported roof type':'类型尚未支持','unit footprint mismatch':'占地尺寸不符','proposal far from peak':'距高度峰太远','duplicate support':'重复支点','low visual confidence':'视觉不确定','no stable dark aperture on one plane':'未定位到同平面门窗','unresolved wall type':'立面类型待定','same peak resolved by multi-view rescan':'同一位置已处理','inclined skylight unresolved':'斜天窗未证实','incompatible with one collector or support discontinuity':'尺寸或支承不符','no corroborating depth peak':'缺少对应高度峰','weak duct depth':'管路深度依据弱','insufficient host area':'宿主面积不足','support intersects roof':'支架穿入屋面','no supporting surface':'缺少支承面','unreliable height':'高度不可靠','ambiguous heater in secondary views':'热水器辨别依据不足'}
def read(p):return json.loads(p.read_text())
def current(q):
    m=read(q/'metrics.json');return dict(kept=m['kept'],score=m['scores']['retained'],thermal=m['kinds'].get('solar_thermal',0))
data=[]
for bid in order:
    paths=list((A/'jobs/v3').glob('*/'+bid))
    if not paths or not (paths[0]/'delivery.json').is_file():
        if os.getenv('PREVIEW'):continue
        raise RuntimeError(bid)
    q=paths[0];site=q.parent.name;delivery=read(q/'delivery.json')
    assert delivery['modeling_only'] and not delivery['formal']
    m=read(q/'metrics.json');obs=read(q/'assembly.json')
    title,note,first,view=titles[bid]
    dest=r/bid;dest.mkdir(exist_ok=True);available=[]
    for k in ['photo.jpg','before.png','aligned.png','overlay.png','detail.png','overview.png','roof.png','walls.png','closeup.png']:
        if not (q/k).is_file():continue
        shutil.copyfile(q/k,dest/k);available.append(Path(k).stem)
    stages=[(A/'runs'/site/bid,'首轮开发'),(A/'jobs/transfer'/site/bid,'首次换楼'),(A/'jobs/e2e'/site/bid,'命令行首跑'),(A/'jobs/guard'/bid,'设备筛选'),(A/'jobs/v2'/site/bid,'第二版'),(q,'冻结版')]
    history=[dict(name=name,**current(folder))for folder,name in stages if (folder/'metrics.json').is_file()]
    parts=[]
    for o in obs['objects']:
        priors=sum(p['basis']=='prior' for p in o['parts'])
        kind=zh[o['kind']];ev=o['evidence']
        if o['kind']=='pv_array':kind+=' · %d 块'%ev['modules']
        if o['kind']=='solar_thermal':kind+=' · %d 管'%ev['tubes_inferred']
        parts.append([o['id'],kind,ph[ev['phase']],'%d / %d'%(len(o['parts'])-priors,priors),'%d / %s'%(o['primary']['views'],format(o['primary']['pixels'],',')),state[o['state']]])
    counts='、'.join(zh[k]+' × '+str(v) for k,v in m['kinds'].items())
    line=(counts+'。' if counts else '')+'本栋用到 %d 个建模机位，显示 %d 组、%s 个零件，另有 %d 组默认关闭。'%(delivery['evidence_frames'],m['kept'],format(m['parts'],','),m['all_objects']-m['kept'])
    reject='拟合前后未成组的提议共 %d 条。'%m['deferred']+'、'.join('%s %d 条'%(causes.get(k,'其他几何约束'),v) for k,v in Counter(r['reason']for r in obs['rejected']).most_common())+'。提议可能指向同一物体，不能当成漏建件数。'
    data.append(dict(id=bid,site=site,place=names[site],title=title,note=note,first=first,view=view,n=m['parts'],line=line,parts=parts,history=history,available=available,reject=reject,**current(q)))
    print(bid,m['kinds'],m['parts'],m['deferred'],str(current(q)['score'])[:115])
template=(A/'src/report.html').read_text()
page=template.replace('__ROWS__',json.dumps(data,ensure_ascii=False).replace('<',r'\u003c'))
(r/'index.html').write_text(page)
print(len(data),'buildings',sum(d['kept']for d in data),'groups',sum(d['n']for d in data),'parts')
