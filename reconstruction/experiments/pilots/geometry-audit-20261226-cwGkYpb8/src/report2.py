from report_lib import *
from topology_base import P2,ROLES,CUTS,need,Counter
from assembly2 import locked
from time import monotonic
OUT=P2/'assessment'
labels={'extent_fixed':'重划边界','extent_linked':'重划并启用屋面','recession_fixed':'局部收边','recession_linked':'收边并启用屋面','blocked':'未过深度或结构检查','extent instability':'轮廓改动过大或过小','incomplete envelope':'轮廓或覆盖不足','camera extent disagreement':'机位对边界判断不一致','no constructible proposal':'没有能闭合的替代体','neighbour_guard':'邻楼受损，整组回退','multishell needs larger support':'多跨主体另需评估','overhang or road guard mismatch':'道路或檐口冲突','known opening guard':'保留已知通道','hole in separately inferred perimeter':'保留内部空洞'}
def items():
    out=[]
    for q in load(OUT/'rows.json'):
        s,k=q['site'],q['id'];t=q.copy()
        for name in ['prior_outline','outline','source']:t.pop(name,None)
        t.update(place=SITES[s],result=labels[q['decision']])
        if q['applied']:
            d=load(OUT/s/(k+'.json'))['cameras']
            t['control']=d['review']['shadow_fixed']['pct30']
            t['miss']=d['review']['review13']['missing']-d['review']['review11']['missing']
        out.append(t)
    return out
def main():
    a=load(P2/'verified.json');need(locked(P2)==a['locked'],'stale text')
    rows=items();totals=load(OUT/'comparisons.json');ref=load(OUT/'external/results.json')
    p=[r for r in rows if r['applied']];check=a['review_transitions'];n_ref=load(OUT/'external/reference.json')
    need(len(p)==7 and a['branch']==dict(fixed=3,linked=4) and check['new_misses']==37368 and check['returned']==1969 and n_ref['features']==2914016,'redraft interpretation')
    txt=head('边界、邻楼与漏建复核','第二阶段','')
    txt+='''<header id="top"><div class="tag">02　/　纠错副本与建筑清单</div><h1>7 栋调整了边界，新增栋数仍为零</h1>
    <p>原 180 个编号各计一次。3 栋只改边界，4 栋同时启用已有屋面。相对第一阶段，复核机位的 30 厘米符合率按像素提高 <strong>0.32 个百分点</strong>，按栋等权提高 <strong>0.37 个百分点</strong>。新视图也增加了漏击，未写入默认层。</p>'''
    txt+=numbers([('7 / 180','13 号复核视图调整了边界'),('38 / 38','高分保护对象各档无净退步'),('0 / 4','能确认为独立建筑的疑似漏栋'),('+35,399','复核机位漏击净增'),('0','自动替换 01 或 02')])
    txt+='</header>'+nav([('change','收益归因'),('rays','漏击去向'),('guard','保护与开口'),('reference','外部对账'),('list','逐栋清单'),('verify','复核记录')])
    txt+='''<section id="change"><div class="tag">保持原编号、机位和分母</div><h2>按边界修正和屋面联动分开看</h2>
    <p>独立副本从 11 号视图出发。保留 01、02 和第一阶段全部视图。建模与复核照片都参加过上游重建，下面记录开发结果。两栋缺复核像素的建筑仍在原清单里。</p>'''
    comp=[]
    for name,key in [('原默认层 01','main'),('上轮含边界改动的 10','old10'),('第一阶段 11','review11'),('只启用 3 栋纯边界调整','only_fixed'),('只启用 4 栋联动调整','only_linked'),('7 栋都调整边界，保留原屋面¹','shadow_fixed'),('第二阶段 13','review13')]:
        group=[u for u in totals if u['site']=='all'and u['role']=='review'and u['mode']==key]
        v=group[0];comp.append([name,pct(v['weighted_pct']),pct(v['equal_pct']),pct(group[1]['weighted_pct']),pct(group[2]['weighted_pct']),f"{v['missed']:,}"])
    txt+=grid(['开发视图','30 厘米 · 像素','30 厘米 · 按栋','50 厘米 · 像素','80 厘米 · 像素','漏击'],comp,[2,6])
    txt+='''<p class="note">¹ 保持原高度函数，在新轮廓范围内延伸或截断。该对照包含未通过的单项试算，仅用于拆分贡献。每列使用全部 54,892,806 个有效复核像素或 178 栋有效建筑。相对上一轮完整的 10 号视图，本轮 13 的两项 30 厘米得分仍较低。</p>'''
    txt+=chart('p2-outlines.png','7 个调整对象的轮廓变化。绿色为增加，橙色为收回，蓝线为最终边界。标题里的增量是单栋复核机位 30 厘米符合率的百分点变化。各小图独立缩放。','','chart')
    txt+='''<h3>Plymouth B070 的主要改善来自启用屋面</h3><p>单改边界时符合率下降 1.64 个百分点。叠加原先拟合的屋面后，比第一阶段提高 54.64 个百分点，净增 100,504 个命中像素，约占这次 7 栋净增的 58%。没有重训或用外部轮廓拟合。</p><div class="quad">'''
    txt+=chart('plymouth-B070-rgb.jpg','建模资料中的登记原图')+chart('p2-plymouth-B070-11.png','第一阶段　40.34%')+chart('p2-plymouth-B070-fixed.png','只改边界　38.70%')+chart('p2-plymouth-B070-13.png','同时启用屋面　94.98%')+'</div>'
    txt+=grid(['对象','采用方式','第一阶段','边界对照','第二阶段','30 厘米净增像素','漏击净变化'],[[z['place']+' '+z['id'],z['result'],pct(100*z['review_before30']/z['review_n']),pct(z['control']),pct(100*z['review_after30']/z['review_n']),f"{z['review_gain30']:+,}",f"{z['miss']:+,}"] for z in p])
    txt+='''</section><section id="rays"><div class="tag">损失检查</div><h2>整体命中增加，5,418 个原本合格的像素变成漏击</h2>
    <p>七栋复核机位有 192,474 个像素新进入 30 厘米范围，18,068 个退出，净增 174,406 个。另从射线是否碰到模型看，37,368 个从命中变成漏击，1,969 个从漏击恢复。前后分母一致，所有漏击都算失败。</p>
    <div class="triptych">'''
    txt+=chart('plymouth-B020-rgb.jpg','Plymouth B020　登记影像')+chart('p2-plymouth-B020-11.png','收边前　78.09%')+chart('p2-plymouth-B020-13.png','收回 87.60 平方米后　79.13%')+'</div>'
    txt+='''<p>这栋最初采用完整新轮廓时挡住 B089 的部分视线。第二次仅收回有多个机位穿透证据的区域，邻楼各档无净退步。然而 B020 自身仍新增 26,655 个漏击，26,236 个反投影点落在新轮廓之外。其中有 2,985 个原来误差在 30 厘米内，仍需核对檐口和低附属结构。</p>'''
    tr=[v for s in ['plymouth','village_farm']for v in load(OUT/s/'transitions.json')['rows']if v['role']=='review']
    txt+=grid(['对象','新增漏击','恢复命中','新增中原 ≤30 厘米','原 30 至 80 厘米','原 >80 厘米','投影在新范围外'],[[SITES[v['site']]+' '+v['id']]+[f'{x:,}'for x in [v['new_misses'],v['returned'],v['from_30'],v['from_80']-v['from_30'],v['from_outside80'],v['detail']['outside']]]for v in tr])
    txt+='''<p class="note">前三组原误差互斥。最后一列按反投影位置另算，会与前三组重叠。新轮廓外的点可能来自地面、树冠、邻楼或真实附属结构，现有深度不能给每个点定性。</p></section>
    <section id="guard"><div class="tag">邻域与身份复核</div><h2>保护高分楼，也检查周围的视线</h2>
    <p>首轮 87 栋进入轮廓建模试算，8 栋通过单栋检查。4 个方案改变邻楼前景深度，分别涉及村庄 B089 和 Plymouth B020、B088、B145。保守收边另试 38 栋，4 栋单栋通过，其中 3 栋补入，1 栋已有可用方案。联合装配后重算 52 栋目标、邻楼和保护对象的机位。</p>'''
    txt+=grid(['保护组','栋数','本次改动','拆分或合并','任一组任一档净退步'],[['原无候选','23','0','0','0'],['原有候选','15','1 · 村庄 B056','0','0']])
    txt+='''<p>保护以每栋、每组机位、每档命中数为准。23 栋原无候选全部保留。B056 的复核 30 厘米符合率从 94.12% 到 95.72%，新漏击 175 个，恢复 173 个。该栋仍需检查局部损失。保护结论限于本轮与 11 的比较，第一阶段与旧 10 的差异仍保留。</p>
    <p>扫描每栋内部和 99 对近邻。18 对保留原分隔，9 对疑似共墙仅登记屋段关系，11 对保留为待核组，另 61 对证据不足。未找到可同时证明内部有持续低位回波、上方可透过、两侧有独立屋面的间隙，也未找到足以并栋的连续立面。未执行真实拆并。共墙关系每对只记一次，历史闭合壳保留。</p>
    <h3>村庄 B060 的三柱门廊</h3><p>按 180 栋各自的主轴检查临街侧和悬挑处。202 个立面方向进入照片检索，3 处出现重复竖向信号。B053 和 Plymouth B131 的轮廓与开口几何不相容。B060 形成闭合外壳和 3 根独立立柱。</p><div class="quad">'''
    prefix='p2-village_farm-B060-'
    txt+=chart(prefix+'rgb.jpg','建模机位 30　临街裁片')+chart(prefix+'11.png','11 号原楼')+chart(prefix+'closed.png','联动轮廓，底层封闭')+chart(prefix+'14.png','14 号试算，柱体独立可编辑')+'</div>'
    txt+='''<p class="callout">只有一个清楚机位支持柱列。756 个开口采样中，668 个缺少两视有效深度，0 个同时满足双视穿透。内退约 1.47 米、净高约 3.48 米为推断。与同轮廓封闭方案相比，开口在复核的三档分别少命中 4、83、180 个像素。保留诊断方案，13 继续使用原楼。</p>
    <h3>四个疑似漏建对象</h3><div class="triptych">'''
    txt+=chart('p2-plymouth-B113-rgb.jpg','Plymouth B113　俯视原图')+chart('p2-plymouth-B113-side2.jpg','侧视原图，门洞可见')+chart('p2-plymouth-B113-14.png','14 号附属体试算，归属未知')+'</div>'
    txt+=grid(['对象','初始屋面双视支持','初始三折 P90','支撑侧面','原道路格重叠','重划后屋檐覆路 m²'],[[SITES[s]+' '+k,pct(v*100),f'{err:.2f} 厘米',n,road,f'{cover:.3f}']for s,k,v,err,n,road,cover in [('plymouth','B113',.98841699,4.15156,2,2,.31773),('plymouth','B118',1,5.9297,2,3,.35923),('plymouth','B124',1,5.32893,1,6,.04209),('village_farm','B064',.97941176,6.44496,1,0,0)]])
    txt+='''<p>以上为原疑似对象自身采样，未登记为 180 栋的高度验证。四个重划试算的墙脚都避开了道路。B113 有两面竖直证据，屋檐投影仍覆盖约 0.318 平方米的直接观测道路，三折另有 8 个采样未命中。现有证据支持存在屋面，尚不能决定是否独立成栋。</p></section>
    <section id="reference"><div class="tag">锁定模型后才评估</div><h2>外部清单没有显示查全率提升</h2>
    <p>市政接口未能取得数据，使用 <a href="https://github.com/Microsoft/USBuildingFootprints" target="_blank" rel="noreferrer">Microsoft US Building Footprints</a> 的 Minnesota 第 2 版作外部参照。来源影像为 2020 年 5 至 7 月。该数据为自动提取的平面轮廓，分栋口径、年代和覆盖范围均会影响结论。图中轮廓依据 ODbL 署名使用，未参与建模或调参。</p>'''
    txt+=chart('p2-map.png','左图的虚线矩形为 5 米内缩边界。蓝线是配到的模型，紫线是未配到的模型。右图用同一内区清单测试 IoU 阈值和四个固定平移，平移只作敏感性检查。','','chart')
    ext=[u for u in ref['variants']if not(u['x']or u['y'])and u['threshold']==.50]
    txt+=grid(['范围与版本','外部对象','模型对象','配对','查全率','查准率','外部未配对','模型未配对'],[[('内区'if v['scope']=='interior'else '含边缘')+' · '+{'before11':'11','after13':'13','hypothetical':'13 加三个待核体'}[v['mode']],v['reference'],v['predictions'],v['paired'],pct(100*v['recall']),pct(100*v['precision']),v['reference']-v['paired'],v['predictions']-v['paired']]for v in ext],[2])
    nominal=ext[2]
    txt+='''<p>主口径为完整落在内区、IoU ≥ 0.50。先最大化一对一配对数，再最大化配对总 IoU。两版均有 25 个外部对象、67 个模型对象未配对，新增配对 0，丢失配对 0。三个疑似对象全加入也未增加配对。其他场景共 93 栋没有可用的独立清单。</p>
    <p>沿用原 GPS 投影和坐标偏移，未估计校正平移。原有 332 个未参与尺度拟合的定位点，水平残差 P90 为 4.14 米。仅平移 2 米就会让内区配对数在 10 至 15 之间变化。<b>未配对项是疑似漏建和误建的清单，无法直接认定为 25 栋漏建或 67 栋误建。</b></p>'''
    txt+='<details><summary>查看内区未配对编号与匹配结果</summary><h4>模型未配对</h4><p>'+'、'.join(nominal['unmatched_hypotheses'])+'</p><h4>外部未配对 · 按原 GeoJSON 行号</h4><p>'+'、'.join(nominal['unmatched_reference'])+'</p>'+grid(['外部编号','模型编号','IoU'],[[a,b,f'{c:.3f}']for a,b,c in nominal['pairs']])+'</details></section>'
    txt+='''<section id="list"><div class="tag">180 个原编号各一行</div><h2>逐栋查阅</h2><p>筛选保护对象、退回方案或本次调整。点击楼号查看登记影像和同机位几何。百分比为 30 厘米符合率，增量单位为百分点。</p>
    <div class="tools"><select id="sub" aria-label="状态"><option value="all">所有状态</option><option value="change">进入 13 的 7 栋</option><option value="with">保护组 · 有候选</option><option value="without">保护组 · 无候选</option><option value="neighbour">首轮影响邻楼</option><option value="missing">缺复核像素</option></select><select id="role" aria-label="机位"><option value="review">复核机位</option><option value="primary">建模机位</option></select><input id="query" aria-label="楼号或场景" placeholder="楼号或场景" size="15"><button id="clear">重置</button><span id="num" class="note"></span></div>
    <div id="listing" class="boxlist scroll"></div><div class="paper" id="detail"></div>
    </section><section id="verify"><div class="tag">复核与回退</div><h2>原模型保留，纠错只在副本中生效</h2>
    <p>六景均在新进程重开。1,864 个原对象、上一阶段 348 份几何数组和原可见集合通过一致性校验。另核对 81 份新数组，264 次局部编辑和复原，1,464 个 02 对象保持原样。切回 11 可撤回本轮全部改动。14 只显示门廊和四个归属未明体块。</p>
    <p>本轮在开发集调试边界与开口规则。人工检查了失败案例和原图，未手工绘制楼栋、指定归属或用外部清单调整坐标。拆并操作的正例只通过了构造测试。没有重新运行信道或发布场景。</p>
    <details><summary>复跑位置和计算成本</summary><p>实验室主机只读检查点</p><pre>pipeline/pilots/geometry-audit-20261226-cwGkYpb8/checkpoints/02_topology
bash bin/reproduce2.sh scores
bash bin/reproduce2.sh full</pre><p>14 项主要任务的独立计时相加约 633 秒，部分同时运行，单项最大常驻内存约 2.94 GiB。未含下载、首次中断和交互排错。对比表、外部配对、未配对清单、逐帧射线变化和恢复说明分别保存在快照的 products/phase2/assessment 与 meta/phase2.md。</p></details><p><a href="roofs.html">回看第一阶段的逐栋屋面结果</a></p></section>'''
    txt+='<script>const rows='+js(rows)+'</script><script>'+ (W/'src/reader2.js').read_text()+'</script>'+footer('第二阶段 · 仅用于内部复核')
    (DOC/'topology.html').write_text(txt)
if __name__=='__main__':main()
