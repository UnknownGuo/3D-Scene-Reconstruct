from report_lib import *
from cohort import EXP,BASE,units
from assessment import ROLES,CUTS,table
from collections import Counter
import csv
P1=W/'products/phase1';A=P1/'assessment'
def readcsv(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def extract():
    rows=load(A/'rows.json');data=[]
    for r in rows:
        s,k=r['site'],r['id'];d=A/s/k;x=load(BASE/s/k/'decision.json');f=load(d/'cameras.json')
        q={n:r.get(n)for n in ['site','id','old_candidate','old10','high_group','n','registered','shape','method','trial_status','prior_reasons','prior_rejected','screen_evidence','inspect11','diagnostic12','review_block','new_p90','prior_p90','prior_low','new_low','fail01','regular','dep','parts','failure']}
        q.update(why=x['diagnostics'],former_regular=x['regular'],former_folds=x['fold_p90'],g=x['old_reasons'],old_screen=x['proxy_p90'],siteName=SITES[s])
        q['cam']={role:{m:([v['n'],v['missing']]+[v['within'+str(h)]for h in CUTS])if v else None for m,v in z.items()if m in ('frozen','main','old10','previous_fixed','proposed','review11')}for role,z in f.items()}
        if r['trial_status']=='measured':
            rec=load(W/r['evidence']/'result.json')
            aa=load(d/'regions.json')['detail'];bb=load(d/'features.json')['detail']
            q['regions']=[]
            for cap,region in [('初始',aa),('补充',bb)]:
                for name,info in region.items():
                    if cap=='补充' and name in ('all','original'):continue
                    q['regions'].append([cap,name,info['status'],info['all']['n'],info['all']['p90'],[[v['n'],v['median'],v['p90']]for v in info['folds']]])
            q['screen']=r['screen'];q['contacts']=r['new_contact'];q['causes']=rec.get('additional',[]);q['trials']={n:v['failure'] for n,v in r['attempts'].items()if v['failure']}
        data.append(q)
    return data
def cm_summary():
    p=load(A/'matched.json')['measured']
    report=[]
    for label,mode in [('上轮同轮廓试算','before'),('本轮同轮廓试算','after')]:
        m=p[mode]
        report.append([label,cm(m['median_p90_m']),m['regular'],m['whole'],m['depth'],m['original_failed'],m['original_weak']])
    return grid(['同组 83 栋','各栋 P90 中位数 · cm','网格规整','整栋三折达标','多视无退步','未过的原分区','原分区待核'],report,[1])
def main():
    rows=extract();agg=load(A/'comparisons.json');s=load(A/'summary.json');match=load(A/'matched.json')
    need(len(rows)==180 and s['status']['measured']==83 and s['inspect11']==29 and s['changed01']==s['changed02']==0,'report numbers changed')
    txt=head('固定 180 栋的屋面复核','第一阶段','')
    txt+='''<header id="top"><div class="tag">01　/　固定轮廓与楼栋编号</div><h1>屋面更规整了，哪些楼真的更准？</h1>
    <p>83 栋有成对的新旧试算。新屋面的误差中位水平下降，但能让每一折都达标的建筑变少了。29 栋可在独立的 11 号视图比较，<b>没有一栋满足本轮自动替换的全部条件。</b></p>'''
    txt+=numbers([('180','原编号全部回算'),('83','完成新屋面和三折实体评价'),('80','新屋面通过几何规整度检查'),('29','仅进入 11 号复核视图'),('0','写入 01 或 02 的新屋面')])
    txt+='</header>'+nav([('result','结果口径'),('low','高低跨 B014'),('vault','工业区拱顶'),('village','多段坡面'),('list','逐栋查阅'),('rules','判定与复跑')])
    txt+='''<section id="result"><div class="tag">对照 01　/　固定 180 栋</div><h2>大屋顶贡献了更多命中像素</h2>
    <p>复核机位共有 54,892,806 个有效深度像素，来自 178 栋。工业区 B027、B 地块 B006 没有有效复核像素，仍占清单两行。按栋等权时每栋贡献相同。按像素汇总时，大屋顶和近距离机位占更高权重。</p>
    <div class="tools"><select id="where" aria-label="场景"></select><select id="role" aria-label="机位组"><option value="review">复核机位</option><option value="primary">建模机位</option></select><select id="cut" aria-label="深度误差阈值"><option value="30">30 厘米</option><option value="50">50 厘米</option><option value="80">80 厘米</option></select></div><div id="sums"></div>
    <p class="note">上轮固定轮廓对照保留原 10 中的 33 栋同边界候选，另 18 栋涉及改边界，回到 01。表中 08 是全部候选，10 包含改边界。过关数、漏击数与符合率均使用每一栋原登记范围。所有选版机位属于开发数据。</p>
    <p class="callout">复核机位 30 厘米口径下，11 号视图比原 01 多命中 8,938,633 个像素。相对上轮固定轮廓对照，像素加权增加 0.23 个百分点，按栋等权下降 1.57 个百分点。相对包含改边界的完整 10 号视图，两项都低。01 与原来的结果相同。</p>
    <h3>把候选选择与屋面算法分开看</h3><p>在同一组 83 栋上，逐栋直接比较上轮固定轮廓试算与这次新试算。30 厘米复核符合率按像素从 86.66% 到 88.26%，按栋从 78.79% 到 80.20%。其中 60 栋提高，1 栋相同，22 栋降低。此处包含全部失败候选。</p>'''
    txt+=cm_summary()
    txt+='''<p class="note">高度误差取每栋全部留出格的绝对误差第 90 百分位，表中再取各栋中位数。54 栋改善超过 1 毫米，15 栋差异在 1 毫米内，14 栋变差超过 1 毫米。这个分组只帮助阅读。准入检查始终按原阈值逐折比较，深度符合像素少一个也会被记录。旧网格检查最终面，新网格另复核三折输出。</p>
    <p>旧分区中，未通过的数量从 210 减到 207。另以旧屋面上方的连片观测筛查可能的凸起，失败区从 138 增至 141，还有 197 个缺少分折支持。不同区可能重叠。这些观测含噪声和遮挡，不能把每个异常区直接算成一台漏建的设备。</p>
    <details><summary>为什么保留了两版规整结果</summary><p>第一版把屋面归纳为主屋面、低跨和凸块，82 栋生成新试算，村庄 B082 一折净空失败。82 栋中有 25 栋整栋 P90 恶化超过 1 毫米。随后对原邻域拟合中不带分层或多翼的 24 栋统一测试分段平面。仅用每折训练格确定切线与坡度，限制向缺测区外推。5 栋先出现装配问题，先后用保留原脚线和可变化的墙顶内接线处理。最终两次尝试都保留，前后分母分别为 82 与 83，不能直接相减。</p></details></section>'''
    txt+='''<section id="low"><div class="tag">PLYMOUTH　/　B014</div><h2>低跨找回来了，屋面凸起仍有误差</h2>
    <p>上轮模型虽然已分层，上层仍有插值鼓包。直接读取面片坐标与法向后，上层编号 10 的平面残差峰值为 1.44 米，95% 分位的法向偏差为 66.7°。低层编号 50 能通过平面检查。新模型以正交折线接入外墙，主壳与 6 个有多视支持的凸块可分别编辑，另外 2 个候选未采用。</p>'''
    txt+=sameviews('plymouth-B014','本轮主壳、低跨和凸块','蓝绿色为主屋面，浅绿为低层，橙色为推断的凸起，米色为墙面。三图使用同一登记机位。点图可在新窗口放大。')
    txt+=grid(['固定 5,086 格 · 单位 cm','整栋 P90','低层 198 格 P90','低层错分','上层错分'],[['上轮分层插值','16.17','520.99','28','20'],['仅拟合凸块','28.18','530.97','—','—'],['仅改高低跨边线','25.74','18.06','—','—'],['先找回更多低层格','15.38','9.85','5','54'],['平衡两侧误分并加入凸块','14.88','18.06','16','28']],[4])
    txt+=chart('b014-errors.png','局部俯视。紫色表示低层误作上层，橙红表示上层误作低层。计数覆盖整栋，图中放大高低交界。',cls='chart')
    txt+='''<p>平衡两侧后，低层三折 P90 分别为 10.53、19.55、19.98 厘米。整栋错分从 48 格减到 44 格，上层仍比旧版多错 8 格。两块有 137 格和 71 格的凸起观测区，P90 分别从 58.8、72.4 厘米升到 77.9、97.2 厘米。B014 留在 11 号视图，局部结构还需要更好的证据。</p></section>
    <section id="vault"><div class="tag">工业区　/　B045 与 B046</div><h2>把条状凸起与拱顶分开计分</h2>
    <p>依据同一批训练格重估拱顶、两侧檐口和采光带，再单独增添 8 个与 14 个获得多视支持的条状构件。航片能支持凸起的几何位置，具体功能、支架和材料仍未知。</p>'''
    txt+=sameviews('industrial-B045','本轮分跨曲面与推断构件')
    txt+=chart('vaults.png','各跨取三折中最差的 P90。灰蓝为上轮实体，土黄为新屋壳及采光带，绿色再加入条状构件。两端沿用原分组号，虚线是 30 厘米门槛。',cls='chart')
    txt+='''<p>B045 的第 6 跨在仅拟合屋壳和采光带时，三折 P90 为 44.21、58.61、38.30 厘米。加入条状构件后降到 21.49、22.07、22.34 厘米。外侧檐口最差一折为 22.70 厘米。B046 的九个主要分区也通过高度门槛。</p>'''
    txt+=sameviews('industrial-B046','本轮分跨曲面与推断构件')
    txt+='''<p>旧 B046 的连续代理面三折 P90 为 44.13 至 46.41 厘米，旧实体为 21.25 至 22.43 厘米。此次改用实体复核后，B045、B046 仍分别有 3 个与 5 个原附属分区超限，另有 5 个与 8 个主要面板的多视支持不足。两栋均未自动替换。</p></section>
    <section id="village"><div class="tag">跨场景复核　/　坡段与小体量</div><h2>同样一张平面，可能压掉另一段屋顶</h2>'''
    txt+=sameviews('village_farm-B031','多段平面与真实折线','村庄 B031 的整栋 P90 从 9.3 厘米降到 5.39 厘米。各折支持的面片数量有变化，原筛选也含非高度问题。保留为复核候选。')
    txt+=sameviews('plymouth-B106','按训练格估计多个平面','Plymouth B106 的 P90 从上轮约 23.3 厘米，先变为 63.8 厘米，再改善至 21.3 厘米。几何分区不代表不同楼栋或产权边界。')
    txt+=sameviews('village_farm-B041','本轮仍未通过的试算','村庄 B041 的新试算仍有面片异常，80 厘米复核符合率下降约 2.41 个百分点。仍用原楼。')
    txt+='''<p>原 10 号视图中，23 栋带邻域残差插值的楼加上分层 B014 共 24 栋，旧网格逐层核查全部发现不规整面。替代模型都通过了网格规整度检查，其中 12 栋进入 11。Plymouth B006 的旧候选在 50 与 80 厘米分别下降约 0.549 和 0.241 个百分点。新试算在 80 厘米仍下降 0.037 个百分点，保留原楼。</p></section>
    <section id="list"><div class="tag">完整清单　/　点击任一行查看同机位对照</div><h2>逐栋查阅</h2>
    <div class="tools"><input id="query" type="search" placeholder="输入 B014 或场景名" aria-label="查找建筑"><select id="site" aria-label="选择建筑场景"></select><select id="filter" aria-label="状态筛选"><option value="all">全部状态</option><option value="new">83 栋新试算</option><option value="11">29 栋复核</option><option value="bad">规整度失败</option><option value="lost">相对旧试算 P90 退步超 1 毫米</option><option value="none">108 栋无旧候选</option><option value="high">38 栋重点保护</option><option value="missing">缺复核像素</option></select><button id="clear">重置</button><span class="note" id="count" aria-live="polite"></span></div>
    <div id="listing" class="scroll boxlist"></div><div id="detail" class="paper"></div>
    <p>原来没有候选的 108 栋中，32 栋完成新屋面试算。各栋 30 厘米复核符合率均高于对应的旧固定试算，只有 Plymouth B017 进入 11。下表按冻结版 30 厘米符合率分组，问题可同时出现。</p>'''
    txt+=grid(['原无候选组','栋数','仅补充分格','边界被截','覆盖偏低','留折或局部异常','深度退步或缺证'],[['低于 50%',40,20,15,9,38,25],['50% 至不足 90%',43,18,10,3,31,40],['至少 90%',23,3,1,0,10,21],['缺少复核像素',2,2,1,2,2,2]])
    txt+='''<p class="note">全部 180 栋中，90 栋没有得到足够证据支持新的改动，B 地块另有 7 栋沿用多层板式模型并完成旧版回归。这 97 栋不会被记作新屋面通过。38 栋高分楼中，23 栋原无候选，15 栋原有候选。</p></section>
    <section id="rules"><div class="tag">方法和证据</div><h2>准入与复跑</h2>
    <ol><li>每一折重新拟合并写出实体网格。从保存后的顶点和面索引再次投射高度。连续代理面仅用于对照。</li><li>冻结的 682,175 格逐格配对。既看原登记范围，也看含低层的全部格。三折分别要求中位数 ≤12.5 厘米且 P90 ≤30 厘米。115 栋有原登记，65 栋补充分格单报。</li><li>检查墙脚、净空、覆盖、可用增益、坡度、分区稳定性、自交、邻接和组合装配。第一阶段不改建筑归属。误封通道留给第二阶段单独验证。</li>
    <li>建模和复核两组机位在 30、50、80 厘米均不得比冻结版及原 01 少一个符合像素。固定原射线，未击中模型计为失败。11 仅用于复核通过整栋误差、几何和增益等基本检查的试算。12 单列其他实验构件，含失败项。</li>
    <li>旧筛选仅因连续面高度代理拒绝时，才允许在其他项目全部通过后自动写入开发 01。保留原判定。新 02 独立选择，本轮未替换任何电磁对象。</li>
    <li>逐层读取真实坐标与法向，按相连面和可编辑构件复核。平面残差峰值与均方根上限为 3 和 1.2 厘米，规则曲面为 5.5 和 2.5 厘米。法向偏差的 95% 分位上限分别为 4° 和 9°。检查局部尖峰与过度切碎。近竖直窄条另用三维正交平面距离。以上是本轮工程试值。</li>
    <li>先锁定旧观测分区，再计入分错区的样本。每区试用 30 格、每折至少 5 格且占据至少 2 个平方米格。以 20、30、45 格对照，原 985 个局部分区中分别有 781、763、712 个具备分折支持。30 格时另有 17 个数量够但分布太集中。关键小构件缺证就待核。补充凸起区取自旧格与旧拟合，在初次试算后增设，仅用于复核。</li></ol>
    <h3>实际检查与限制</h3>
    <p>清洁目录复跑四个试点和六个场景。177 项绑定输入一致，180 份采样、180 份留折结果、180 份网格及 58 份邻域留折结果逐文件校验一致。水库没有建筑，另做整景回归。六个 Blender 文件重开并做局部编辑与恢复检查。01 的 180 个共用屋顶已独立复制，02 的 1,464 个原对象保持不变。</p>
    <p>工业区 B045、B046，Plymouth B014、B090，村庄 B045 共 32 个对象在隔离副本导出并用 Sionna RT 读回，坐标、三角面索引与代理材料名一致。材料和 10 厘米厚度为接口占位值，未设收发机，未做信道求解。</p>
    <p class="note">主要任务耗时包括原基线复跑约 18 分 49 秒、第一轮规整约 7 分 30 秒、分段平面约 1 分 35 秒。部分任务并行，不直接相加。人工参与包括选定开发对照、根据失败调整拟合策略、检查示例图。未逐栋手改顶点。所有分数仅反映开发集，尚未独立验收。</p>
    <details><summary>实验室主机上的文件与恢复方法</summary><p><code>'''+str(W)+'''</code></p><p>只读快照在 <code>checkpoints/01_roofs</code>。完整对比表在 <code>products/phase1/assessment</code>。场景在 <code>products/phase1/scenes/场景名/development.blend</code>。旧判定与九个对照样本在 <code>experiments/current_check</code>。完整清单可从快照独立复原。</p><pre>bash bin/reproduce1.sh scores
bash bin/reproduce1.sh full</pre><p class="note">第一条用存档试算重新评分，第二条从上轮冻结输入开始。两者都在新目录运行。完整复跑依赖原数据和运行环境。</p></details></section>'''
    anchors=[]
    for row in readcsv(BASE/'anchors9.csv'):
        q=next(x for x in rows if x['site']==row['site'] and x['id']==row['id'])
        a=q['cam']['review']
        delta=lambda name,h:('—'if not a.get(name)else '%+.3f'%(100*(a[name][h]-a['frozen'][h])/a['frozen'][0]))
        anchors.append([q['siteName']+' '+q['id'],' / '.join(map(cm,q['former_folds'])),'通过'if q['former_regular']else'未过',
           delta('old10',2),' / '.join('%+.3f'%float(row['review'+str(h)+'_frozen'])for h in [30,50,80]),
           cm(q['new_p90']),'复核'if q['inspect11']else '保留'])
    block='<details><summary>九栋对照样本的重新判定</summary>'+grid(['样本','旧实体三折 P90 · cm','旧面规整','10 比冻结 · 30','旧试算比冻结 · 30 / 50 / 80','新 P90 · cm','11'],anchors)+'<p class="note">深度差以百分点计。原 10 未启用某个候选时，10 和旧试算会有不同的表现。原 8 栋仅报旧筛选的同边界试算和分层 B014 用于内部对账。无新拟合的格子记为横线。</p></details>'
    txt=txt.replace('<h3>把候选选择',block+'<h3>把候选选择').replace('15 栋原有候选。','15 栋原有候选。11 相对冻结版和原 01 没有下降，但若对照原 10，葡萄园 B002、Plymouth B035 和 B133、村庄 B044、B047 和 B060 这 6 栋的 30 厘米复核符合率较低，原 10 单独保留。')
    txt+='<script>const buildings='+js(rows)+', summaryRows='+js(agg)+', sites='+js(SITES)+';\n'+(W/'src/reader1.js').read_text()+'</script>'
    (DOC/'roofs.html').write_text(txt+footer('固定清单 180 栋　/　所有改动均为私有副本'))
if __name__=='__main__':main()
