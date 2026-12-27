from layout import *
from plotpoints import raychart
def entry(r,o,q):
    n0,n1,n2=rates(r);w=r['unweighted']['review']
    tabs=''.join(f"""<button aria-pressed="{'true' if k=='hall' else 'false'}" data-pilot="{k}">{v['id']} {v['name']}</button>"""for k,v in q.items())
    panels=''.join(panel(v,k=='hall')for k,v in q.items())
    opts=''.join(f'<option value="{s}">{t}</option>'for s,t in SITE.items())
    actions=''.join(f'<button data-open="{k}">{z}</button>' for k,z in [('industrial-B045','B045 厂房'),('industrial-B046','相邻厂房 B046'),('plymouth-B095','交叠屋面 B095'),('plymouth-B014','高低跨 B014'),('village_farm-B043','转折低点 B043'),('b_block-B006','B 区无复核像素')])
    fix=r['cases_by_method'];rt=r['rt']
    choice=r['review10'];combined=choice['review']['mixed']
    zone=r['band_overview']['b_block']
    labels=['冻结版','01 默认','08 全开']
    step=next(t for t in r['steps'] if t['site']=='plymouth' and t['id']=='B014')
    fp=next(v for v in o if v['site']==step['site'] and v['code']==step['id'])
    terrace=''.join(photo('assets/cases/plymouth-B014-'+x+'.jpg',show)for x,show in [('rgb','B014 · 开发实景'),('frozen','冻结版 · 仍为默认'),('enabled','08 及 10 · 高低跨候选')])
    photos=''.join(photo('assets/cases/plymouth-B095-'+x+'.jpg',show) for x,show in [('rgb','开发航片'),('frozen','原楼 · 01 仍保留'),('enabled','08 · 交叠屋面')])
    affected='、'.join(i['id']for i in r['seams']) or '未采用'
    repaired=f"""<b>共边与墙底</b>　Plymouth 的 {affected} 用内向取整修复近乎重合的分区边，并按相邻地面重建候选墙底。最大平面位移 {max([i['shift'] for i in r['seams']]or[0]):.3f} 毫米。该量只反映数值改动。原墙脚缺口、地面来源和旧相交记录继续保留。"""
    facts=[('首轮屋面','按坡向和高差试算多跨拱顶、双坡、四坡、单坡、平台和高低退台。保留输入每个楼号，同一楼号在不同场景独立编号。'),('空间验证',f"每 0.25 米平面格取中位代表点，保留下层难点。按米制坐标划分三折，用另外两折建面，再查留出格。{r['registered']} 栋沿用登记分格，另 {r['buildings']-r['registered']} 栋用相同尺度补充分格，仅作诊断。"),('候选准入','主层要求原筛选通过，三折中位数不超过 12.5 厘米且 P90 不超过 30 厘米。再核对采样、屋形、深度、街道、墙脚和邻接条件。旧筛选未过的试验可以留在候选层，不能据此更新默认层。'),('同机位复核','在冻结轮廓内筛选回投点高于基底 1.65 米的有效深度像素，以目标楼第一交点比较相机轴向深度。漏击保留在分母。试点比较核心墙体和屋面，整景比较实际可见墙体和屋面。按楼、机位计数，相邻像素相关。'),('证据边界','只使用已登记的建模输入。复核机位参与过上游稠密重建和开发选版，记录的比例不能作为独立泛化精度。每次改动都留有输入校验值、逐折报告、相机索引与来源。未用备用照或封存照。'),('来源与使用','observed 为原始观测，inferred 为有依据的推断，placeholder 为浏览占位，unknown 表示缺少证据。拟合出的新面均为 inferred。候选关闭后，未支持的区域仍能在覆盖图和逐栋记录中查到。')]
    intro=''.join('<li><b>'+k+'</b>　'+t+'</li>' for k,t in facts)
    html=f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <meta name="referrer" content="no-referrer"><title>建筑屋面开发复核 · 六景与四栋试点</title><style>{(BASE/'base.css').read_text()}</style></head>
    <body><nav class="headbar"><div class="shell"><a class="brand" href="#start">建筑精修 <span>　LoD2 – 2.2</span></a>
    <a href="#scope">六景结果</a><a href="#pilots">四栋试点</a><a href="#gallery">逐栋查验</a><a href="#methods">方法</a><a class="pdf" href="建筑精修简报.pdf">简报 PDF</a></div></nav>
    <main class="shell main" id="start">
    <section class="card hero"><div class="top"><div><div class="kicker">建筑试点　 /　2026.12.26　 /　内部开发复核</div>
    <h1>从一座多跨厂房到<br>六个场景的屋面复核</h1>
    <p class="lead">B045 恢复七跨拱顶。通过四栋试点后，程序为 {r['buildings']} 栋建筑逐一建面。按现有检查，<b>默认层更新 {r['main']} 栋，另 {r['options_only']} 栋仅提供候选</b>。其余 {r['preserved']} 栋保留旧楼。</p>
    <p class="note">开发副本 · 无人工骨架或逐楼标记 · 生产不调用大模型 Agent · 未启封独立验收照片</p></div>{photo('assets/hall-overview-main.png','工业区 B045 · 01 固定边界试点，端部高窗补全已关闭',lazy=False)}</div>
    <div class="grid four statbar"><div><label>首轮 P90 下降</label><strong>{r['reduced_first_oof_against_frozen']} / {r['buildings']}</strong><small>相对冻结文件</small></div><div><label>冻结版</label><strong>{pct(n0)}</strong><small>复核深度差 ≤ 30 厘米</small></div>
    <div><label>01 默认层</label><strong class="teal">{pct(n1)}</strong><small>工业 B045、村庄 B035</small></div><div><label>08 候选全部开启</label><strong class="warn">{pct(n2)}</strong><small>{r['options']} 栋可选，含已更新的两栋</small></div></div>
    <p class="note gap">以上深度符合率按像素样本加权。复核机位也参与了上游重建与开发选版。相邻结构补全保存在独立候选层，未进入默认或电磁场景。</p>
    </section>
    <section class="card" id="scope">{title('01','六景中哪些楼发生了变化')}
    <p>三组公开航拍与三组自采场景共有 {r['objects']} 条结构记录。四个疑似对象保持待核，村庄 B099 保留为敞棚。水库没有登记建筑，用于核对空场景不会补出楼房。</p>
    {site_table(r)}
    {note('可选列包含 01 已更新且另有候选的楼。仅保留指没有可用候选的建筑。10 开启只计在新视图中可见的候选，最后四列使用同一批复核像素，深度差阈值 30 厘米。水库无分母。')}
    <h3 class="topgap">面积大的楼会放大像素加权收益</h3>{scoretable(r)}
    <p class="note">¹ 增量为相对冻结版的百分点。改善和退步均按栋统计，共 {w['n']} 栋有复核像素。共 {r['display']['all']['rays']:,} 个目标像素样本。工业区 B027 和 B 区 B006 没有可用复核像素，留在原始清单中。</p>
    <div class="callout"><strong>按栋等权复算</strong>在 30 厘米口径下，{'，'.join(labels[i]+'为 '+metric(w['rates'][k][0])for i,k in enumerate(['old','main','on']))}。在 50 和 80 厘米口径下，开启候选后分别有 {w['drop']['on'][1]} 栋和 {w['drop']['on'][2]} 栋低于冻结版。<button class="cellbtn" id="show-tail">筛选退步楼栋</button></div>
    <div class="plate gap">
    <div><h3>先看 10 号视图，再查其余候选</h3>
    <p class="gap">四个有候选的整景均有 <code>review.blend</code>。切到 10 后，{choice['selected']} 栋显示候选，其余显示 01。原有 01 至 09 的对象、网格和材质不变。组合后重新检查过邻楼接触。<button class="cellbtn" id="only10">查看开启的 {choice['selected']} 栋</button>　<button class="cellbtn" id="no10">查看暂不启用的 {choice['withheld']} 栋</button></p>
    <p>按栋分别汇总建模与复核机位。三个阈值下，候选均不低于冻结版和 01 才可开启。30 厘米口径下按像素加权为 <b>{pct(combined['rates'][0])}</b>，按栋等权为 <b>{pct(combined['equal'][0])}</b>。</p></div>
    <div class="box"><b>这个组合用到了开发数据</b><p class="gap">单用建模机位会初选 {choice['primary_only']} 栋。在复核机位上，Plymouth B146 仍有 80 厘米口径退步。加入复核机位后，10 保留这栋的默认楼。这个筛选不能当作独立验收，也不能保证每个视角都改善。</p>
    <p>村庄 B035 的扩边候选会漏掉部分原本符合的像素，10 继续用固定轮廓双坡。查验卡列出损失像素中漏击和落到屋盖、墙面的数量。<button class="cellbtn" data-open="village_farm-B035">看 B035</button></p></div>
    </div>
    </section>
    <section class="card" id="pilots">{title('02','四栋试点的可观测屋形')}
    {pilot_summary(q,r)}
    <p class="note">P90 对比同一批空间采样格。后三个百分比为试点固定相机下 30 厘米深度符合率。试点副本中 01 供比较固定边界方案。整景回装另设检查，塔楼和住宅默认仍为旧楼。</p>
    <div class="tabs">{tabs}</div>{panels}</section>
    <section class="card" id="iterate">{title('03','扩展后查出的三类问题')}
    <div class="plate"><div><h3>交叠屋面曾被拟合成一整座双坡顶</h3><p class="gap">六栋长住宅各有多组坡向。程序按相邻坡面估计交线，区分连续屋脊和实际高差，抑制逐格插值造成的凹凸。下表把初次邻域插值与规整后候选放在相同的 {sum(v['n']for v in r['regular']):,} 个采样格上复核。两版均未写入默认层。</p></div>
    <div class="box"><strong>候选构成</strong><p class="gap">高窗补全 {fix.get('modules',0)} 栋，边界备选 {fix.get('boundary',0)} 栋，原边界屋形 {fix.get('same_boundary',0)} 栋，邻域拟合 {fix.get('adjacent',0)} 栋。触发邻域二次试算的共 {r['secondary']} 栋，失败结果也保留。</p></div></div>
    <div class="grid three proof gap">{photos}</div>{note('Plymouth B095 · 相同相机与裁切范围。蓝绿为旧屋面，橙色为层 08 候选，白底图只画目标楼。')}
    {long_table(r)}{note('三角面仅计屋面剖分，复核符合率按 30 厘米统计。两列均为同一建筑的相同像素。')}
    <div class="grid two gap"><div class="box">{repaired}</div><div class="box"><b>转折与退墙</b>　村庄 B043 的最低点在坡面分段线和外沿的交点。补入交点后，三折都能建成网格，首轮仍保留超限记录。B069、B083 使用局部倾斜接缝，保留原墙脚与屋檐限制。</div></div>
    <h3 class="topgap">Plymouth B014 的高低跨需要分开建面</h3>
    <p>第一次邻域试算把低层采样和主体连成连续曲面，未通过墙檐净空检查。分层试算只从各折训练点寻找高度间隔，在原轮廓拐点间找分界线。三折选中同一条线，低屋面约 {fmt(step['area'])} 平方米。整栋高度 P90 从 {cm(step['old'])} 降至 {cm(step['new'])} 厘米。复核机位 30 厘米符合率从 {metric(fp['review']['old'][0])} 升至 {metric(fp['review']['on'][0])}。</p>
    <div class="grid three proof gap">{terrace}</div>
    <p class="note">同一机位 {fp['frame']}。原筛选仍拒绝，地面有 {fmt(step['foundation']['placeholder'])} 平方米来自占位。候选不进入 01 或电磁层。</p>
    {photo(step['fig'],'左图是分界附近的俯视图，右图是点到分界线的有符号距离和高程，单位为米。灰蓝为上层，青色为低层，虚线为分界和高度参考，红叉为与分层候选高度相差超过 3 米的验证格。')}
    <p class="callout amber"><strong>低层仍有不确定性</strong>低层的 {step['low']} 格中，高度误差在 30 厘米内的格数从 {step['frozen_accepted']} 增至 {step['accepted']}。仍有 {step['miss_low']} 个低层格被分到上层，{step['miss_high']} 个上层格被分到低层。低层单独计算的 P90 仍为 {fmt(step['lower_p90'])} 米。全部 {step['n']:,} 格保留在整栋分母中。</p>
    <div class="callout amber"><strong>B 区仍是弱项</strong>{zone['n']} 栋中有 {zone['clipped']} 栋触及区界，{zone['tiers']} 栋辨出多个屋面高度层。{zone['total']:,} 个采样格中有 {zone['lower']:,} 格低于冻结参考顶高至少 1.85 米。即使单看上层格，仍有 {zone['upper_still_over']} 栋的首轮 P90 超过 30 厘米。上下层均计入原判定，14 栋均保留。<button class="cellbtn" data-open="b_block-B002">看 B 区 B002 分格</button></div>
    </section>
    <section class="card" id="gallery">{title('04','逐栋查验')}
    <p>按场景和编号找楼，点击所在行查看同机位实景和几何。未采用的诊断图不会出现在交付的候选层。</p>
    <div class="actions gap">{actions}</div>
    <div class="filters"><label>场景<select id="site"><option value="">全部场景</option>{opts}</select></label>
    <label>楼号<input type="search" id="code" placeholder="例如 B045" size="12" autocomplete="off"></label>
    <label>处置<select id="status"><option value="">全部记录</option><option value="main">01 更新</option><option value="allopts">有候选</option><option value="included10">10 开启的候选</option><option value="excluded10">10 暂不启用</option><option value="option">仅候选</option><option value="kept">仅原楼</option><option value="other">敞棚与疑似</option></select></label>
    <label>重点核查<select id="risk"><option value="">全部</option><option value="tail">50 或 80 厘米退步</option><option value="absent">无有效复核像素</option><option value="rejected">原筛选未通过</option><option value="new">补充分格</option><option value="second">触发二次试算</option><option value="crease">共边与分区修复</option><option value="normal">交叠坡面规整</option></select></label>
    <label>排序<select id="sort"><option value="normal">场景与楼号</option><option value="p90">首轮 P90 从大到小</option><option value="gain">候选收益从大到小</option><option value="risk">深度退步优先</option></select></label>
    <button id="reset">重置</button></div>
    <div class="twrap"><table id="list"><thead><tr><th>场景</th><th>楼号</th><th>整景处置</th><th>首轮屋形</th><th>旧 P90</th><th>首轮 P90</th><th>二次 P90</th><th>冻结版</th><th>01 默认</th><th>08 全开</th><th>10 复核</th></tr></thead><tbody></tbody></table></div>
    <div class="spread"><span id="count" class="note" aria-live="polite"></span><div class="pager"><button id="prev">上一页</button><button id="next">下一页</button></div></div>
    <p class="note gap">P90 单位为厘米，四个百分比取整景复核视角的 30 厘米符合率。08 和 10 未切换时采用 01 的分数。横线表示无数据。二次 P90 用于诊断，即使改善也需另查墙脚与邻楼。</p>
    </section>
    <section class="card" id="methods">{title('05','如何复查与使用')}
    <div class="grid two"><div class="box"><h3>在 Blender 中看差异</h3>打开 <code>batch/场景名/model.blend</code>，01 看默认场景，02 看电磁几何。存在候选时，08 在原场景中启用候选，09 只显示候选对象。同目录的 <code>review.blend</code> 增加 10 号视图。选择屋盖的顶点组即可单独编辑，面属性 <code>auto_segment</code> 保存屋段编号。橙色代表独立候选。</div>
    <div class="box"><h3>下游电磁导出</h3>每景 <code>rt/scene.xml</code>、<code>manifest.json</code> 和 <code>gaps.json</code> 随 02 层导出。Sionna RT 实际重载 {rt['objects']:,} 个对象、{rt['triangles']:,} 个三角面和 {rt['closed_cars']} 辆封闭车辆。剔除浏览占位面、显示裙边与独立候选。未跑信道求解，材质未实测标定。</div></div>
    <div class="disc"><ul>{intro}</ul></div>
    <details><summary>历史口径、算法取舍与尚未验证的内容</summary>
    <p>历史 B045 的 73,477 条开发射线从 80.9% 降到 59.5%。另一次单图风管试验中，整楼从 80.95% 升至 89.44%，风管轮廓交并比从 61.5% 降到 61.2%。两次试验及本轮各用各自分母。旧单折 bounded 的 34.8 厘米与历史 facets 拟合内的 15.0 厘米也不能直接比较。历史提升 20 个百分点、覆盖 6/6 未按原协议重验。</p>
    <p>本轮按两份航拍调研中的几何主壳、骨架证据和同机位复核思路实现，使用程序拟合与 Blender 回读。未接入 blender-anything、roofer 或 SAM 3。先前 5090 上使用其他分割模型的 14 张裁图试算没有证明屋面高度改善。门窗、风管、材质、LoD3、方案 D 与独立验收不在此次开发复核中。</p></details>
    <details><summary>实验目录与复跑方式</summary><p>Linux 开发目录 <code>{escape(str(ROOT))}</code>。<code>runs/hall</code>、<code>tower</code>、<code>village</code>、<code>home</code> 分别对应四栋试点。批量场景按 <code>{' / '.join(SITE)}</code> 保存。</p>
    <p>从该目录执行 <code>bash replay.sh</code> 会新建独立目录，从冻结上游重新计算局部几何。逐栋查阅 <code>buildings.csv</code>，各场景的 <code>join.json</code> 与 <code>display_book.json</code> 对应装配与相机复核。</p></details>
    </section><footer class="reportend">建筑重建研发 · 2026.12.26　|　内部阅读，包含开发图像　|　M4.4 与 v5-01p 原件保持不变</footer>
    </main>
    <dialog id="modal"><div class="modalhead"><h2 id="heading">楼栋复核</h2><button data-close>关闭</button></div><div id="details"></div></dialog>
    <dialog id="zoom"><div class="spread"><b id="picTitle"></b><div class="pager"><button id="left">上一张</button><button id="right">下一张</button><button data-close>关闭</button></div></div><img id="picture" alt="放大的复核图"></dialog>
    <script>const data={js(o)},cloud={js(raychart(q['hall']))};</script>
    <script>{(BASE/'viewer.js').read_text()}</script>
    <script>{(BASE/'overlay.js').read_text()}</script>
    </body></html>"""
    (ROOT_OUT/'index.html').write_text(html)
def js(x):return json.dumps(clean(x),ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
