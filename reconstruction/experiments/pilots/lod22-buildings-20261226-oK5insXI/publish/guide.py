from layout import *
def guide(r,o,q):
    g=rates(r);a=r['unweighted']['review']
    allrows='\n'.join('| '+' | '.join([z['name'],str(z['n']),str(z['n01']),str(z['n08']),str(z['kept']),'、'.join(metric(x)for x in z['depth']),f"`batch/{z['site']}/`"])+' |' for z in r['sites'])
    four='\n'.join('| '+' | '.join([f"{z['id']} {z['name']}",str(z['scores']['main']['n']),f"{cm(z['scores'][z['ref']]['p90'])} → {cm(z['scores']['main']['p90'])}",f"{pct(z['cover']['main']['ratio2'])}",'通过' if z['screen']else'未通过',f"`runs/{k}/`"])+' |'for k,z in q.items())
    choice=r['review10'];mix=choice['review']['mixed']
    t=f"""# 建筑屋面开发复核

[离线查验页](index.html)　·　[六页简报](建筑精修简报.pdf)　·　[B045 同机位对照](B045-compare.png)

从四栋试点扩展到六个冻结场景。{r['buildings']} 栋全部试算，独立开发副本中 01 更新工业区 B045 与村庄 B035。另有 {r['options_only']} 栋仅提供 08 候选，{r['preserved']} 栋保留旧楼。未推广为正式产品基线，未运行独立验收或信道求解。

## 如何看结果

| 场景 | 建筑 | 默认更新 | 可选 | 仅原楼 | 深度符合率，旧、默认、全开 | Linux 相对路径 |
|---|---:|---:|---:|---:|---|---|
{allrows}

可选楼数包含两栋已更新的楼。4 个身份待核对象和 1 处敞棚另保留，水库没有登记建筑。{r['registered']} 栋沿用登记分格，{r['buildings']-r['registered']} 栋只能补充分格用于诊断。三折空间验证合计 {r['bins']:,} 个采样格，{r['reduced_first_oof_against_frozen']} 栋首轮 P90 低于冻结文件。冻结文件可能使用过全部采样，不能由此推断独立精度。

{r['paired_views']} 栋有有效复核像素。按 {r['display']['all']['rays']:,} 个目标像素样本加权，30 厘米深度符合率依次为 {'、'.join(pct(v)for v in g)}。按栋等权则为 {'、'.join(metric(a['rates'][k][0])for k in ['old','main','on'])}。全开后在 50、80 厘米口径下，分别有 {a['drop']['on'][1]}、{a['drop']['on'][2]} 栋低于冻结版。查验页可筛选这些楼。工业区 B027 与 B 区 B006 缺少有效复核像素。

## 可选的 10 号视图

四个有候选的整景另有 `review.blend`。它与 `model.blend` 的前九层一致。切换到 10 时，工业区、葡萄园、Plymouth 和村庄分别开启 {'、'.join(str(len(choice['sites'][k]['selected'])) for k in ['industrial','vineyard','plymouth','village_farm'])} 栋候选，合计 {choice['selected']} 栋。其余显示默认层。未启用的 {choice['withheld']} 栋候选仍可在 08 和 09 查验。B 区与水库没有候选，复核 01。

建模和复核两组机位分别按栋汇总，在 30、50、80 厘米下均不低于冻结版和默认版才开启候选。组合经过邻楼碰撞复查，已重新投影全部建筑。10 号视图三个阈值的复核符合率依次为 {'、'.join(pct(t) for t in mix['rates'])}。30 厘米按栋等权为 {pct(mix['equal'][0])}。选择用到了开发数据，不能当作独立测试。

只用建模机位初选会留下 {choice['primary_only']} 栋，Plymouth B146 在复核机位的 80 厘米口径仍有损失。村庄 B035 在 10 中使用固定轮廓的双坡屋面。查验页可筛出未开启的候选，查看像素损益。Linux 逐栋依据见 `review_view.json`。

Plymouth B014 连续插值曾在墙檐净空检查处中止。分层后全楼 P90 从 46.31 降至 16.17 厘米，在 08 和 10 可见。198 个低层格里有 170 个落入 30 厘米以内，低层 P90 仍达 5.21 米。判定和低层分界依据见 `batch/plymouth/objects/B014/continuous_guard/`、`terrace_trial/`，冲突格见 `checks/terrace_geometry/`。

## 四栋开发试点

| 试点 | 验证格 | 高度 P90，厘米 | 固定边界多视覆盖 | 原筛选 | Linux 相对路径 |
|---|---:|---:|---:|---|---|
{four}

试点 01 用于固定边界对照，整景 01 用于保守回装。试点参考依次为冻结平顶、同折重拟合的原曲面、同折重拟合的原双坡与冻结住宅屋面。B045 第 6 跨的 P90 仍有 75.37 厘米，风管和候选高窗的高差点可在查验页投回航片。B001 沿用原筛选仍不通过。B 区 14 栋不作强行替换。

## 复跑和文件

Linux 交付目录为 `{ROOT}`。在已配置的实验室 Linux 主机执行以下命令。输出进入自动创建的空目录。指定目标目录时，原有文件会触发拒绝写入。

```bash
cd "{ROOT}"
bash replay.sh
```

- 各行相对目录均有 `model.blend`、`rt/scene.xml`、`rt/manifest.json`、`rt/gaps.json`。局部米制坐标与回到上游的偏移见清单。电磁版重载了 {r['rt']['objects']:,} 个对象、{r['rt']['triangles']:,} 个三角面和 {r['rt']['closed_cars']} 辆封闭车，未知处只标注，保留存量缺口。
- Blender 01 为默认，02 为电磁几何。有候选时，08 在场景中开启候选，09 单看候选。按面属性 `auto_segment` 或屋盖顶点组编辑。所有新建面均为 `inferred`。遮挡处只按相邻结构补全，候选独立于默认层和电磁层。
- 逐栋判定见 `buildings.csv` 和场景内的 `join.json`。原开发照片、模型和工程代码均留在实验室主机。Mac 上只保留阅读报告及其显示所需的开发裁图。
- 不改写 M4.4、v5-01p 或网页。未访问备用照、封存照。复核视角参与过上游重建和选版。首轮生产不依赖大模型 Agent，不使用人工骨架或 SAM 3。
"""
    (ROOT_OUT/'复核与运行.md').write_text(t)
if __name__=='__main__':
    from reader import entry
    import brief
    r,o,q=collect()
    guide(r,o,q);entry(r,o,q);brief.render(r,o,q)
