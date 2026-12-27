"""On-demand diagnostic layer for held spatial samples, never edits an input image."""
from evidence import *
from views import project
def raychart(v):
    path=ROOT/'runs'/v['key']
    C=load(path/'fit.json')
    with np.load(path/'cv/predictions.npz')as a:
        u=a['U'];y=local(C['T'],u)[:,1];labels=np.searchsorted(C['troughs'],y)
        h=np.c_[u[:,2]-a['main'],u[:,2]-a['enabled']]
    b=labels==6
    need(sum(b)==v['bands'][6]['n'],'wrong residual band')
    d={'all':int(b.sum()),'major':{str(q):[int(np.sum(b&(abs(v)>q/100)))for v in h.T]for q in [30,50,70,80]}}
    out={}
    for i,frame in enumerate(v['frames']):
        with np.load(path/'frames'/frame['role']/(frame['frame']+'.npz'))as a:
            depth=a['z'];H,W=depth.shape;xy,z=project(a,u)
            x,y=np.round(xy).astype(int).T
            valid=np.flatnonzero((z>0)&(x>=0)&(x<W)&(y>=0)&(y<H))
            good=np.abs(depth[y[valid],x[valid]]-z[valid])<=.30
            near=valid[good]
            select=near[np.any(abs(h[near])>.30,axis=1)]
            # Store image positions, class relative to preset thresholds, and
            # band index only. No RGB array, external image or 3D cloud is embedded.
            t=h[select];levels=np.sign(t)*sum((np.abs(t)>q/100).astype(int)for q in [30,50,70,80])
            points=np.c_[x[select],y[select],labels[select],levels].astype(int).tolist()
            counts=[int(sum(labels[near]==j)) for j in range(len(v['bands']))]
            out[i]=dict(id=frame['frame'],role=frame['role'],height=H,width=W,points=points,counts=counts)
    d['points']={key:len(info['points'])for key,info in out.items()}
    save(ROOT/'checks/trace_scope.json',d)
    return dict(summary=d,frames=out)
def chart(v):
    options=''.join(f"""<option value="{i}">{x['frame']} · {'复核' if x['role']=='review' else '建模'}</option>"""for i,x in enumerate(v['frames']))
    return f"""<section class="trace"><div class="sub"><h3>把高差点投回实景</h3><span class="badge">B045 屋面 · 开发诊断</span></div>
    <p class="note gap">图上每个点都是留出格的观测位置。只显示能投到图内、且与该机位深度相差不超过 30 厘米的点。图中点数随机位变化，逐段表保留全部样本。</p>
    <div class="filters"><label>范围<select id="tracearea"><option value="6">第 6 跨</option><option value="5">第 5 跨</option><option value="both">第 5 和第 6 跨</option><option value="all">整栋</option></select></label>
    <label>显示绝对高差<select id="tracecut"><option value="1">大于 30 厘米</option><option value="2">大于 50 厘米</option><option value="3" selected>大于 70 厘米</option><option value="4">大于 80 厘米</option></select></label>
    <label>屋面<select id="traceshape"><option value="3">01 固定边界</option><option value="4">08 叠加候选</option></select></label>
    <button id="dots" aria-pressed="true">隐藏投影点</button></div>
    <div class="sideby gap">{''.join(f"""<div><select id="trace{i}" aria-label="对照机位 {i+1}">{options}</select><div class="photoTrace"><img alt="厂房开发机位 {i+1}"><canvas aria-hidden="true"></canvas></div><p class="note" id="caption{i}"></p></div>"""for i in range(2))}</div>
    <div class="legend note gap"><span><i style="background:#ff4778"></i>观测高于拟合</span><span><i style="background:#20eaf6"></i>观测低于拟合</span></div>
    <p class="gap" id="traceNumbers"></p><p class="note">F000487 中的红点沿跨屋风管分布。F000273 另一端的高差集中在高窗附近，打开候选可查看变化。空间重合提示可能原因，无法确定每一点的物体类别。</p></section>"""
