"""Derive the private reader only from verified, in-scope artifacts."""
from foundation import *
import csv,collections,math
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PolyCollection
from matplotlib import colors
from rhythm import local
import structure
SITE={'industrial':'工业区','vineyard':'葡萄园','plymouth':'Plymouth 住宅区','village_farm':'村庄农田','b_block':'B 区','reservoir':'水库'}
NAMES={'hall':'多跨厂房','tower':'葡萄园塔楼','village':'村庄矮房','home':'住宅楼'}
METHOD={'parallel':'多跨拱顶','hip':'四坡顶','gable':'双坡顶','deck':'平台屋面','shed':'单坡顶','tiers':'高低退台','compound_hip':'交叠四坡屋面','local_support':'邻域试算','terrace':'高低跨分层'}
ALT={'modules':'高窗补全','same_boundary':'原边界屋形','boundary':'边界备选','adjacent':'邻域拟合'}
REASON={'prior_screen':'沿用的粗模筛选未通过','validation_error':'至少一折高度误差超限','supplementary_only':'仅有补充分格','no_p90_gain':'P90 未改善','registered_depth_regression':'机位深度符合率下降','boundary_clipped':'区界裁切','low_coverage':'上层采样覆盖偏低','family_unstable':'各折屋型不稳定','existing_joint_gap':'原墙脚接缝有缺口','unconfirmed_structure':'建筑身份待核','insufficient_camera_votes':'有效视角不足','insufficient_plane_support':'有效坡面证据不足','preserve_open_canopy':'保持敞棚开放','unresolved_contact':'仍与地面或邻体相交','no_local_support':'局部缺少相邻支撑','secondary_mesh_not_usable':'二次建面未通过几何检查','candidate_collision':'候选相交','no_paired_gain':'二次收益不足','wing_count_unstable':'交叠屋段数不稳定','depth_not_supported':'深度未支持二次改动','self_contact':'壳体自交','no_registered_views':'无可用机位'}
TITLE={'hall':'七跨屋面和两处仍待核的高窗','tower':'四坡顶轮廓改善，只有一个复核机位','village':'原边界的双坡屋面更稳','home':'同一编号的轮廓已变，保留原楼'}
DESC={'hall':'自动检出 8 条谷线，间隔约 4.98 米。主屋面有 7 跨、平顶侧翼、22 处高窗体量和 8 条低采光带。另两处仅凭同排相邻结构及局部支持推断，放在 08 和 09 层。实景中跨过屋面的风管仍未建模。','tower':'塔楼的固定轮廓试验降低了高度误差的长尾，但中位数略升，复核深度也略降。候选将墙身相对屋檐内退约 0.38 米，并按局部高差保留一处凸起。整景默认仍为旧楼。','village':'分段双坡恢复了屋面高差并保留原临街退让。新边界能解释更多外围支撑点，但在固定复核像素上低于固定边界方案。整景 01 使用原边界。树冠不作为屋面凸起。','home':'使用本批 water01 的 B001。历史同号楼轮廓仅约 386.47 平方米，与本批交并比约 0.497，不能当成同一边界。固定轮廓的 P90 降低但 P95 升高。连续场原筛选仍拒绝，整景只给独立候选。'}
DETAIL={'hall':'第 6 跨仍受跨屋风管等高出屋面的物体影响。历史分片在这里的 P90 更低。两块候选高窗叠加在主屋面上，缺少完整的实测支撑。','tower':'坡面 0 的尾部误差较大。参与初始建模和开发复核的视角都来自同一冻结上游，仅一个复核视角不足以证明四侧都可靠。','village':'转折处分段样本少。坡面编号来自同一条分段规则，保留无验证样本的区域，缺少支持的位置不计为测准。','home':'保留与 B019 的旧相交及墙脚缺口。独立候选的地面与邻物相交检查通过，仍有大片墙底缺少真实地面，不能据此推广替换。'}
ROOT_OUT=ROOT/'docs';AS=ROOT_OUT/'assets';AS.mkdir(exist_ok=True,parents=True)
def fmt(x,n=2):return '—' if x is None or x=='' else f'{float(x):.{n}f}'
def pct(v,n=2):return fmt(100*v,n)+'%'
def keep(path,out):
    dest=AS/out
    need(path.is_file(),str(path))
    shutil.copyfile(path,dest)
    need(digest(path)==digest(dest),out)
    return 'assets/'+out
def coverage_plot(p,R,c,k,data,alt):
    # True XY cells drawn in the local roof frame. No reflected camera or fabricated labels.
    T=R['T'];d=c['main']['grid_step'];a=np.asarray(T['R'])
    fig=Figure(figsize=(12,3.2),dpi=155,layout='constrained');FigureCanvasAgg(fig)
    axs=fig.subplots(1,3,sharex=True,sharey=True)
    colorset=np.array([[.78,.80,.84],[.98,.70,.32],[.04,.51,.51]])
    shift=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*(d/2)@a
    low=[];high=[]
    for ax,tag,label in zip(axs,['coarse','main',alt],['Frozen','01','08']):
        v=local(T,data[tag+'_xy']);n=data[tag+'_level'].astype(int)
        poly=PolyCollection(v[:,None,:]+shift[None],facecolors=colorset[n],antialiaseds=False,edgecolors='none')
        ax.add_collection(poly)
        low.append(v.min(0));high.append(v.max(0))
        points=local(T,sh.get_coordinates(sh.from_geojson(load(p/'case.json')['roof'])))
        ax.plot(*points.T,lw=.75,c='#203243',ls='--')
        if tag==alt:
            if k=='hall':
                for item in R['optional']:
                    x,y=item['x'];b,e=item['y'];ax.plot([x,x,y,y,x],[b,e,e,b,b],color='#b82754',lw=1.1)
            else:
                Q=sh.from_geojson(load(p/'proposal.json')['roof'])
                ax.plot(*local(T,sh.get_coordinates(Q)).T,color='#b82754',lw=1)
        ax.set_title(label+'    '+pct(c[tag]['ratio2']),loc='left',color='#14374b',size=11,weight='bold')
        ax.set_aspect('equal');ax.spines[['top','right','bottom','left']].set_visible(False)
        ax.tick_params(axis='both',width=.5,labelsize=8,colors='#476277');ax.set_xlabel('U (m)',size=8)
    lo=np.min(low,0)-d*3;hi=np.max(high,0)+d*3
    axs[0].set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]));axs[0].set_ylabel('V (m)',size=8)
    fig.savefig(AS/(k+'-support.png'),dpi=155,bbox_inches='tight',pad_inches=.12);fig.clear()
def bandstats(R,c,x,cv):
    if R['kind']=='parallel':
        q=c['parts'];names={str(t):('端带' if t==0 else '侧翼' if t==len(R['troughs']) else f'第 {t} 跨')for t in range(len(R['troughs'])+1)}
    else:
        xy=x['main_xy'];lev=x['main_level']
        label=structure.planes(R,xy).argmin(1)
        if R.get('levels'):
            u=local(R['T'],xy)[:,0]
            for tier in R['levels']:
                for br in tier['steps']:label+=2*(u>br['at'])
        if R['kind']=='deck':label=np.sum((local(R['T'],xy)>R['center'])*np.array([1,2]),axis=1)
        q={};names={}
        for i in np.unique(label):
            m=lev[label==i]
            q[str(i)]=dict(samples=len(m),multi=int(sum(m==2)),one=int(sum(m==1)),absent=int(sum(m==0)))
            names[str(i)]=('象限 ' if R['kind']=='deck' else '坡面 ')+str(i)
    need(sum(a['samples']for a in q.values())==c['main']['samples'],'missing area')
    need(sum(a['main']['n']for a in cv['bands'].values())==cv['scores']['main']['n'],'missing bins')
    out=[]
    for key in sorted(set(q)|set(cv['bands']),key=int):
        a=q.get(key,dict(samples=0,multi=0,one=0,absent=0));s=cv['bands'].get(key,{})
        def row(k,stat):
            return None if k not in s else s[k][stat]*100
        ref='flat' if R['kind']=='parallel' else 'paired'
        out.append(dict(region=key,label=names.get(key,'分区 '+key),n=s.get('main',{}).get('n',0),m0=row(ref,'median'),p0=row(ref,'p90'),m=row('main','median'),p=row('main','p90'),facets=row('facets','p90'),enabled=row('enabled','p90'),**a))
    return out
def pilot(k):
    p=ROOT/'runs'/k
    def read(key):return load(p/(key+'.json'))
    c=read('case');cv=read('cv');dep=read('depth')['summary'];ev=read('evidence');R=read('fit');cov=read('coverage')
    d=read('decision');need(d['development_ready']and digest(p/'model.blend')==ev['blender']['sha256'],'unverified pilot')
    reg={x['id']:x for x in read('frames')['frames']};frames=[]
    for i,num in enumerate(read('display')['frames']):
        r=reg[num];role=r['role'];take=p/'frames'/role/(num+'.png');prefix=k+'-'+str(i)
        frames.append(dict(frame=num,role=role,prefix=prefix))
        keep(take,prefix+'-rgb.png')
        for key in ['baseline','main','enabled']:keep(p/'render'/(num+'_'+key+'.png'),prefix+'-'+key+'.png')
    for key in ['baseline','main','enabled']:keep(p/'render'/('overview_'+key+'.png'),k+'-overview-'+key+'.png')
    keep(p/'sections.png',k+'-sections.png')
    alt='enabled'if k=='hall'else 'boundary'
    with np.load(p/'coverage.npz')as data:
        bands=bandstats(R,cov,data,cv);coverage_plot(p,R,cov,k,data,alt)
    prop=read('proposal')if k!='hall'else None
    v=ev['after'];e=ev['edit']
    return dict(key=k,id=c['target'],site=c['site'],name=NAMES[k],type=METHOD[R['kind']],title=TITLE[k],desc=DESC[k],detail=DETAIL[k],a=c['area'],z=c['z0'],base=c['base'],frames=frames,
                alt=alt,ref='flat' if k=='hall'else 'paired',scores=cv['scores'],bands=bands,folds=[r['main_scores']['main']['p90'] for r in cv['folds']],depth=dep,cover=cov,screen=cv['all_coarse_pass'],checks=len(d['checks']),edit=e['vertices_moved'],changed=e['outside_vertices_changed'],
                contact=dict(unsupported=ev['lower_wall_evidence']['unknown_m'],foot=ev['display_contact'],display=[v['display'][h]for h in ('wall_ground','neighbours')],em=[v['em'][h]for h in ('wall_ground','neighbours')]),
                bounds=None if not prop else dict(area=prop['proposal']['area'],inset=prop['eave_inset'],lost=prop['lost_m2'],gained=prop['gained_m2'],missing=prop['foundation']['missing_m2'],unsupported=prop['unsupported_wall_m'],features=len(prop['roof_boxes'])))
