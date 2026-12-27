"""Generate Chinese per-site denominator, provenance and deferral tables from the validated release."""
from pathlib import Path
from collections import Counter
import sys
from core import load,req
from reconstruct import F,KINDS


def summarize(a):
    c=a['counts'];gpu=a['gpu'];rows=a['sites'];res=a['xy_m']
    lines=['# 七景设施候选及回退表','',f"建模相机 {a['frames']} / {a['registered']} 张，SAM3 共 {sum(k['crops'] for k in gpu)} 个整幅或重叠裁块，原始实例掩膜 {a['masks']} 条。落位 {c['objects']} 件，全部 inferred；证据来自 {c['unique_object_photo_votes']} 个对象–照片对，不是独立地面真值。",
        '', '| 场景 | 已用/建模 | 掩膜 | 几何候选票 | 多视拟合 | 退回 | 落位 | 灯 | 杆 | 栏段 | 门 | 椅 | 桌 | 栏长 m |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in rows:
        numbers=[s['site'],str(s['frames'])+'/'+str(s['registered_total']),s['masks'],s['proposals'],s['fused'],s['rejected_fused'],s['accepted'],
                 *[s['kinds'].get(k,0) for k in KINDS],f"{s['sum_fence_m']:.2f}"]
        lines.append('| '+' | '.join(map(str,numbers))+' |')
    lines+=['','## 判据与分母','',
            f"- 原始掩膜含跨裁块重复和类别冲突，不是对象数。以相机全名、场景及序号绑定，每件每图至多一票。{sum(s['proposals'] for s in rows)} 条几何候选票中，{sum(s['rejected_votes'] for s in rows)} 条未被多视拟合使用。多视拟合 {sum(s['fused'] for s in rows)} 件，装配或投影检查回退 {sum(s['rejected_fused'] for s in rows)} 件。未通过时不增补物体。",
            f"- 拟合内部 XY 离散 RMS 的 P50 / P90 为 {res['p50']:.3f} / {res['p90']:.3f} m。栏杆只计法向；非独立精度，零件数不等于实景没有。未做封存集、迁移、可见物清单召回率、误建率或材质独立验收。",
            f"- 围栏共 {c.get('bays',0)} 跨、{sum(s['sum_fence_m'] for s in rows):.2f} m。地面接触点 {c['feet']} 个。原地面取样仅用于初放、冲突排除，最终新地形调高由集成端完成。",
            f"- 展示 {c['visual_faces']} 三角面，按外部开放组件登记，索引开边 {c['visual_open_edges']}，非流形边 {c['visual_nonmanifold']}，float32 退化 {c['visual_degenerate']}。RT 包络 {c['rt_faces']} 三角面、开边 {c['rt_open_edges']}、非流形边 {c['rt_nonmanifold']}。非自交证明、Blender 冷启和 RT 加载不在此检查范围。",
            f"- 5090 进程显存限额 {max(q['limit_MiB'] for q in gpu)} MiB，实测保留峰值 {max(q['peak_reserved_MiB'] for q in gpu):.0f} MiB，驱动与 CUDA 两者取小的抽样最低余量 {min(q['min_free_MiB'] for q in gpu)} MiB。3060 未参与，VLM 调用 0。",
            '', '## 类别覆盖与退回', '', '| 类别 | 原始掩膜（含重复） | 落位对象 |','|---|---:|---:|']
    for k in KINDS:lines.append(f"| {k} | {sum(s['classes_raw'].get(k,0) for s in rows)} | {a['kinds'].get(k,0)} |")
    lines+=['','| 场景 | 未入组的票 | 已拟合但装配退回的对象 |','|---|---|---|']
    for s in rows:
        fmt=lambda d:', '.join(str(k)+'='+str(v) for k,v in sorted(d.items())) or '—'
        lines.append('| '+s['site']+' | '+fmt(s['vote_reasons'])+' | '+fmt(s['fit_reasons'])+' |')
    lines+=['', '模具按 Poly Haven CC0-1.0 来源和原包校验锁登记，详见 validation.json → licenses。SAM3 按权重旁 SAM License 使用，未再分发权重。',
            '', '图证：private/<site>/pairs.json 保存不同方向建模原图及同尺寸叠图（青色为掩膜，琥珀色为推断中轴投影），每景每类各取 XY 离散最小及最大两件。只作内部检查；不公开上传。',
            '', '同输入锁离线装配逐文件重放：'+('通过' if a.get('byte_equal') else '本文件尚未记录对照结果')+'。']
    return '\n'.join(lines)+'\n'

if __name__=='__main__':
    root=(F/sys.argv[1]).resolve();req(root.is_relative_to(F),'scope')
    (root/'SUMMARY.md').write_text(summarize(load(root/'validation.json')),encoding='utf8')
