"""Local-only quantitative figure from the independent readback. No photos."""
from pathlib import Path as P
import json
L=P(__file__).resolve().parent
m=json.loads((L/'summary.json').read_text());rows=json.loads((L/'checked/independent.json').read_text())
assert len(rows)==m['changed'] and len({(r['site'],r['id']) for r in rows})==len(rows)
assert (L/'repeat.exit').read_text().strip()=='0'
for s in m['sites']:
    assert (L/'checked'/s/'result.json').read_bytes()==(L/'repeat'/s/'result.json').read_bytes()
svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1180 570" width="1180" height="570"><rect width="1180" height="570" fill="#fafbfd"/><g fill="#132b3d" font-family="Noto Sans CJK SC, sans-serif">']
def rect(x,y,w,h,color):svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')
def text(x,y,t,size=19):svg.append(f'<text x="{x}" y="{y}" font-size="{size}">{t}</text>')
text(40,48,'D5 七景：灯头偏移的道路几何复查',31)
text(40,88,'同一批已改灯具，按相同目标距离检查。每一列是一盏灯，按场景与编号排序。',20)
for i,(key,label) in enumerate([('prior_axis','旧轴代理'),('motion','重开实测偏移'),('opposite','偏移反向对照')]):
    y=145+i*121
    text(40,y,label,21);text(40,y+32,'中心落路 '+str(m['paired'][key]['center'])+' / '+str(len(rows)),16)
    text(40,y+58,'旁测 '+str(m['paired'][key]['across'])+' / '+str(len(rows)*10),16)
for j,r in enumerate(rows):
    k=r['site']+'/'+r['id']; x=210+930*j/len(rows);w=930/len(rows)-1
    svg.append(f'<g data-id="{k}"><title>{k}</title>')
    for i,key in enumerate(['prior_axis','motion','opposite']):
        y=126+i*121; rect(x,y,w,19,'#006e62' if r[key]['point'] else '#b36532');rect(x,y+25,w,52,'#d9e4ec')
        h=5.2*r[key]['across'];rect(x,y+77-h,w,h,'#3769a0')
    svg.append('</g>')
text(40,500,'绿 / 棕：中心命中 / 未命中候选路面；蓝柱：10 个纵向旁测点中命中的数量。',18)
text(40,534,'旧轴不是原灯光轴。采用同一 D5 地形，检验几何自洽性；不是照度、道路真值或独立迁移验证。',18)
svg.append('</g></svg>');(L/'evidence.svg').write_text('\n'.join(svg))
print('7 scenes exact replay, plotted',len(rows))
