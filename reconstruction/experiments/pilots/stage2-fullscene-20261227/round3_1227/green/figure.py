"""A purely quantitative graphic, no camera frames or render assets."""
from pathlib import Path
import json,xml.etree.ElementTree as ET
G=Path(__file__).resolve().parent;d=json.loads((G/'summary.json').read_text());rows=list(d['site'].items())+[('全部',d['counts'])]
s=['<svg xmlns="http://www.w3.org/2000/svg" width="990" height="408" viewBox="0 0 990 408"><rect width="990" height="408" fill="#fbfcf9"/><g font-family="sans-serif" fill="#162930" font-size="15">','<text x="22" y="32" font-size="21" font-weight="bold">自然树冠覆盖率 · 各行按本景原有冠数归一</text>']
colors=['#306d66','#7fbd7e','#e3b58c'];fields=['d5_natural','added','remaining']
for i,label in enumerate(['D5 自然','新增自然','原样回退']):
 x=22+i*150;s.append(f'<rect x="{x}" y="51" width="20" height="14" fill="{colors[i]}"/><text x="{x+28}" y="64">{label}</text>')
s.append('<text x="746" y="64">自然数 / 原有冠数　余项</text>')
for j,(name,r) in enumerate(rows):
 y=81+j*37;x=161;s.append(f'<text x="22" y="{y+16}">{name}</text>');
 for field,c in zip(fields,colors):
  w=560*r[field]/r['total'];s.append(f'<rect x="{x:.4f}" y="{y}" width="{w:.4f}" height="21" fill="{c}"/>');x+=w
 s.append(f'<text x="746" y="{y+16}">{r["natural"]} / {r["total"]}</text><text x="911" y="{y+16}">{r["remaining"]}</text>')
s.append('<text x="22" y="394" fill="#50606b">只计展示几何；不是树种识别、检出率或 RT 验收。橙色仍保留原冠。</text></g></svg>')
p=G/'coverage.svg';p.write_text(''.join(s));assert len(ET.parse(p).findall('.//{http://www.w3.org/2000/svg}rect'))==28
