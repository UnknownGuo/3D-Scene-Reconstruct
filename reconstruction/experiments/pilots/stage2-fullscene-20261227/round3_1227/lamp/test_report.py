from pathlib import Path as P
from xml.etree import ElementTree as ET
import json, re
l=P(__file__).resolve().parent
m=json.loads((l/'summary.json').read_text())
assert (l/'result.md').is_file(),'Chinese report missing'
r=(l/'result.md').read_text()
for field in [str(l/'apply.py'),m['apply_sha256'],'205','46','推断','照度','遮挡','电杆','未解决']:
    assert field in r,field
# Ignore fenced Python, where dictionary access followed by a call is not a Markdown link.
markdown=re.sub(r'```.*?```','',r,flags=re.S)
links=re.findall(r'\]\(([^)]+)\)',markdown)
assert len(links)>=10 and 'apply.py' in links and 'evidence.svg' in links
for link in links:assert (l/link).is_file(),link
assert (l/'evidence.svg').is_file()
root=ET.parse(l/'evidence.svg').getroot()
assert len([q for q in root.iter() if 'data-id' in q.attrib])==m['changed']
print('report, links and per-lamp SVG count PASS')
