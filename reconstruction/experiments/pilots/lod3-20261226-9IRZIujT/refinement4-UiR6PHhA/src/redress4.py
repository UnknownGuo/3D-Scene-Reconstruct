"""Quick UI-only rebuild. Keep the entire tagged release payload byte-identical."""
from pathlib import Path
import json
root=Path(__file__).resolve().parents[1];report=root/'report/index.html'
slot='<script id="dataset" type="application/json">'
data=report.read_text().split(slot)[1].split('</script>')[0]
tpl=(root/'src/report.html').read_text()
assert tpl.count('##DATA##')==1 and slot in tpl and len(json.loads(data)['rows'])==180
tmp=report.with_suffix('.tmp')
tmp.write_text(tpl.replace('##DATA##',data));tmp.replace(report)
