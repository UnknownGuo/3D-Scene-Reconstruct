from pathlib import Path
import sys
import re
import json
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_atlas as a
import sync_queue as q

if not __debug__:
    raise RuntimeError("Run with assertions enabled")

old=q.path.read_bytes()
tree=json.loads(a.TREE_JSON.read_text())
name=[v[0] for v in q.rows]
def check(prefix,want,**kw):
  raw={n:(0 if n in name[:prefix] else 'live') for n in name}
  raw.update(kw.pop("raw",{}))
  d={'raw':raw,"p":1175,"g":1175,"parts":0,"voted":0,'surface':False,'mesh':False,'roof':False,'vote':False,"t":"2026-12-15 23:15"}
  d.update(kw)
  content=q.refresh(d,old)
  assert q.refresh(d,content.encode())==content
  pat=r'<span class="ann-.*?>'
  assert re.findall(pat,old.decode())==re.findall(pat,content)
  with tempfile.TemporaryDirectory() as t:
    a.LIVE_QUEUE_MD=Path(t)/'q.md'
    a.LIVE_QUEUE_MD.write_text(content)
    rows=a.parse_live_queue()
    nodes=a.collect_tree_nodes(tree['spine'])
    a.link_snapshot(nodes,rows)
    assert rows['current']==want,(prefix,rows['current'],want)
    n=next(n for n in nodes if n['id']==want)
    print(prefix,want,n['statusText'],rows['headline'])
check(0,"3B-03",g=1002)
check(0,"3B-04")
check(1,"3B-05",parts=5)
check(1,"3B-05",parts=3,raw={'train_fuse':1})
check(2,"3B-06",parts=7)
check(2,"3B-07",parts=7,surface=True)
check(3,"3E-02",parts=7,surface=True,mesh=True,voted=350)
check(3,"3E-03",parts=7,surface=True,mesh=True,voted=1175,vote=True)
check(5,"3E-04")
check(21,"L3")
assert q.path.read_bytes()==old