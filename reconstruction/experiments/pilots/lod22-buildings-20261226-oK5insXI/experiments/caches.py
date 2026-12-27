from foundation import *
def edit(name,subs):
 p=ROOT/'src'/name;s=p.read_text()
 for a,b in subs:
    need(s.count(a)==1,(p,a));s=s.replace(a,b)
 p.write_text(s)
edit('views.py',[("def read(r):\n", "def read(r):\n    if callable(r.get('_reader')):return r['_reader'](r)\n")])
edit('perimeter.py',[("def grid(c,A,R):","def grid(c,A,R,*,points=None,frame_rows=None):"),("    a=fused_cloud(c['site'])[0];raw=a[sh.contains_xy(P.buffer(limit+1.0),*a[:,:2].T)]","    a=fused_cloud(c['site'])[0] if points is None else points\n    raw=a[sh.contains_xy(P.buffer(limit+1.0),*a[:,:2].T)]"),("    rows=load('frames.json')['frames']","    rows=load('frames.json')['frames'] if frame_rows is None else frame_rows")])
edit('hypothesis.py',[("def relief(c,R,P,X):","def relief(c,R,P,X,rows=None):"),("primary=[r for r in load('frames.json')['frames']if r['role']=='primary']","primary=[r for r in (load('frames.json')['frames'] if rows is None else rows) if r['role']=='primary']"),("def propose(c,R,B,G):","def propose(c,R,B,G,rows=None):"),("features=relief(c,R,P,G['raw']);","features=relief(c,R,P,G['raw'],rows);")])
edit('coverage.py',[("def compare(c,R,F,P,Q):","def compare(c,R,F,P,Q,G=None):"),("    G=np.load('perimeter.npz')","    if G is None:G=np.load('perimeter.npz')")])
edit('bind.py',[("    sign(g/'readback.json');sign(g/'readback.npz')","    for name in ('readback.json','readback.npz','readlayers.json','native_qa.json','shells.npz','split_decisions.json'):sign(g/name)")])
