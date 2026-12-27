from pathlib import Path
p=Path('experiments')
x=(p/'edgesmooth.py').read_text()
y=(p/'placuts.py').read_text()
z=(p/'cells.py').read_text()
r=x[:x.index('    def raw(')]+x[x.index('    def __call__'):]+y[y.index('from itertools'):y.index("if __name__")]+z[z.index('def lines_for'):]
r=r.replace('Independent secondary roof trial','Regularised compound roofs').replace('from rhythm import local,back','from rhythm import local').replace('planes=list(init);source=[]','planes=list(init)').replace("def labels(self,x):return 100+self.raw(x)[1]","def labels(self,x):return 10+self.raw(x)[1]").replace("self.uv=local(self.T,self.X)","need(1<len(self.planes)<=60,'insufficient patches or very complex roof')\n        self.uv=local(self.T,self.X)").replace("uv=f.uv;z=f.X[:,2];m=f.planes;bonds={}","uv=f.uv;m=f.planes").replace("n=len(cells);m=len(f.planes)","n=len(cells);m=len(f.planes)\n    need(1<n<6000 and n*m*m<3500000,'complexity guard for local patches')").replace('center=pos@f.planes[:,:2].T+f.planes[:,2]\n    ','').replace('total=np.zeros((n,m));area=sh.area(cells)','total=np.zeros((n,m))').replace('label=np.argmin(total,axis=1);ids=np.arange(m)','label=np.argmin(total,axis=1)').replace("self.patches['cells']=len(lab)","self.patches.update(cells=len(lab),source='inferred',frame='local UV',face_code='10+index',uncertainty='Break lines and limits inferred between neighbouring fitted supports. Not surveyed edges.',areas=sh.area(self.polys))")
r=r.replace('from itertools import combinations\nfrom collections import defaultdict\n','').replace('import hipset\n','import hipset\nfrom itertools import combinations\nfrom collections import defaultdict\n')
r=r.replace('rows,steps=boundaries(f)','rows,steps=boundaries(f)\n    need(1<len(rows)<150,\'insufficient or excessive break lines\')')
r=r.replace('lines=[g for i,j,g in rows]','lines=[g for i,j,g in rows]')
r=r.replace('cells=arrangement(self);lab=minimise(self,cells)',"cells=arrangement(self);lab=minimise(self,cells)\n        # Preserve disjoint supports of a common measured pitch.")
Path('src/patchwork.py').write_text(r)
