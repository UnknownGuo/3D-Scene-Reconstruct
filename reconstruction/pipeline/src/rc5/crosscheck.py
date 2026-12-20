from geometry import *
from scipy.spatial import cKDTree
r=base('b_block');a=r/'rc5-cross01';b=r/'rc5-wincross01'
def compare(a,b):
 X,Y=[cloud_xyz(p/'fused.ply') for p in [a,b]]
 cells=lambda x:set(map(tuple,grid(x[:,:2],[0,0],1)))
 ca,cb=cells(X),cells(Y)
 stats=dict(count=[len(X),len(Y)],cells=[len(ca),len(cb)],iou=len(ca&cb)/len(ca|cb),NN=[quant(cKDTree(x).query(y)[0]) for x,y in [(X,Y),(Y,X)]],height=[np.percentile(x[:,2],[5,50,95]) for x in [X,Y]])
 stats['pairs']=[]
 for f in sorted((a/'stereo/depth_maps').glob('*.geometric.bin')):
  D,E=depth(f),depth(b/f.relative_to(a));ok=(D>0)&(E>0)
  stats['pairs'].append(dict(name=f.name,comparable=ok.sum(),delta_m=quant(abs(D[ok]-E[ok])),coverage=ok.sum()/((D>0)|(E>0)).sum()))
 save(work('b_block')/'cross01.json',stats);print({k:v for k,v in stats.items() if k!='pairs'},'frame P90',quant([i['delta_m']['p50_p90_max'][1] for i in stats['pairs']]))
if __name__=='__main__':compare(a,b)
