from foundation import *
import hipset,structure; from cells import CellField
from rhythm import local
import matplotlib.pyplot as plt
k=sys.argv[1];a=Path("objects")/k
f=load(a/'adaptive/full.json')['shape'];U=np.load(a/'samples.npz')['U']
H=CellField(f,U)(U);M=U[:,2]-H
x,y=local(f['T'],U).T
m,E=hipset.normals(U)
m=m@f['T']['R']
P=sh.from_geojson(load('inventory.json')[k]['roof'])
p=local(f['T'],sh.get_coordinates(P))
fig,axes=plt.subplots(4,1,figsize=(14,19),layout="constrained")
for i,(key,z) in enumerate([('height',U[:,2]),('base',H),('residual',M),('normal',np.arctan2(m[:,1],m[:,0]))]):
 ax=axes[i];v=(-1,1)if i==2 else (np.min(U[:,2]),np.max(U[:,2]))if i<2 else (-np.pi,np.pi)
 t=ax.scatter(x,y,c=z,cmap='coolwarm' if i==2 else 'hsv' if i==3 else 'turbo',s=9,marker='s',vmin=v[0],vmax=v[1]);ax.set_aspect('equal');ax.set_title(key);ax.plot(*p.T,c='black',lw=.7);plt.colorbar(t,ax=ax)
plt.savefig(Path(sys.argv[2])/(k+'cell.png'),dpi=140)
