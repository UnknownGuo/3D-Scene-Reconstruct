"""Estimate conflicting solid columns of building extrusions using training data only."""
from clockwork import *
from common import Grid,Scene,base,groupfile,tile_name,components
from buildings import solid,contours
from terrain import interior as footprint_mask
from shapely.geometry import shape,mapping
from scipy import ndimage as ndi
from space import Evidence
import shapely as sh,trimesh as tm
def volumes():
    sp=Evidence();g=sp.g;fp=get(before/'footprints.json');z=np.load(before/'base.npz')['terrain'];R=sp.off[:-1]
    low=np.load(wk/'support.npz')['low'];walls=np.load(wk/'support.npz')['walls']
    ids=np.zeros(g.shape,'i4')
    for j,b in enumerate(fp):
        ids[footprint_mask(g,[shape(b['poly'])])]=j+1
    r,c=np.where(ids>0);i=sp.col[r,c];good=i>=0
    print('building pixels',len(i),'mapped',sum(good),'n shapes',len(fp))
    r,c,i=r[good],c[good],i[good]
    h=np.array([b['top'] for b in fp])[ids[r,c]-1]-z[r,c]
    print('range',np.percentile(h,[0,2,50,95,100]))
    stats={k:np.zeros(len(r),np.int16) for k in ['air','lo','mid','hi','hard','far','supported','lower','frozen_top','sector','clear','empty_lo','seen']}
    for v in range(2,round(2*h.max()+1)):
        h0=v*.5+.25
        t=np.flatnonzero((h>=h0-.45)&(R[i]+v<sp.off[i+1]))
        a,free,dir,strong=sp.scan[R[i[t]]+v].astype('i').T
        sect=sp.cover[dir];above=h[t]-h0
        strong0=(strong>=4)&(free>=5)&(free>5*a)&(sect>=1)
        exposed=(strong0|((free>=3)&(strong>=1)&(free>2.5*a)&(sect>=2)))
        interior=exposed&(above>=.85)
        supp=(a>=3)&(a>=free*1.3)
        track=dict(air=interior,lo=interior&(h0<=7.5),mid=interior&(h0>7.5)&(above>=6),hi=interior&(above<6),hard=interior&(sect>=2),
          far=interior&(free>10),supported=supp&(above>=.85),lower=supp&(h0<=7.5),
          frozen_top=supp&(np.abs(above)<.85),sector=interior&(sect>=3),clear=exposed,empty_lo=exposed&(h0<4.5),seen=(a+free>0))
        for k,vv in track.items():stats[k][t]+=vv
    vals=dict(rc=np.c_[r,c],idx=ids[r,c],h=h,low=low[r,c],wall=walls[r,c],**stats)
    np.savez(wk/'wall.npz',**vals)
    fo=stats['air']/np.maximum(1,h*2-3.5);lo=stats['lo']/np.maximum(1,np.minimum(13,h*2-3.5));clear=fo>.45;under=(lo>.48)&(low[r,c]>1)
    for j,b in enumerate(fp):
        u=ids[r,c]==j+1
        if (clear&u).sum()+(under&u).sum()<20:continue
        print(b['id'],int(b['area']),np.round(b['high'],1),'all exposed, near grade, supported top over gap m²',np.round([np.sum(u&v)*.25 for v in [clear,under,under&~clear,under&(stats['frozen_top']>0),clear&(walls[r,c]>5),clear&(stats['supported']>=2)]],1))
if __name__=='__main__':volumes()
