"""Choose one whole-block axonometric view. All saved workspaces share the same view."""
from basis import *
def choose(s):
    root=target(s);a=np.load(root/'land.npz')
    items=[q for q in load(root/'inventory.json') if q['status']!='candidate']
    buildings=[q for q in items if q['cls']=='building']
    centers={k:np.array([[*q['center'],q['top']] for q in items if q['cls']==k]).reshape(-1,3) for k in ['tree','vehicle','building']}
    take=(a['src']>0)&(a['cls']==2)
    roads=np.c_[cellxy(take,np.zeros(2)),a['h'][take]][::13]
    centers['road']=roads
    H,W=a['h'].shape
    ground=np.c_[cellxy(a['src']>0,np.zeros(2)),a['h'][a['src']>0]][::16]
    X=np.vstack([ground,centers['building'],[[0,0,0],[W/2,0,0],[0,H/2,0],[W/2,H/2,0]]])
    def score(ang,el):
        a0=np.radians(ang);t=np.radians(el);direction=np.array([np.sin(a0),-np.cos(a0)])
        back=direction/np.tan(t)
        B=np.array([[np.cos(a0),np.sin(a0),0],[-np.sin(a0)*np.sin(t),np.cos(a0)*np.sin(t),np.cos(t)]])
        width,height=np.ptp(X@B.T,axis=0)
        # Use a depth-ordered 0.5 m raster of extruded building silhouettes for ranking only.
        def screen(x):
            return np.rint((x@B.T+450)*2).astype('i')
        coverage=np.zeros((1800,1800),'i')
        uid={q['id']:i+1 for i,q in enumerate(buildings)}
        depths=np.r_[direction*np.cos(t),np.sin(t)]
        bdepth=np.array([np.r_[q['center'],.5*(q['bottom']+q['top'])]@depths for q in buildings])
        top_area={}
        for j in np.argsort(bdepth):
            q=buildings[j];poly=sh.from_geojson(q['polygon'])
            xy=np.array(poly.exterior.coords)
            rear=screen(np.c_[xy,np.full(len(xy),q['bottom'])])
            roof=screen(np.c_[xy,np.full(len(xy),q['top'])])
            cv2.fillConvexPoly(coverage,cv2.convexHull(np.concatenate([rear,roof])),int(j+1))
            top_area[j]=abs(cv2.contourArea(cv2.convexHull(np.concatenate([rear,roof]))))
        counts=np.bincount(coverage.ravel(),minlength=len(buildings)+1)
        frac=[min(1,counts[j+1]/max(1.,top_area[j])) for j,q in enumerate(buildings) if q['top']-q['bottom']>15 and not q['clipped']]
        buildings_clear=float(np.mean(frac)) if frac else 1.
        scores={}
        for k in ['vehicle','tree','road']:
            pts=centers[k];points=screen(pts);i=coverage[tuple(points.T[::-1])]-1
            hits=np.where(i>=0,pts@depths<=bdepth[i],False) if len(bdepth) else np.zeros(len(pts))
            scores[k]=1.-hits.mean() if len(hits) else 1.
        framing=min(1.,width/(height*1.53))
        orientation=np.mean([abs(np.sin(2*(np.arctan2(*(np.diff(np.array(sh.from_geojson(q['polygon']).minimum_rotated_rectangle.exterior.coords),axis=0)[0][::-1]))-a0))) for q in buildings]) if buildings else .80
        value=.20*scores['vehicle']+.13*scores['tree']+.10*scores['road']+.17*buildings_clear+.09*(min(frac) if frac else 1.)+.16*framing+.075*orientation-.0045*abs(el-52)
        return dict(bearing=ang,elevation=el,score=value,framing=framing,building=buildings_clear,**scores)
    rows=[score(angle,el) for angle in range(-178,180,6) for el in [48,52,56,60]]
    picked=sorted(rows,key=lambda q:-q['score'])[0]
    save(root/'camera.json',dict(chosen=picked,alternatives=rows));print(s,picked,flush=True)
if __name__=='__main__':
    for s in get_sites():choose(s)
