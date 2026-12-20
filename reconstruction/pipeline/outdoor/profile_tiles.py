"""Development measurements for large roof hypotheses. Never use disjoint audit photos."""
from tile_views import *
from roof_tools import height_field
from competition import sketch
from builders import clone
import roof_tools,evidence_tools
def profile(points,c,R,h):
    aligned=(points[:,:2]-c)@R
    X,Y=np.rint((aligned+h)*3).astype(int).T
    Z=points[:,2];im=np.zeros((Y.max()+1,X.max()+1),'u1')
    im[Y,X]=np.clip(40+(Z-np.percentile(Z,3))/(np.ptp(np.percentile(Z,[3,97]))+.01)*200,10,255)
    a,b=nd.distance_transform_edt(im==0,return_indices=True)
    im[a<3]=im[tuple(b[:,a<3])]
    cm=cv2.applyColorMap(im,cv2.COLORMAP_TURBO)[:,:,::-1].copy();cm[im==0]=[235,236,241]
    return cv2.resize(cm[::-1],None,fx=3,fy=3,interpolation=cv2.INTER_NEAREST)
def same_outline(good,p):
    c,R,w=orient(p)
    return p,c,R,w,dict(original_area=p.area,occupancy=p.area/np.prod(2*w),changed=False)
if __name__=='__main__':
    q=Scene(path_for(*sys.argv[1:3]),False)
    where=X/'checks'/q.key/sys.argv[3]
    recipe=clone(roof_tools,footprint=same_outline)
    test=clone(evidence_tools,toolset=recipe.toolset)
    for score,r,plan in load(where/'cameras.json'):
        k=r['id'];poly=sh.from_geojson(r['polygon']);c,R,h=orient(poly)
        d=data_subset(q,r);p,_=height_field(d,poly,r['bottom'],r['top']);p=p[sh.contains_xy(poly,*p[:,:2].T)]
        save(where/(k+'-roof.json'),dict(size=2*h,azimuth=R,bary=c,area=poly.area,corners=len(sh.get_coordinates(poly)),samples=len(p)))
        writepic(where/(k+'-profile.png'),profile(p,c,R,h))
        v=TileEvidence(q,r,plan);a,b=test.analyze(v)
        save(where/(k+'-baseline.json'),a)
        log(k,'base',round(a['original']['loss'],3),{n:(round(row['score'],3),row['valid'])for n,row in a['options'].items()},a['rejected'])
        del v
