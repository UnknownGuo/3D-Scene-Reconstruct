from support import *
import support
from profiles import height,slope_test
case,j,A=runtime();U=A['U'];P=sh.from_geojson(case['roof'])
def robust(raw,wt,bound,n):
    z=raw;v,u=np.indices(wt.shape)
    # Normal distance from the nearest rim.
    dist=np.minimum.reduce([v,u,wt.shape[0]-v-1,wt.shape[1]-u-1])-3
    outer=dist<2.1/step
    for i in range(4):
        e=raw-z
        W=np.where(e>0,.5,1.)/np.sqrt(1.+(e/.18)**2)
        # Sample support is appropriate for estimating a gradual falloff on the rim.
        if scheme>=1:
            W[outer]=np.maximum(.03,wt[outer]-.35)
        if scheme>=2:
            W[outer]*=np.exp(np.clip((1.-dist[outer]*step)*(scheme-2.5),-1.,1.))
        z=project(raw,wt*W,bound,n)
    return z
support.project=robust
for ii in range(3):
    tr=U[A['fold']!=ii];X=U[A['fold']==ii];R=learn(P,tr)
    for step,prior,scheme in [(.20,.72,0),(.20,.72,1),(.20,.72,2),(.20,.72,3),(.20,.72,4),(.20,.72,5)]:
        q=envelope(P,tr,R,grade=.88,step=step,prior=prior,reg=.27,loops=125)
        e=abs(height(q,X[:,:2])-X[:,2]);print(ii,step,prior,scheme,np.percentile(e,[50,80,90,95]).round(4),'counts',sum(e>.3),'slope',slope_test(q,tr)['grade'][3:].round(4))
