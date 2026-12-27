from support import *
import support
from profiles import height,slope_test
case,j,A=runtime();U=A['U'];P=sh.from_geojson(case['roof'])
def robust(raw,wt,bound,n):
    z=raw
    v,u=np.indices(wt.shape)
    vertical=(np.minimum.reduce([v,u,wt.shape[0]-v-1,wt.shape[1]-u-1])-3)*step
    # Give the curb its own 1D training profile. Fit the rest from the structural prediction.
    for i in range(4):
        e=raw-z
        W=np.where(e>0,skew,1.)/np.sqrt(1.+(e/.16)**2)
        z=project(raw,wt*W,bound,n)
    return z
support.project=robust
for ii in range(3):
    tr=U[A['fold']!=ii];X=U[A['fold']==ii];R=learn(P,tr)
    for step,prior,skew,reg in [(.25,.65,.5,.35),(.2,.66,.5,.35),(.2,.65,.5,.5),(.2,.85,.5,.45),(.25,.85,.5,.55),(.2,.7,.5,.75),(.2,.75,.65,.45)]:
        q=envelope(P,tr,R,grade=.88,step=step,prior=prior,reg=reg,loops=120)
        e=abs(height(q,X[:,:2])-X[:,2]);ee=abs(height(q,tr[:,:2])-tr[:,2]);print(ii,step,prior,skew,reg,round(np.percentile(ee,90),4),np.percentile(e,[50,80,90,95]).round(4),'slope',slope_test(q,tr)['grade'][3:].round(4))
