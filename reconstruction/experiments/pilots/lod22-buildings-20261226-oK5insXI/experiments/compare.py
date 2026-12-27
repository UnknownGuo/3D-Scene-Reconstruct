from support import *
import support
from profiles import height,slope_test
case,j,A=runtime();U=A['U'];P=sh.from_geojson(case['roof'])
def robust(raw,wt,bound,n):
    z=raw
    for i in range(5):
        e=raw-z
        W=np.where(e>0,skew,1.)/np.sqrt(1+(e/.145)**2)
        # Keep symmetric weights near the well-supported level rim and in the gutter.
        if rim_balance:W[outer]=1.
        z=project(raw,wt*W,bound,n)
    return z
support.project=robust
for ii in range(3):
    tr=U[A['fold']!=ii];X=U[A['fold']==ii];R=learn(P,tr)
    for step,prior,skew,rim_balance in [(.20,.94,.50,False),(.20,.94,.50,True),(.16,.87,.5,True),(.16,.87,.5,False),(.16,.74,.35,False)]:
        nx,ny=np.ceil(np.array(R['extent'])/step).astype(int)+7
        v,u=np.indices((ny,nx))
        outer=np.minimum.reduce([v,u,ny-v-1,nx-u-1])<3+2.25/step
        q=envelope(P,tr,R,grade=.88,step=step,prior=prior,reg=.22,loops=90)
        e=abs(height(q,X[:,:2])-X[:,2]);print(ii,step,prior,skew,rim_balance,np.percentile(e,[50,80,90,95]).round(4),'counts',sum(e>.3),'slope',slope_test(q,tr)['grade'][3:].round(4))
