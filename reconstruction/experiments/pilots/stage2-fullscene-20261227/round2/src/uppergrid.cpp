// Conservative upper/lower bounds on z by clipping whole projected triangles to each touched cell.
#include <algorithm>
#include <cmath>
#include <cstdint>
using namespace std;
struct Vec {double q[3];};
int clip(const Vec *p,int n,Vec *out,int k,double a,int s){
 int j=0;
 for(int i=0;i<n;++i){const Vec &v=p[i],&w=p[(i+1)%n]; double l=s*(v.q[k]-a),r=s*(w.q[k]-a);
 if(l>=0)out[j++]=v;
 if((l>0&&r<0)||(l<0&&r>0)) {Vec c; for(int t=0;t<3;++t)c.q[t]=v.q[t]+(w.q[t]-v.q[t])*(l/(l-r));out[j++]=c;}
 }return j;
}
extern "C" void ranges(const Vec* v, const int32_t *f, int nf, const double *origin,int ny,int nx,double step,double* lo,double* hi){
 for(int i=0;i<nf;i++){
  Vec tri[3]={v[f[3*i]],v[f[3*i+1]],v[f[3*i+2]]}; int start[2],finish[2];
  for(int k=0;k<2;++k){double a=tri[0].q[k],b=tri[1].q[k],c=tri[2].q[k]; start[k]=max(0,(int)floor((min({a,b,c})-origin[k])/step-1e-9));finish[k]=min((k?ny:nx)-1,(int)floor((max({a,b,c})-origin[k])/step+1e-9));}
  for(int y=start[1];y<=finish[1];++y){Vec u[16],w[16],b[16]; double sy=origin[1]+y*step;int n=clip(tri,3,u,1,sy,1);n=clip(u,n,b,1,sy+step,-1);
   for(int x=start[0];x<=finish[0];++x){double sx=origin[0]+x*step;int m=clip(b,n,u,0,sx,1);m=clip(u,m,w,0,sx+step,-1);int t=y*nx+x;
    for(int j=0;j<m;++j){lo[t]=min(lo[t],w[j].q[2]);hi[t]=max(hi[t],w[j].q[2]);}
   }
  }
 }
}
