/* Visibility, perspective-correct barycentric coordinates at (column+.5,row+.5).
   Triangles touching the near plane are deliberately omitted, never mirrored. */
#include <stdint.h>
#include <math.h>
static double min3(double x,double y,double z){return fmin(x,fmin(y,z));}
static double max3(double x,double y,double z){return fmax(x,fmax(y,z));}
void fill(int n,int w,int h,int persp,const double* p, float* depth,int32_t* id,float* bary){
 for(int j=0;j<n;++j,p+=9){
  double x=p[0],y=p[1],z=p[2],u=p[3],v=p[4],a=p[5],s=p[6],t=p[7],b=p[8];
  if(z<0.01||a<0.01||b<0.01)continue;
  double lx=min3(x,u,s)-.5,ly=min3(y,v,t)-.5,hx=max3(x,u,s)-.5,hy=max3(y,v,t)-.5;
  if(lx>w-1||ly>h-1||hx<0||hy<0)continue;
  int l=ceil(fmax(0,lx)),r=floor(fmin(w-1,hx)),y0=ceil(fmax(0,ly)),y1=floor(fmin(h-1,hy));
  double dx=u-x,dy=v-y,du=s-x,dv=t-y,area=dx*dv-dy*du;
  if(fabs(area)<1e-12)continue;
  double g=1./area;
  for(int iy=y0;iy<=y1;iy++){
   double v0=iy+.5-y;
   for(int ix=l;ix<=r;ix++){
    double u0=ix+.5-x;
    double v1=(dv*u0-du*v0)*g,v2=(dx*v0-dy*u0)*g,v3=1.-v1-v2;
    if(v1< -1e-8||v2< -1e-8||v3< -1e-8)continue;
    double d;
    if(persp){
     v1/=a;v2/=b;v3/=z;
     d=1./(v1+v2+v3);v1*=d;v2*=d;
    }else d=z*v3+a*v1+b*v2;
    int k=iy*w+ix;
    if(d>=depth[k])continue;
    depth[k]=d;id[k]=j;bary[2*k]=v1;bary[2*k+1]=v2;
   }
  }
 }
}
