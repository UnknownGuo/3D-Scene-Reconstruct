#include <cmath>
#include <algorithm>
#include <cstdint>
// Same fixed original 0.5 m centres for the unaltered D5 and each experiment.
extern "C" void cover(int w,int h,double x0,double y0,int count,const double *v,const int *f,const unsigned char *mat,int* out){
 for(int i=0;i<count;i++){
  auto a=v+3*f[3*i],b=v+3*f[3*i+1],c=v+3*f[3*i+2];double u=b[0]-a[0],s=b[1]-a[1],t=c[0]-a[0],p=c[1]-a[1],D=u*p-s*t;
  if(D<=0)continue;
  int l=std::max(0,(int)std::ceil(2*(std::min({a[0],b[0],c[0]})-x0)-.50000001)),r=std::min(w-1,(int)std::floor(2*(std::max({a[0],b[0],c[0]})-x0)-.49999999));
  int lo=std::max(0,(int)std::ceil(2*(std::min({a[1],b[1],c[1]})-y0)-.50000001)),hi=std::min(h-1,(int)std::floor(2*(std::max({a[1],b[1],c[1]})-y0)-.49999999));
  for(int y=lo;y<=hi;y++)for(int x=l;x<=r;x++){
   double X=x0+(x+.5)*.5-a[0],Y=y0+(y+.5)*.5-a[1],L=p*X-t*Y,M=u*Y-s*X;
   if(L>=-1.e-10&&M>=-1.e-10&&L+M<=D+1.e-10)out[y*w+x]|=1<<mat[i];
  }
 }
}
