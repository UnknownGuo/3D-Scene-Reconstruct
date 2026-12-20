#include <cmath>
#include <algorithm>
#include <cstdint>
extern "C" void raster(int height, int width, int nf, const float *v, const int *f, int *id, float *zbuf){
 for(int i=0;i<nf;i++){
   auto a=v+3*f[3*i],b=v+3*f[3*i+1],c=v+3*f[3*i+2];
   if(!(a[2]>0&&b[2]>0&&c[2]>0)) continue;
   float ax=a[0],ay=a[1],bx=b[0],by=b[1],cx=c[0],cy=c[1];
   float den=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy);
   if(std::abs(den)<1.e-8) continue;
   int x0=std::max(0,(int)ceilf(std::min({ax,bx,cx})-.5f)),x1=std::min(width-1,(int)floorf(std::max({ax,bx,cx})-.5f));
   int y0=std::max(0,(int)ceilf(std::min({ay,by,cy})-.5f)),y1=std::min(height-1,(int)floorf(std::max({ay,by,cy})-.5f));
   for(int y=y0;y<=y1;++y)for(int x=x0;x<=x1;++x){
    float l0=((by-cy)*(x+.5f-cx)+(cx-bx)*(y+.5f-cy))/den,l1=((cy-ay)*(x+.5f-cx)+(ax-cx)*(y+.5f-cy))/den,l2=1-l0-l1;
    if(l0<-.00001||l1<-.00001||l2<-.00001)continue;
    int k=y*width+x;
    float dist=l0*a[2]+l1*b[2]+l2*c[2];
    if(dist<zbuf[k]){zbuf[k]=dist;id[k]=i;}
   }
 }
}
