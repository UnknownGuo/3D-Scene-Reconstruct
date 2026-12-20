#include <math.h>
#include <stdint.h>
void raster(int n,int w,int h,const double *ptr,const unsigned char *colors,float *depth,unsigned char *image) {
 for(int i=0;i<n;i++){
 const double *a=ptr+i*9,*b=a+3,*c=b+3;
 if(a[2]<=0 || b[2]<=0 || c[2]<=0)continue;
 double det=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1]);
 if(fabs(det)<1e-8)continue;
 int x0=fmax(0,floor(fmin(a[0],fmin(b[0],c[0])))),x1=fmin(w,ceil(fmax(a[0],fmax(b[0],c[0]))));
 int y0=fmax(0,floor(fmin(a[1],fmin(b[1],c[1])))),y1=fmin(h,ceil(fmax(a[1],fmax(b[1],c[1]))));
 for(int y=y0;y<y1;y++) for(int x=x0;x<x1;x++){
 double u=((b[1]-c[1])*(x+.5-c[0])+(c[0]-b[0])*(y+.5-c[1]))/det;
 double v=((c[1]-a[1])*(x+.5-c[0])+(a[0]-c[0])*(y+.5-c[1]))/det;
 if(u<0 || v<0 || u+v>1) continue;
 float z=1./(u/a[2]+v/b[2]+(1-u-v)/c[2]);
 int j=y*w+x;
 if(z<depth[j]) {depth[j]=z;for(int k=0;k<3;k++)image[3*j+k]=colors[3*i+k];}
 }
 }
}
