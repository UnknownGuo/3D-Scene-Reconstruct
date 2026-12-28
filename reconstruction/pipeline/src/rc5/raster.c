#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include "camera_clip.h"

static void draw(ClipVertex a, ClipVertex b, ClipVertex c, int w, int h,
                 const unsigned char *color, float *depth, unsigned char *image) {
    double det=(b.y-c.y)*(a.x-c.x)+(c.x-b.x)*(a.y-c.y);
    if (!isfinite(det) || fabs(det)<1e-8) return;
    double lx=fmin(a.x,fmin(b.x,c.x)), hx=fmax(a.x,fmax(b.x,c.x));
    double ly=fmin(a.y,fmin(b.y,c.y)), hy=fmax(a.y,fmax(b.y,c.y));
    if (lx>=w || ly>=h || hx<0 || hy<0) return;
    int x0=fmax(0,floor(lx)), x1=fmin(w,ceil(hx));
    int y0=fmax(0,floor(ly)), y1=fmin(h,ceil(hy));
    for(int y=y0;y<y1;y++) for(int x=x0;x<x1;x++){
        double u=((b.y-c.y)*(x+.5-c.x)+(c.x-b.x)*(y+.5-c.y))/det;
        double v=((c.y-a.y)*(x+.5-c.x)+(a.x-c.x)*(y+.5-c.y))/det;
        if (u<0 || v<0 || u+v>1) continue;
        float z=1./(u/a.z+v/b.z+(1-u-v)/c.z);
        size_t j=(size_t)y*w+x;
        if(z>0 && z<depth[j]) {
            depth[j]=z;
            for(int k=0;k<3;k++) image[3*j+k]=color[k];
        }
    }
}

static void render(int n,int w,int h,const double *p,const unsigned char *color,
                   float *depth,unsigned char *image,int homogeneous) {
    for(int i=0;i<n;i++,p+=9,color+=3) {
        if (p[2]<=0 && p[5]<=0 && p[8]<=0) continue;
        ClipVertex v[CLIP_LIMIT];
        int count=3;
        if (p[2]>0 && p[5]>0 && p[8]>0) {
            for (int k=0;k<3;k++) {
                const double *a=p+3*k;
                double s=homogeneous ? a[2] : 1.;
                v[k]=(ClipVertex){a[0]/s,a[1]/s,a[2],0,0};
            }
        } else {
            count=clip_image(p,w,h,0,homogeneous,v);
        }
        for (int k=2;k<count;k++) draw(v[0],v[k-1],v[k],w,h,color,depth,image);
    }
}

/* Retain the entry point used by existing projected/orthographic callers. */
void raster(int n,int w,int h,const double *p,const unsigned char *color,
            float *depth,unsigned char *image) {
    render(n,w,h,p,color,depth,image,0);
}

void raster_camera(int n,int w,int h,const double *p,const unsigned char *color,
                   float *depth,unsigned char *image) {
    render(n,w,h,p,color,depth,image,1);
}
