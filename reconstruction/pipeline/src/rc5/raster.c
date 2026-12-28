#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include "camera_clip.h"

/* Evaluate a shared edge with exactly opposite signs in the adjacent fan.
 * Round both products separately even on targets with fused multiply-add. */
static inline double edge(ClipVertex a, ClipVertex b, double x, double y) {
    volatile double left = (a.x-x)*(b.y-y), right = (a.y-y)*(b.x-x);
    return left-right;
}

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
        double u=edge(b,c,x+.5,y+.5), v=edge(c,a,x+.5,y+.5), r=edge(a,b,x+.5,y+.5);
        if ((u<0 || v<0 || r<0) && (u>0 || v>0 || r>0)) continue;
        float z=(u+v+r)/(u/a.z+v/b.z+r/c.z);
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
