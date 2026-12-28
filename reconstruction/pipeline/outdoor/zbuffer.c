/* Visibility and original perspective-correct weights at pixel centres. */
#include <stdint.h>
#include <math.h>
#include "../src/rc5/camera_clip.h"

static void draw(int j,int w,int h,int persp,ClipVertex A,ClipVertex B,ClipVertex C,
                 float *depth,int32_t *id,float *bary) {
    double x=A.x,y=A.y,z=A.z,u=B.x,v=B.y,a=B.z,s=C.x,t=C.y,b=C.z;
    double lx=fmin(x,fmin(u,s))-.5,ly=fmin(y,fmin(v,t))-.5;
    double hx=fmax(x,fmax(u,s))-.5,hy=fmax(y,fmax(v,t))-.5;
    if(lx>w-1||ly>h-1||hx<0||hy<0)return;
    int l=ceil(fmax(0,lx)),r=floor(fmin(w-1,hx)),y0=ceil(fmax(0,ly)),y1=floor(fmin(h-1,hy));
    double dx=u-x,dy=v-y,du=s-x,dv=t-y,area=dx*dv-dy*du;
    if(!isfinite(area)||fabs(area)<1e-12)return;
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
                d=1./(v1+v2+v3);v1*=d;v2*=d;v3*=d;
            }else d=z*v3+a*v1+b*v2;
            int k=iy*w+ix;
            if(!(d>0 && d<depth[k]))continue;
            depth[k]=d;
            id[k]=j;
            bary[2*k]=v3*A.b+v1*B.b+v2*C.b;
            bary[2*k+1]=v3*A.c+v1*B.c+v2*C.c;
        }
    }
}

void fill_near(int n,int w,int h,int persp,const double *p,float *depth,int32_t *id,float *bary,
               double near_z) {
    for(int j=0;j<n;++j,p+=9){
        if(p[2]>=near_z && p[5]>=near_z && p[8]>=near_z){
            draw(j,w,h,persp,(ClipVertex){p[0],p[1],p[2],0,0},
                 (ClipVertex){p[3],p[4],p[5],1,0},(ClipVertex){p[6],p[7],p[8],0,1},depth,id,bary);
        }else if(persp && (p[2]>=near_z || p[5]>=near_z || p[8]>=near_z)){
            ClipVertex v[CLIP_LIMIT];
            int count=clip_image(p,w,h,near_z,0,v);
            for(int k=2;k<count;k++)draw(j,w,h,1,v[0],v[k-1],v[k],depth,id,bary);
        }
    }
}

/* Compatibility for native callers of the original rendering API. */
void fill(int n,int w,int h,int persp,const double *p,float *depth,int32_t *id,float *bary) {
    fill_near(n,w,h,persp,p,depth,id,bary,.01);
}
