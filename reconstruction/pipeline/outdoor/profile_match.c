/* Candidate search in bounded epipolar corridors. Projected poses constrain search,
 * they never count as observations. Emit mutual descriptor matches for robust
 * unmodified two-view checking. No external database or image I/O. */
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
#include <limits.h>
#include <float.h>
typedef struct { int best,next,ix; } match_t;
static inline void consider(match_t *t,int v,int ix) {
    if(v<t->best){t->next=t->best;t->best=v;t->ix=ix;}
    else if(v<t->next)t->next=v;
}
static inline int score(const uint8_t *a,const uint8_t *b) {
    int d=0;
    for(int k=0;k<128;k++){int diff=(int)a[k]-b[k];d+=diff*diff;}
    return d;
}
int corridor(int n,int m,const float *a,const float *b,const uint8_t *da,const uint8_t *db,float width,float angle,float rat,float cap,int *pairs) {
    if(n<=0||m<=0||n>60000||m>60000||width<.2f||width>20.f)return -1;
    float xmin=FLT_MAX,xmax=-FLT_MAX,ymin=FLT_MAX,ymax=-FLT_MAX;
    for(int j=0;j<m;j++){
        const float *p=b+j*4;
        xmin=fminf(xmin,p[0]);xmax=fmaxf(xmax,p[0]);ymin=fminf(ymin,p[1]);ymax=fmaxf(ymax,p[1]);
    }
    if(!isfinite(xmin+xmax+ymin+ymax)||xmax-xmin>2500.f||ymax-ymin>2500.f)return -2;
    float step=fmaxf(1.5f,width);
    int nx=1+(int)((xmax-xmin)/step),ny=1+(int)((ymax-ymin)/step);
    if(nx<1||ny<1||nx*ny>3000000)return -3;
    int *first=malloc((size_t)nx*ny*sizeof(int)),*next=malloc((size_t)m*sizeof(int));
    match_t *ma=malloc(n*sizeof(match_t)),*mb=malloc(m*sizeof(match_t));
    if(!first||!next||!ma||!mb){free(first);free(next);free(ma);free(mb);return -4;}
    for(int u=0;u<nx*ny;u++)first[u]=-1;
    for(int j=0;j<m;j++){
        int cell=(int)((b[j*4]-xmin)/step)+nx*(int)((b[j*4+1]-ymin)/step);
        next[j]=first[cell];first[cell]=j;mb[j]=(match_t){INT_MAX,INT_MAX,-1};
    }
    for(int i=0;i<n;i++){
        ma[i]=(match_t){INT_MAX,INT_MAX,-1};
        const float *p=a+i*6;
        int xlo=(int)fmaxf(0.f,floorf((fminf(p[0],p[2])-width-xmin)/step));
        int xhi=(int)fminf((float)nx-1,floorf((fmaxf(p[0],p[2])+width-xmin)/step));
        int ylo=(int)fmaxf(0.f,floorf((fminf(p[1],p[3])-width-ymin)/step));
        int yhi=(int)fminf((float)ny-1,floorf((fmaxf(p[1],p[3])+width-ymin)/step));
        const float x=p[2]-p[0],y=p[3]-p[1],den=1.f/(x*x+y*y+1.e-9f);
        for(int r=ylo;r<=yhi;r++)for(int c=xlo;c<=xhi;c++){
            for(int j=first[r*nx+c];j>=0;j=next[j]){
                const float *q=b+j*4;
                if(fabsf(q[3]-p[5])>.61f)continue;
                float ad=fabsf(q[2]-p[4]);
                if(ad>angle && ad<6.28318530718f-angle)continue;
                float dx=q[0]-p[0],dy=q[1]-p[1],u=(dx*x+dy*y)*den;
                u=fmaxf(0.f,fminf(1.f,u));dx-=x*u;dy-=y*u;
                if(dx*dx+dy*dy>width*width)continue;
                int d=score(da+128*i,db+128*j);consider(ma+i,d,j);consider(mb+j,d,i);
            }
        }
    }
    int count=0;
    for(int i=0;i<n;i++){
        int j=ma[i].ix;
        if(j<0||mb[j].ix!=i||ma[i].best>(int)(cap*cap*512.f*512.f))continue;
        if(ma[i].next==INT_MAX||mb[j].next==INT_MAX)continue;
        if(ma[i].best>=rat*rat*ma[i].next||mb[j].best>=rat*rat*mb[j].next)continue;
        pairs[2*count]=i;pairs[2*count+1]=j;count++;
    }
    free(first);free(next);free(ma);free(mb);return count;
}
