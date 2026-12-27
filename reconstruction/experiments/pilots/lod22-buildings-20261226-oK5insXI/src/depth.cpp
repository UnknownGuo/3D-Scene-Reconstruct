// Perspective-correct z buffer. Inputs are projected continuous pixel coordinates with centers at integers.
#include <algorithm>
#include <cmath>
#include <cstdint>
extern "C" void raster(int w,int h,int n,const double* vertices,const int* faces,float* out,int* ids){
    for(int t=0;t<n;++t){
        auto A=vertices+3*faces[t*3],B=vertices+3*faces[t*3+1],C=vertices+3*faces[t*3+2];
        if(std::min({A[2],B[2],C[2]})<0.05) continue;
        double x1=B[0]-A[0],x2=C[0]-A[0],y1=B[1]-A[1],y2=C[1]-A[1];
        double det=x1*y2-x2*y1;
        if(std::abs(det)<1e-9)continue;
        int xmin=std::max(0,int(std::ceil(std::min({A[0],B[0],C[0]}))));
        int xmax=std::min(w-1,int(std::floor(std::max({A[0],B[0],C[0]}))));
        int ymin=std::max(0,int(std::ceil(std::min({A[1],B[1],C[1]}))));
        int ymax=std::min(h-1,int(std::floor(std::max({A[1],B[1],C[1]}))));
        for(int j=ymin;j<=ymax;++j){
            for(int i=xmin;i<=xmax;++i){
                double x=i-A[0],y=j-A[1];
                double u=(x*y2-y*x2)/det,v=(y*x1-x*y1)/det,r=1-u-v;
                if(u<-1e-9||v<-1e-9||r<-1e-9) continue;
                double z=1./(r/A[2]+u/B[2]+v/C[2]);
                int q=j*w+i;
                if(z<out[q]) {out[q]=float(z);ids[q]=t;}
            }
        }
    }
}
