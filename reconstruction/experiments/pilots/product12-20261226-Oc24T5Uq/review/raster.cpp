// Orthographic visibility over exported triangle indices, for report images only.
#include <cstdint>
#include <cmath>
#include <algorithm>
extern "C" void render(int w,int h,int nf,const double* p,const int32_t* f,float* z,int32_t* hit) {
    std::fill_n(z,w*h,-1e25f);
    std::fill_n(hit,w*h,-1);
    for(int i=0;i<nf;i++){
        const auto a=p+3*f[i*3],b=p+3*f[i*3+1],c=p+3*f[i*3+2];
        double ax=a[0], ay=a[1],bx=b[0]-ax,by=b[1]-ay,cx=c[0]-ax,cy=c[1]-ay,den=bx*cy-by*cx;
        if(std::abs(den)<1.e-12)continue;
        auto minx=std::max(0,(int)std::floor(std::min({ax,b[0],c[0]})));
        auto miny=std::max(0,(int)std::floor(std::min({ay,b[1],c[1]})));
        auto maxx=std::min(w-1,(int)std::ceil(std::max({ax,b[0],c[0]})));
        auto maxy=std::min(h-1,(int)std::ceil(std::max({ay,b[1],c[1]})));
        for(int y=miny;y<=maxy;y++)
            for(int x=minx;x<=maxx;x++){
                double u=((x+.5-ax)*cy-(y+.5-ay)*cx)/den;
                double v=(bx*(y+.5-ay)-by*(x+.5-ax))/den;
                if(u< -1e-9||v< -1e-9||u+v>1+1e-9) continue;
                int k=y*w+x;
                double t=(1.-u-v)*a[2]+u*b[2]+v*c[2];
                if(t>z[k]){z[k]=t;hit[k]=i;}
            }
    }
}
