#include <algorithm>
#include <cmath>
#include <cstdint>
// Each column belongs to one thread. Read only geometric, undistorted z depth.
extern "C" void score(int n, const float *xy, const int *offset, const double *cam, int w,int h,
                       const float *dep, uint16_t *state) {
  const double *C=cam+9;
  double fx=cam[12],fy=cam[13],cx=cam[14],cy=cam[15];
  #pragma omp parallel for schedule(static)
  for(int j=0;j<n;j++){
    double x=xy[3*j]-C[0], y=xy[3*j+1]-C[1], z=xy[3*j+2]-C[2];
    double X=x*cam[0]+y*cam[1]+z*cam[2],Y=x*cam[3]+y*cam[4]+z*cam[5],Z=x*cam[6]+y*cam[7]+z*cam[8];
    double dz=.5*(offset[j+1]-offset[j]-1);
    double X2=X+cam[2]*dz,Y2=Y+cam[5]*dz,Z2=Z+cam[8]*dz;
    if((Z<=0&&Z2<=0)||(X*fx+cx*Z<0&&X2*fx+cx*Z2<0)||(X*fx-(w-cx)*Z>=0&&X2*fx-(w-cx)*Z2>=0)||
      (Y*fy+cy*Z<0&&Y2*fy+cy*Z2<0)||(Y*fy-(h-cy)*Z>=0&&Y2*fy-(h-cy)*Z2>=0))continue;
    int dir=1<<(int(8+(std::atan2(y,x)*4/3.14159265359)+.5)&7);
    for(int i=offset[j];i<offset[j+1];i++,X+=.5*cam[2],Y+=.5*cam[5],Z+=.5*cam[8]) {
       if(Z<=0)continue;
       double iz=1./Z;
       int u=int(X*fx*iz+cx),v=int(Y*fy*iz+cy);
       if(u<4||u>=w-4||v<4||v>=h-4)continue;
       int pix=v*w+u;
       float d=dep[pix]; if(!(d>.3f && std::isfinite(d)))continue;
       float err=d-Z;auto s=state+i*4;
       if(std::abs(err)<std::max(.48,.0035*Z)){s[0]++;continue;}
       if(err<std::max(1.25,.009*Z))continue;
       int valid=0;
       for(int e:{-3,3,-3*w,3*w}){
         float adj=dep[pix+e];
         if(adj>Z+1.1 && std::abs(adj-d)<std::max(1.,.02*Z))valid++;
       }
       if(valid<2)continue;
       s[1]++;s[2]|=dir;if(valid==4)s[3]++;
    }
  }
}
