// Exact vertex candidates of the overlap of two projected triangles. Includes vertical tyre facets.
#include <algorithm>
#include <cmath>
struct V{double x,y,z;};
static inline double cross(V a,V b,V p){return (b.x-a.x)*(p.y-a.y)-(b.y-a.y)*(p.x-a.x);}
static inline V mix(V a,V b,double r){return {a.x+r*(b.x-a.x),a.y+r*(b.y-a.y),a.z+r*(b.z-a.z)};}
extern "C" void closest(const V* car,int n,const V* ground,int m,double* out){
 const double e=1.e-12;
 for(int j=0;j<m;j++){
  const V* g=ground+3*j;
  double den=cross(g[0],g[1],g[2]);
  double lo=std::min({g[0].x,g[1].x,g[2].x})-e,hi=std::max({g[0].x,g[1].x,g[2].x})+e;
  double bot=std::min({g[0].y,g[1].y,g[2].y})-e,top=std::max({g[0].y,g[1].y,g[2].y})+e;
  double upper=std::max({g[0].z,g[1].z,g[2].z});
  double best=1.e10;
  for(int i=0;i<n;i++){
   const V* t=car+3*i;
   if(std::min({t[0].x,t[1].x,t[2].x})>hi || std::max({t[0].x,t[1].x,t[2].x})<lo ||
    std::min({t[0].y,t[1].y,t[2].y})>top || std::max({t[0].y,t[1].y,t[2].y})<bot ||
    std::min({t[0].z,t[1].z,t[2].z})>best+upper)continue;
   V a[12],b[12];int k=3;std::copy(t,t+3,a);
   for(int side=0;side<3 && k;side++){
    V x=g[side],y=g[(side+1)%3];int q=0;V last=a[k-1];double r=cross(x,y,last);
    for(int p=0;p<k;p++){
     double s=cross(x,y,a[p]);
     if((s>=-e)!=(r>=-e))b[q++]=mix(last,a[p],std::clamp(r/(r-s),0.,1.));
     if(s>=-e)b[q++]=a[p];
     last=a[p];r=s;
    }
    k=q;std::copy(b,b+k,a);
   }
   for(int h=0;h<k;h++){
    V p=a[h];double z=(cross(g[1],g[2],p)*g[0].z+cross(g[2],g[0],p)*g[1].z+cross(g[0],g[1],p)*g[2].z)/den;
    if(p.z-z<best){
     best=p.z-z;out[5*j+1]=p.x;out[5*j+2]=p.y;out[5*j+3]=p.z;out[5*j+4]=i;
    }
   }
  }
  out[5*j]=best;
 }
}
