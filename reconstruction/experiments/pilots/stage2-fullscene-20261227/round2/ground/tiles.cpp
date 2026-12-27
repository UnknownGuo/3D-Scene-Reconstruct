// Index triangle AABBs in world metres, including vertical faces. No centroid-only search.
#include <vector>
#include <cmath>
#include <algorithm>
#include <limits>
using namespace std;
struct V{float x,y,z;};
struct F{int a,b,c;};
struct Box{double l,b,r,t;};
struct Grid{
 int w,h,n;float x0,y0;
 const V* v;const F* f;
 vector<vector<int>> idx;
 vector<Box> boxes;
 static constexpr double TILE=3.0;
 int X(double x)const{return clamp((int)floor((x-x0)/TILE),0,w-1);}
 int Y(double y)const{return clamp((int)floor((y-y0)/TILE),0,h-1);}
 Grid(int nf,const V* vert,const F* face,const double* bounds):n(nf),v(vert),f(face){
  x0=bounds[0];y0=bounds[1];w=int((bounds[2]-x0)/TILE)+1;h=int((bounds[3]-y0)/TILE)+1;
  idx.resize(w*h);boxes.reserve(nf);
  for(int i=0;i<n;++i){
   auto a=v[f[i].a],b=v[f[i].b],c=v[f[i].c];
   Box r={min({a.x,b.x,c.x}),min({a.y,b.y,c.y}),max({a.x,b.x,c.x}),max({a.y,b.y,c.y})};
   boxes.push_back(r);
   for(int y=Y(r.b);y<=Y(r.t);++y)for(int x=X(r.l);x<=X(r.r);++x)idx[y*w+x].push_back(i);
  }
 }
 int subset(const Box& r,int cap,int* out)const{
  int n=0;
  for(int y=Y(r.b);y<=Y(r.t);++y)for(int x=X(r.l);x<=X(r.r);++x)for(auto i:idx[y*w+x]){
    const auto& b=boxes[i]; if(b.l>r.r||b.b>r.t||b.r<r.l||b.t<r.b)continue;
    if(x!=X(max(r.l,b.l))||y!=Y(max(r.b,b.b)))continue;
    if(n<cap)out[n]=i;
    ++n;
  }
  return n;
 }
 int point(double x,double y,double& z,int low)const{
   int id=-1; z=numeric_limits<double>::quiet_NaN();
   for(auto i:idx[Y(y)*w+X(x)]){
     auto& box=boxes[i];if(x<box.l||x>box.r||y<box.b||y>box.t)continue;
     auto a=v[f[i].a],b=v[f[i].b],c=v[f[i].c];
     double u=(double)b.x-a.x,v0=(double)b.y-a.y,r=(double)c.x-a.x,s=(double)c.y-a.y,d=u*s-v0*r;
     if(d<=0.)continue;
     double p=((x-a.x)*s-(y-a.y)*r)/d,q=((y-a.y)*u-(x-a.x)*v0)/d;
     if(p>=-1e-10 && q>=-1e-10 && p+q<=1.+1e-10){
      double t=a.z+p*((double)b.z-a.z)+q*((double)c.z-a.z);
      if(id==-1||(low?t<z:t>z)){id=i;z=t;}
     }
   }
   return id;
 }
};
extern "C" Grid* create_grid(int n,const V* v,const F* f,const double* b){try{return new Grid(n,v,f,b);}catch(...){return nullptr;}}
extern "C" void drop_grid(Grid* p){delete p;}
extern "C" int box_query(const Grid* p,const Box* b,int cap,int* out){return p->subset(*b,cap,out);}
extern "C" void query(const Grid* p,int n,const double* xy,int low,double* z,int* ids){
 for(int i=0;i<n;++i)ids[i]=p->point(xy[2*i],xy[2*i+1],z[i],low);
}
