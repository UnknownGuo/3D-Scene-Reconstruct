#include <cmath>
#include <algorithm>
#include <cstdint>
using namespace std;
struct P{double x,y,z,h;}; // warped XY, original Z, trial height
static inline double area(const P& a,const P& b,const P& c){return (b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);}
static inline bool contains(const P&a,const P&b,const P&c,const P&v){
 return area(a,b,v)>=-1.e-12 && area(b,c,v)>=-1.e-12 && area(c,a,v)>=-1.e-12;
}
// Extrema between two piecewise-linear surfaces are at vertices of their
// overlay: old nodes, new nodes (a subset), or strict edge crossings.
extern "C" int error(int h,int w,const P* p,const int64_t* code,int n,const int* f,
                     int* owner,uint8_t* bad,double limit,double* peak){
 const int s=w+1;
 for(int i=0;i<n;++i,f+=3){
  const P &a=p[f[0]],&b=p[f[1]],&c=p[f[2]];
  const double det=area(a,b,c); if(det<=0)return -1;
  P cen={(a.x+b.x+c.x)/3,(a.y+b.y+c.y)/3,0,0};
  int x0=min({f[0]%s,f[1]%s,f[2]%s}),x1=max({f[0]%s,f[1]%s,f[2]%s});
  int y0=min({f[0]/s,f[1]/s,f[2]/s}),y1=max({f[0]/s,f[1]/s,f[2]/s});
  int ix=int((cen.x-p[0].x)*2),iy=int((cen.y-p[0].y)*2),found=-1;
  for(int y=max(0,iy-1);y<=min(h-1,iy+1)&&found<0;++y)for(int x=max(0,ix-1);x<=min(w-1,ix+1);++x){
    int l=y*s+x;
    if(contains(p[l],p[l+1],p[l+s+1],cen)){found=2*(y*w+x);break;}
    if(contains(p[l],p[l+s+1],p[l+s],cen)){found=2*(y*w+x)+1;break;}
  }
  if(found<0)return -2;
  owner[i]=found;
  if(code[found/2]<0)continue; // hard-locked insert, source triangles are kept instead
  for(auto id:{f[0],f[1],f[2]})*peak=max(*peak,abs(p[id].h-p[id].z));
  // Node-set and edge-set bounds in grid coordinates. Node motion < .5 cell
  // in either axis; include one extra old edge on all four sides.
  for(int y=max(0,y0-1);y<=min(h,y1+1);++y)for(int x=max(0,x0-1);x<=min(w,x1+1);++x){
    int v=y*s+x; const P& u=p[v];
    if(x>=x0&&x<=x1&&y>=y0&&y<=y1&&v!=f[0]&&v!=f[1]&&v!=f[2]&&contains(a,b,c,u)){
      double dz=abs((area(b,c,u)*a.h+area(c,a,u)*b.h+area(a,b,u)*c.h)/det-u.z);
      *peak=max(*peak,dz);
      if(dz>limit){for(int j=max(0,y-1);j<=min(y,h-1);++j)for(int k=max(0,x-1);k<=min(x,w-1);++k)bad[j*w+k]=1;}
    }
    for(int d:{1,s,s+1}){
      if((x==w&&d!=s)||(y==h&&d!=1))continue;
      int t=v+d;
      const P& r=p[t];
      for(int k=0;k<3;k++){
        const P &l=p[f[k]],&m=p[f[(k+1)%3]];
        double s1=area(l,m,u),s2=area(l,m,r);if(s1*s2>=0.)continue;
        double s3=area(u,r,l),s4=area(u,r,m);if(s3*s4>=0.)continue;
        double dz=abs(u.z+(r.z-u.z)*s1/(s1-s2) - (l.h+(m.h-l.h)*s3/(s3-s4)));
        *peak=max(*peak,dz);
        if(dz>limit){
            if(x<w&&y<h)bad[y*w+x]=1;
            if(d==1&&y>0)bad[(y-1)*w+x]=1;
            if(d==s&&x>0)bad[y*w+x-1]=1;
        }
      }
    }
  }
 }
 return 0;
}

// Compare all three families of original half-metre top edges. Input terrain
// and proposed coordinates are rounded to consumer precision. Test dyadic
// fractions of the proposed move; one fraction per XY column including risers.
#include <vector>
struct H3{double x,y,z;
 H3 operator-(const H3& q)const{return {x-q.x,y-q.y,z-q.z};}
 double l2()const{return x*x+y*y;}
 double dot(const H3& q)const{return x*q.x+y*q.y+z*q.z;}
 H3 cross(const H3& q)const{return {y*q.z-z*q.y,z*q.x-x*q.z,x*q.y-y*q.x};}
};
extern "C" int sharp(int h,int w,const int* tri,const H3* p,const H3* q,
                  const int* id,const uint8_t* dry,uint8_t* steep,uint8_t* mask){
 const double cos30=std::sqrt(.75), tan14=std::tan(14*M_PI/180.);int bad=0;
 auto normal=[&](const H3* t,int k){const int* f=tri+3*k;return (t[f[1]]-t[f[0]]).cross(t[f[2]]-t[f[0]]);};
 auto angle_cos=[](const H3& a,const H3& b){return a.dot(b)/std::sqrt(a.dot(a)*b.dot(b));};
 auto disable=[&](int k){for(int i=0;i<3;++i)mask[id[tri[3*k+i]]]=1;};
 auto pair=[&](int i,int j,int e,int r){
  if(!dry[j/2])return;
  const int a=tri[3*i+e],b=tri[3*i+(e+1)%3];
  if(a!=tri[3*j+(r+1)%3]||b!=tri[3*j+r])return; // separate sides of a cliff
  H3 m=normal(q,i),n=normal(q,j);
  double now=angle_cos(m,n);if(now>cos30)return;
  double old=angle_cos(normal(p,i),normal(p,j));
  if(old>cos30 || now+1.e-8<old || (q[b]-q[a]).l2()>(p[b]-p[a]).l2()+1.e-10){
   ++bad;disable(i);disable(j);
  }
 };
 for(int c=0;c<h*w;++c){
   int i=c*2;const int* v=tri+3*i;
   H3 sw=q[v[0]],se=q[v[1]],ne=q[v[2]],nw=q[v[5]];
   H3 centre=p[v[0]];centre.x+=.25;centre.y+=.25;
   auto pos=[&](H3 a,H3 b){return (b-a).cross(centre-a).z>=.00699;};
   H3 m=normal(q,i),n=normal(q,i+1);
   if(m.z<.0419||n.z<.0419||!pos(sw,se)||!pos(se,ne)||!pos(ne,nw)||!pos(nw,sw)){
      ++bad;disable(i);disable(i+1);continue;
   }
   if(!dry[c])continue;
   if(m.l2()>=tan14*tan14*m.z*m.z||n.l2()>=tan14*tan14*n.z*n.z)steep[c]=1;
   pair(i,i+1,2,0); // NE-SW inside this cell
   if(c%w<w-1)pair(i,i+3,1,2); // SE-NE vs NW-SW
   if(c>=w)pair(i,i+1-2*w,0,1); // SW-SE vs NE-NW
 }
 return bad;
}
