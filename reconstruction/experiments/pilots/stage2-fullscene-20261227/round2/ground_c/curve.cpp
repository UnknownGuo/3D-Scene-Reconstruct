// Coordinate descent on shared wet/dry breaklines. Pressure on a corner is
// permitted to slide tangentially, not only to shrink toward its old cell.
#include "measure.cpp"
#include <vector>
#include <array>
using IJ=std::array<int,2>;
struct Turn { int n=0; double s=0.,e=0.; };
extern "C" int curve(int h,int w,const int* tri,const H3* p,H3* q,const int* id,const uint8_t* dry,const int* idx,int N,const int* pairs,const double* grad){
 int W=w+1,nn=(h+1)*W,moves=0;
 vector<uint8_t> block(nn);vector<vector<int>> vert(nn);for(int i=0;i<6*h*w;i++){
   int a=tri[i]; auto& r=vert[id[a]]; if(find(r.begin(),r.end(),a)==r.end())r.push_back(a);
 }
 auto at=[&](int j){return q[vert[j][0]];};
 auto adj=[&](int j,int k){return pairs+10*j+2*k;};
 const double pi=acos(-1.);
 for(int pass=0;pass<4;pass++)for(int zz=0;zz<N;zz++){
   int j=idx[pass%2?N-1-zz:zz],y=j/W,x=j%W;
   if(x<2||x>w-2||y<2||y>h-2)continue;
   int st[96];uint8_t drylocal[16],steep[16]={};
   for(int a=0;a<16;a++){
    int c=(y-2+a/4)*w+x-2+a%4;drylocal[a]=dry[c];for(int i=0;i<6;++i)st[6*a+i]=tri[6*c+i];
   }
   H3 origin=p[vert[j][0]],ini=at(j),pick=ini;
   auto set=[&](H3 d){for(int t:vert[j]){q[t].x=d.x;q[t].y=d.y;}};
   int star[5][5]={},nr[5]={};double tx=0,ty=0,wt=0;
   for(int k=0;k<5;++k){auto pa=adj(j,k);if(pa[0]<0)continue;
     auto a=at(pa[0]),b=at(pa[1]);double m=1./(1+k);tx+=m*.5*(a.x+b.x);ty+=m*.5*(a.y+b.y);wt+=m;
     star[k][nr[k]++]=j;for(int i=0;i<2;++i)if(adj(pa[i],k)[0]>=0)star[k][nr[k]++]=pa[i];
   }
   if(wt==0)continue;
   auto turns=[&](int k){Turn t;for(int i=0;i<nr[k];i++){
     int l=star[k][i];auto edge=adj(l,k);auto a=at(edge[0])-at(l), b=at(edge[1])-at(l);
     double phi=atan2(abs(a.x*b.y-a.y*b.x),-(a.x*b.x+a.y*b.y));t.s+=phi;t.n+=phi>=pi*75/180;t.e+=phi*phi;
   }return t;};
   Turn old[5];double cost0=0;for(int k=0;k<5;k++){old[k]=turns(k);cost0+=(old[k].e+.5*old[k].n)/(1+k);}
   if(cost0<.0001)continue;
   double vx=tx/wt-ini.x,vy=ty/wt-ini.y,L=hypot(vx,vy);if(L<.0001)continue;
   double best=cost0;for(int a: {0,-1,1,-2,2,-3,3,-4,4})for(double ratio:{1.,.55,.22}){
    double c=cos(a*pi/8),s=sin(a*pi/8);double dx=ini.x-origin.x+(c*vx-s*vy)*ratio,dy=ini.y-origin.y+(s*vx+c*vy)*ratio;
    double gx=grad[2*j],gy=grad[2*j+1],den=gx*gx+gy*gy;
    if(den>1.e-14){double a0=ini.x-origin.x,b0=ini.y-origin.y;
      double ax=-gy/sqrt(den),ay=gx/sqrt(den);double t0=ax*a0+ay*b0;
      double rad=sqrt(max(0.,.204*.204-a0*a0-b0*b0+t0*t0));double dt=clamp(dx*ax+dy*ay,-rad,rad)-t0;
      dx=a0+dt*ax;dy=b0+dt*ay;}
    double scale=.204/max(.204,hypot(dx,dy));// Project dry updates onto the tangent of the smoothed sheet. Never move Z at a grade break.
    H3 loc={(float)(origin.x+dx*scale),(float)(origin.y+dy*scale),ini.z};
    double hx=grad[2*j],hy=grad[2*j+1],dz=hx*(loc.x-ini.x)+hy*(loc.y-ini.y);if(abs(dz)>1.e-7)continue;set(loc);
    bool ok=true;double score=0;for(int k=0;k<5;k++){
     Turn now=turns(k);if(now.n>old[k].n||now.s>old[k].s+1.e-10){ok=false;break;}
     score+=(now.e+.5*now.n)/(1+k);
    }
    if(!ok||score>=best-1.e-6)continue;
    if(sharp(4,4,st,p,q,id,drylocal,steep,block.data())!=0)continue;
    best=score;pick=loc;
   }set(pick);moves+=(best<cost0);
 }
 return moves;
}