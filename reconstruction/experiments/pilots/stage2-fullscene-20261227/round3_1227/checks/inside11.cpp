#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/intersections.h>
using K=CGAL::Exact_predicates_inexact_constructions_kernel;
using P=K::Point_3; using T=K::Triangle_3; using S=K::Segment_3; using R=K::Ray_3;
static P point(const double*v){return P(v[0],v[1],v[2]);}
// Only called for connected components after excluding surface intersection.
extern "C" int inbody(const double*x,const double*q,int n){
 if(n<=0)return -3; P p=point(x);
 for(int k=1;k<=37;k++){
   R ray(p,K::Vector_3(1+3*k,37+k*k,139+13*k*k*k));bool clean=true;int hits=0;
   for(int i=0;i<n;i++){const double*y=q+9*i;P a=point(y),b=point(y+3),c=point(y+6);T t(a,b,c);if(t.is_degenerate())return -2;
    if(!CGAL::do_intersect(ray,t))continue;
    if(t.has_on(p))return -1;
    if(CGAL::do_intersect(ray,S(a,b)) || CGAL::do_intersect(ray,S(b,c)) || CGAL::do_intersect(ray,S(c,a))){clean=false;break;}hits++;
   }
   if(clean)return hits%2;
 }return -4;
}
