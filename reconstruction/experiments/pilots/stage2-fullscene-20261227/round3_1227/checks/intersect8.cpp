#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/intersections.h>
#include <cmath>
using K=CGAL::Exact_predicates_inexact_constructions_kernel;using P=K::Point_3;using T=K::Triangle_3;using S=K::Segment_3;
static P pt(const double *v){return P(v[0],v[1],v[2]);}
static T tri(const double *v){return T(pt(v),pt(v+3),pt(v+6));}
extern "C" int clash(const double *a,int n,const double *b,int m){
 for(int j=0;j<m;j++,b+=9){T t=tri(b);if(t.is_degenerate())return -1;
 if(!n){S s(pt(a),pt(a+3));if(s.is_degenerate())return -2;if(CGAL::do_intersect(s,t))return 1;continue;}
 for(int i=0;i<n;i++){T q=tri(a+9*i);if(q.is_degenerate())return -3;if(CGAL::do_overlap(q.bbox(),t.bbox())&&CGAL::do_intersect(q,t))return 1;}}
 return 0;}
