// Exact-predicate tests. All vertices in meters; object surfaces preserve shared topology.
#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Surface_mesh.h>
#include <CGAL/Polygon_mesh_processing/self_intersections.h>
#include <CGAL/Polygon_mesh_processing/manifoldness.h>
#include <CGAL/intersections.h>
#include <vector>
#include <array>
#include <algorithm>
#include <limits>
using K=CGAL::Exact_predicates_inexact_constructions_kernel;
using P=K::Point_3;
using T=K::Triangle_3;
using M=CGAL::Surface_mesh<P>;
namespace PMP=CGAL::Polygon_mesh_processing;
static inline P point(const double*x){return P(x[0],x[1],x[2]);}
extern "C" int verify(const double*v,int n,const int*f,int m){
 try{
 M mesh;
 for(int i=0;i<n;i++)mesh.add_vertex(point(v+3*i));
 for(int i=0;i<m;i++){
  int a=f[3*i],b=f[3*i+1],c=f[3*i+2];
  if(CGAL::collinear(point(v+3*a),point(v+3*b),point(v+3*c)))return 1;
  if(mesh.add_face(M::Vertex_index(a),M::Vertex_index(b),M::Vertex_index(c))==M::null_face())return 2;
 }
 if(!CGAL::is_closed(mesh))return 3;
 std::vector<M::Halfedge_index> bad;
 PMP::non_manifold_vertices(mesh,std::back_inserter(bad));
 if(!bad.empty())return 4;
 if(PMP::does_self_intersect(mesh))return 5;
 return 0;
 }catch(...){return 9;}
}
struct facet{
 T tri;
 double x,y,z,X,Y,Z;
 facet(const double* a):tri(point(a),point(a+3),point(a+6)){
 x=std::min({a[0],a[3],a[6]});X=std::max({a[0],a[3],a[6]});
 y=std::min({a[1],a[4],a[7]});Y=std::max({a[1],a[4],a[7]});
 z=std::min({a[2],a[5],a[8]});Z=std::max({a[2],a[5],a[8]});}
};
extern "C" int hit(const double*a,int n,const double*b,int m){
 try{
 std::vector<facet> obj;
 for(int j=0;j<m;j++){facet k(b+j*9);if(!k.tri.is_degenerate())obj.push_back(k);}
 for(int i=0;i<n;i++){
  facet f(a+9*i);if(f.tri.is_degenerate())continue;
  for(auto&g:obj){
   if(f.X<g.x||f.x>g.X||f.Y<g.y||f.y>g.Y||f.Z<g.z||f.z>g.Z)continue;
   if(CGAL::do_intersect(f.tri,g.tri))return 1;
  }
 }
 return 0;
 }catch(...){return -1;}
}
