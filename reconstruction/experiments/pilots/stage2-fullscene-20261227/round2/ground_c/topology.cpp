// The terrain is a single orientable surface with a rectangular outer boundary.
#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Surface_mesh.h>
#include <CGAL/Polygon_mesh_processing/self_intersections.h>
#include <CGAL/Polygon_mesh_processing/manifoldness.h>
#include <CGAL/Polygon_mesh_processing/connected_components.h>
#include <vector>
using K=CGAL::Exact_predicates_inexact_constructions_kernel;
using M=CGAL::Surface_mesh<K::Point_3>;
namespace PMP=CGAL::Polygon_mesh_processing;
extern "C" int topology(int nv,const float* v,int nf,const int* f){
 try{
   M m;m.reserve(nv,(3*nf)/2+nv/20+20,nf);
   for(int i=0;i<nv;++i)m.add_vertex({v[i*3],v[i*3+1],v[i*3+2]});
   for(int i=0;i<nf;++i,f+=3){
    M::Vertex_index a(f[0]),b(f[1]),c(f[2]);
    if(CGAL::collinear(m.point(a),m.point(b),m.point(c)))return -1;
    if(m.add_face(a,b,c)==M::null_face())return -2;
   }
   if(!CGAL::is_valid_polygon_mesh(m))return -3;
   std::vector<M::Halfedge_index> bad;
   PMP::non_manifold_vertices(m,std::back_inserter(bad)); if(!bad.empty())return -4;
   auto cc=m.add_property_map<M::Face_index,int>("f:cc",-1).first;
   if(PMP::connected_components(m,cc)!=1)return -5;
   if(PMP::does_self_intersect(m))return -6;
   return 0;
 }catch(...){return -7;}
}
