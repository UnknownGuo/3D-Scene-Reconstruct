// Geometric checks in local metric XYZ. No serialization or external state.
#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Surface_mesh.h>
#include <CGAL/Polygon_mesh_processing/self_intersections.h>
#include <CGAL/AABB_triangle_primitive.h>
#include <CGAL/AABB_traits.h>
#include <CGAL/AABB_tree.h>
#include <vector>
#include <algorithm>
#include <cmath>
using K=CGAL::Exact_predicates_inexact_constructions_kernel;
using Pt=K::Point_3;
using Tri=K::Triangle_3;
using Mesh=CGAL::Surface_mesh<Pt>;
using Iter=std::vector<Tri>::iterator;
using Primitive=CGAL::AABB_triangle_primitive<K,Iter>;
using Traits=CGAL::AABB_traits<K,Primitive>;
using Tree=CGAL::AABB_tree<Traits>;
Pt pt(const double*x){return Pt(x[0],x[1],x[2]);}
extern "C" int selfcheck(int nv,int nf,const double*v,const int*f,int* pair) {
 try{
    Mesh m;std::vector<Mesh::Vertex_index> p;
    for(int i=0;i<nv;i++)p.push_back(m.add_vertex(pt(v+3*i)));
    for(int j=0;j<nf;j++){
       auto a=f+3*j;
       if(m.add_face(p[a[0]],p[a[1]],p[a[2]])==Mesh::null_face())return -1;
    }
    if(!CGAL::is_closed(m))return -2;
    if(!CGAL::Polygon_mesh_processing::does_self_intersect(m))return 0;
    std::vector<std::pair<Mesh::Face_index,Mesh::Face_index>> hits;
    CGAL::Polygon_mesh_processing::self_intersections(m,std::back_inserter(hits));
    if(hits.empty())return -3;
    pair[0]=hits[0].first.idx(); pair[1]=hits[0].second.idx();return hits.size();
 }catch(...){return -4;}
}
extern "C" int closest(int nv,int nf,const double*v,const int*f,int count,const double*x,int*ids,double*face,double*d) {
 try{
   std::vector<Tri> tris;tris.reserve(nf);
   for(int j=0;j<nf;j++){
     auto a=f+3*j;tris.emplace_back(pt(v+3*a[0]),pt(v+3*a[1]),pt(v+3*a[2]));
     if(tris.back().is_degenerate())return -2;
   }
   Tree t(tris.begin(),tris.end()); t.accelerate_distance_queries();
   for(int i=0;i<count;i++){
     auto p=pt(x+3*i);auto q=t.closest_point_and_primitive(p);
     auto y=q.first;
     ids[i]=q.second-tris.begin();
     face[3*i]=y.x();face[3*i+1]=y.y();face[3*i+2]=y.z();
     d[i]=std::sqrt(CGAL::squared_distance(p,y));
   }
   return 0;
 }catch(...){return -1;}
}
