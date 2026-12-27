// Final placement checks. Exact CGAL predicates over float64 or quantised float32 coordinates.
#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Surface_mesh.h>
#include <CGAL/Side_of_triangle_mesh.h>
#include <CGAL/intersections.h>
using K=CGAL::Exact_predicates_inexact_constructions_kernel;
using M=CGAL::Surface_mesh<K::Point_3>;
using T=K::Triangle_3;
static K::Point_3 pt(const double*x){return K::Point_3(x[0],x[1],x[2]);}
static T tri(const double*x){return T(pt(x),pt(x+3),pt(x+6));}
// Return index + 1 for a witness. Zero means no match. Never silently clear a broken test.
extern "C" int inside(const double*v,int n,const int*f,int m,const double*points,int count){
 try{
   M mesh;
   for(int i=0;i<n;i++)mesh.add_vertex(pt(v+i*3));
   for(int j=0;j<m;j++){
     const int*a=f+3*j;
     if(mesh.add_face(M::Vertex_index(a[0]),M::Vertex_index(a[1]),M::Vertex_index(a[2]))==M::null_face())return -1;
   }
   if(!CGAL::is_closed(mesh))return -2;
   CGAL::Side_of_triangle_mesh<M,K> where(mesh);
   for(int i=0;i<count;i++)if(where(pt(points+i*3))!=CGAL::ON_UNBOUNDED_SIDE)return i+1;
   return 0;
 }catch(...){return -3;}
}
extern "C" int witness(const double*x,int n,const double*y,int m,int*pair){
 try{
   for(int i=0;i<n;i++){
     auto a=tri(x+9*i);
     if(a.is_degenerate())return -1;
     for(int j=0;j<m;j++){
       auto b=tri(y+9*j);
       if(b.is_degenerate())return -1;
       if(CGAL::do_intersect(a,b)){pair[0]=i;pair[1]=j;return 1;}
     }
   }
   return 0;
 }catch(...){return -3;}
}
