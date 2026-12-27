// Planar CDT over a single shared XY graph. Only finite faces; intersections must be noded beforehand.
#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Constrained_Delaunay_triangulation_2.h>
#include <CGAL/Triangulation_vertex_base_with_info_2.h>
#include <vector>
using K=CGAL::Exact_predicates_inexact_constructions_kernel;
using VB=CGAL::Triangulation_vertex_base_with_info_2<int,K>;
using FB=CGAL::Constrained_triangulation_face_base_2<K>;
using TDS=CGAL::Triangulation_data_structure_2<VB,FB>;
using CDT=CGAL::Constrained_Delaunay_triangulation_2<K,TDS,CGAL::No_constraint_intersection_requiring_constructions_tag>;
extern "C" int triangulate(int n,const double *xy,const unsigned char *used,int ne,const int *edge,int *out){
 try{
  CDT dt;
  std::vector<std::pair<K::Point_2,int>> p;
  for(int i=0;i<n;++i) if(used[i]) p.emplace_back(K::Point_2(xy[2*i],xy[2*i+1]),i);
  dt.insert(p.begin(),p.end());
  if(dt.dimension()!=2 || dt.number_of_vertices()!=p.size())return -1;
  std::vector<CDT::Vertex_handle> handles(n);
  for(auto x=dt.finite_vertices_begin();x!=dt.finite_vertices_end();++x) handles[x->info()]=x;
  for(int i=0;i<2*ne;i+=2){
    auto a=handles.at(edge[i]), b=handles.at(edge[i+1]); if(a==b)return -2;
    dt.insert_constraint(a,b);
  }
  if(dt.number_of_vertices()!=p.size()||!dt.is_valid(false,1))return -3;
  for(int i=0;i<2*ne;i+=2){
    CDT::Face_handle f; int k;
    if(!dt.is_edge(handles[edge[i]],handles[edge[i+1]],f,k)||!f->is_constrained(k))return -4;
  }
  int count=0;
  for(auto f=dt.finite_faces_begin();f!=dt.finite_faces_end();++f){
   for(int j=0;j<3;++j)*out++=f->vertex(j)->info();
   ++count;
  }
  return count;
 }catch(...){return -5;}
}
