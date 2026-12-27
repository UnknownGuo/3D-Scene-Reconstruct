#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Surface_mesh.h>
#include <CGAL/Polygon_mesh_processing/self_intersections.h>
#include <iostream>
using Mesh=CGAL::Surface_mesh<CGAL::Exact_predicates_inexact_constructions_kernel::Point_3>;
int main(){ Mesh mesh; std::string h;int n,f,k; if(!(std::cin>>h>>n>>f>>k) || h!="OFF" || n<=0 || f<=0)return 2;
for(int i=0;i<n;++i){double a,b,c;if(!(std::cin>>a>>b>>c))return 3;mesh.add_vertex(Mesh::Point(a,b,c));}
for(int i=0;i<f;++i){int a,b,c;if(!(std::cin>>k>>a>>b>>c)|| k!=3 || std::min({a,b,c})<0||std::max({a,b,c})>=n)return 4;
if(mesh.add_face(Mesh::Vertex_index(a),Mesh::Vertex_index(b),Mesh::Vertex_index(c))==Mesh::null_face())return 5;}
if(!CGAL::is_triangle_mesh(mesh) || !CGAL::is_valid_polygon_mesh(mesh))return 6;
std::cout<<CGAL::is_closed(mesh)<<" "<<CGAL::Polygon_mesh_processing::does_self_intersect(mesh)<<std::endl;return 0;}