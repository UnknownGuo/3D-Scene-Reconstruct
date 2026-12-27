#include "physical.cpp"
extern "C" int witnesses(const double*v,int n,const int*f,int m,int*out,int cap){
 M mesh;
 for(int i=0;i<n;i++)mesh.add_vertex(point(v+3*i));
 for(int i=0;i<m;i++){
  if(mesh.add_face(M::Vertex_index(f[3*i]),M::Vertex_index(f[3*i+1]),M::Vertex_index(f[3*i+2]))==M::null_face())return -1;
 }
 using F=M::Face_index;
 std::vector<std::pair<F,F>> pairs;
 PMP::self_intersections(mesh,std::back_inserter(pairs));
 int count=0;
 for(auto [i,j]:pairs){
   if(count==cap)break;
   out[2*count]=int(i);out[2*count+1]=int(j);count++;
 }
 return count;
}
