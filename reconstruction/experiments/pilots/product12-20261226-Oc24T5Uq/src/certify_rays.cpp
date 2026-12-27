// Audit the exact binary32 ray origin and direction used by Mitsuba against the
// stored triangles. The AABB tree accelerates intersection predicates only.
#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/AABB_triangle_primitive.h>
#include <CGAL/AABB_traits.h>
#include <CGAL/AABB_tree.h>
#include <vector>
using K=CGAL::Exact_predicates_inexact_constructions_kernel;
using T=K::Triangle_3;
using Iter=std::vector<T>::const_iterator;
using Tri=CGAL::AABB_triangle_primitive<K,Iter>;
using Tree=CGAL::AABB_tree<CGAL::AABB_traits<K,Tri>>;
K::Point_3 point(const float* a){return {a[0],a[1],a[2]};}
extern "C" int certify(int nf,const float* v,const int* indices,int n,const float* o,const float* d,int* witness){
    try{
        std::vector<T> faces;
        faces.reserve(nf);
        for(int i=0;i<nf;i++,indices+=3){
            T tri(point(v+3*indices[0]),point(v+3*indices[1]),point(v+3*indices[2]));
            if(tri.is_degenerate())return -2;
            faces.push_back(tri);
        }
        Tree tree(faces.cbegin(),faces.cend());
        tree.build();
        int count=0;
        for(int j=0;j<n;j++,d+=3,o+=3){
            K::Ray_3 ray(point(o),K::Vector_3(d[0],d[1],d[2]));
            auto any=tree.any_intersected_primitive(ray);
            witness[j]=any ? static_cast<int>(*any-faces.cbegin()) : -1;
            count+=any ? 1:0;
        }
        return count;
    }catch(...){return -1;}
}
