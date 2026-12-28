#ifndef CAMERA_CLIP_H
#define CAMERA_CLIP_H
#include <math.h>

/* Image homogeneous coordinates (u*z,v*z,z) plus affine weights of the
 * original second and third vertices. Each half-plane adds at most one
 * vertex to a convex polygon: a triangle and five planes need eight. */
typedef struct { double x, y, z, b, c; } ClipVertex;
enum { CLIP_LIMIT = 3 + 5 };

static inline double clip_distance(ClipVertex v, int plane, int w, int h, double near_z) {
    switch (plane) {
    case 0: return v.z - near_z;
    case 1: return v.x;
    case 2: return w*v.z - v.x;
    case 3: return v.y;
    default: return h*v.z - v.y;
    }
}

static inline ClipVertex clip_intersection(ClipVertex a, ClipVertex b, double da, double db) {
    /* Use the same arithmetic at either winding of a shared edge. */
    double wa = fabs(db) / (fabs(da) + fabs(db));
    double wb = fabs(da) / (fabs(da) + fabs(db));
    return (ClipVertex){wa*a.x+wb*b.x, wa*a.y+wb*b.y, wa*a.z+wb*b.z,
                        wa*a.b+wb*b.b, wa*a.c+wb*b.c};
}

/* Input is signed projected UVZ or homogeneous XYZ. At exactly z=0 the
 * signed API carries the homogeneous numerator instead of a division by 0. */
static inline int clip_image(const double *p, int w, int h, double near_z, int homogeneous,
                             ClipVertex *polygon) {
    ClipVertex tmp[CLIP_LIMIT];
    int n = 3;
    for (int i=0;i<3;++i,p+=3) {
        double s = homogeneous || p[2]==0 ? 1. : p[2];
        polygon[i] = (ClipVertex){p[0]*s, p[1]*s, p[2], i==1, i==2};
    }
    for (int plane=0; plane<5 && n>=3; ++plane) {
        int m = 0;
        ClipVertex a = polygon[n-1];
        double da = clip_distance(a,plane,w,h,near_z);
        for (int j=0; j<n; ++j) {
            ClipVertex b = polygon[j];
            double db = clip_distance(b,plane,w,h,near_z);
            if (!isfinite(da) || !isfinite(db)) return 0;
            if ((da<0 && db>0) || (da>0 && db<0)) {
                if (m==CLIP_LIMIT) return 0;
                tmp[m++] = clip_intersection(a,b,da,db);
            }
            if (db>=0) {
                if (m==CLIP_LIMIT) return 0;
                tmp[m++] = b;
            }
            a=b;
            da=db;
        }
        for (int j=0; j<m; ++j) polygon[j]=tmp[j];
        n=m;
    }
    for (int i=0; i<n; ++i) {
        ClipVertex *v=&polygon[i];
        if (!(v->z>0)) return 0;  /* camera centre, zero projected area */
        v->x/=v->z;
        v->y/=v->z;
        if (!isfinite(v->x) || !isfinite(v->y)) return 0;
    }
    return n;
}
#endif
