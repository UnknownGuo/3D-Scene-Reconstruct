"""Split adjoining faces at the existing collinear vertex. No edits to vehicle asset bytes."""
import numpy as np
def stable_faces(vertices,triangles):
    v=np.asarray(vertices,dtype='d');f=triangles.copy()
    t=v[f];D=np.linalg.norm(t-np.roll(t,1,axis=1),axis=2)
    area=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)
    changed=[]
    for i in np.flatnonzero(area/np.maximum(1.e-9,D.max(1))<2.e-5):
        j=int(D[i].argmax());a,b,c=f[i,[j-1,j,(j+1)%3]]
        neighbours=np.where((np.isin(f,[a,b]).sum(1)==2)&(np.arange(len(f))!=i))[0]
        assert len(neighbours)==1
        n=neighbours[0];d=next(x for x in f[n] if x!=a and x!=b)
        row=list(f[n])
        if row[(row.index(a)+1)%3]!=b:a,b=b,a
        f[i]=[a,c,d];f[n]=[c,b,d];new=v[f[[i,n]]]
        A=np.linalg.norm(np.cross(new[:,1]-new[:,0],new[:,2]-new[:,0]),axis=1)
        assert A.min()>1.e-6 and abs(np.sum(A)-area[i]-area[n])<2.e-5
        changed.append([int(i),int(n)])
    return f,changed
