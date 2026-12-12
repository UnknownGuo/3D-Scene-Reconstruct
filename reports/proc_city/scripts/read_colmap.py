"""Read COLMAP images.bin (3.10 schema) and return per-image pose."""
import struct, sys, json
import numpy as np

def read_images(path):
    out={}
    with open(path,"rb") as f:
        n=struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            iid=struct.unpack("<i", f.read(4))[0]
            q=np.array(struct.unpack("<4d", f.read(32)))   # qw qx qy qz
            t=np.array(struct.unpack("<3d", f.read(24)))
            cid=struct.unpack("<i", f.read(4))[0]
            name=b""
            while True:
                c=f.read(1)
                if c==b"\x00" or c==b"": break
                name+=c
            n2=struct.unpack("<Q", f.read(8))[0]
            f.seek(n2*24, 1)  # x,y,point3D_id
            out[name.decode()]=dict(q=q.tolist(), t=t.tolist(), cam=cid, iid=iid)
    return out

if __name__=="__main__":
    d=read_images(sys.argv[1])
    print("images", len(d))
    key=[k for k in d if "0765" in k]
    print("found", key)
    if key:
        print(json.dumps(d[key[0]], indent=1))
    json.dump(d, open(sys.argv[2],"w"))
