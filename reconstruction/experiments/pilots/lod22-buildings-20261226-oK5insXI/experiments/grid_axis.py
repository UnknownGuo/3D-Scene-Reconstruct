from foundation import *
p=ROOT/'src/coverage.py'
s=p.read_text().replace("    a,b,e,f=shape.bounds;u,v=np.mgrid[a+.5*d:e:d,b+.5*d:f:d]","""    # Keep the grid anchored to the frozen control, even when alternate bounds change.
    # Extend by whole sample steps. Never recompute a new starting corner from a proposal.
    base=np.asarray(P.bounds[:2])+.5*d
    lim=np.asarray(shape.bounds).reshape(2,2)
    lo=np.floor((lim[0]-base)/d).astype(int);hi=np.ceil((lim[1]-base)/d).astype(int)
    u,v=np.meshgrid(*[base[i]+np.arange(lo[i],hi[i])*d for i in range(2)],indexing='ij')""")
p.write_text(s)
