from foundation import *
p=ROOT/'src/footprints.py';s=p.read_text().replace("    # A compact upward","""    # A continuous deck at a shared building partition may be partially clipped by the neighbour.
    # Fit its outer edges across observed high support first, then cut at the protected partition.
    if R['kind']=='deck':
        u=G['uv'][:,0]
        shared=G['taken']&G['good']&(u>=0)&(u<=R['T']['extent'][0])
        valid |= shared.reshape(h,w).astype('uint8')
    # A compact upward""")
s=s.replace('max(1.4,.113*med)/d,min(.82,max(.48,med*.045))','max(1.4,.092*med)/d,min(.60,max(.48,med*.04))')
p.write_text(s)
