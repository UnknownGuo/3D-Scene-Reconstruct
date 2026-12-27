from pathlib import Path
p=Path('src/product.py');s=p.read_text().replace("""        zval=np.median(np.interp(np.array(R['troughs']),*R['cross']))+np.median(R['along'][1])
        col[(tag<100)&(t[:,:,2].mean(1)<zval+.22)]=slots.index('runoff')""","""        # Identify complete strips by their longitudinal row, so an inclined roof has no diagonal colour artefacts.
        yy=bays.local(R['T'],t.reshape(-1,3))[:,1].reshape(-1,3)
        strip=(yy.max(1)+yy.min(1))/2
        trough=np.min(abs(strip[:,None]-np.array(R['troughs'])[None,:]),axis=1)
        col[(tag<100)&(trough<.21*R['period'])]=slots.index('runoff')""")
p.write_text(s)
p=Path('src/support.py')
s=p.read_text().replace('    z=project(raw,weights,grade*step,loops)','''    # Robust asymmetric pseudo-Huber cost downweights positive protrusions on a load-bearing envelope.
    z=raw
    for _ in range(4):
        err=raw-z
        adj=np.where(err>0,.5,1.)/np.sqrt(1.+(err/.16)**2)
        z=project(raw,weights*adj,grade*step,loops)''').replace('step=.2,grade=.865,prior=.62,reg=.26,loops=130','step=.25,grade=.88,prior=.85,reg=.55,loops=120')
p.write_text(s)
