from registry4 import *
for k in sys.argv[1:]:
    q=DATA/k
    name='wide_rays.json'if (q/'wide_rays.json').exists()else 'rays.json'
    if not (q/name).exists():continue
    g=load(q/name)['tracks']
    print(k,name,len(g))
    for i,t in enumerate(g):
        if t['n']<3:continue
        print(i,t['n'],' '.join('%.2f'%x for x in [*t['xy'],t['z'],t['above'],t['w'],np.degrees(np.arctan2(*t['u'][::-1])),t['rms'],t['contrast']]))
