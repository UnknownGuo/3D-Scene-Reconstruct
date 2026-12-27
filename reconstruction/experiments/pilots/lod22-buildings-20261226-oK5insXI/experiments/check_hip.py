from hipset import *
for s,keys in [('plymouth',['B095','B090','B097','B093','B098','B100','B147']),('village_farm',['B082','B084','B053','B083','B035']),('industrial',['B048'])]:
 for k in keys:
    d=ROOT/'batch'/s/'objects'/k;P=sh.from_geojson(load(d/'case.json')['roof']);X=np.load(d/'samples.npz')['U'];F=fold(X)
    for i in [-1,0,1,2]:
        U=X[F!=i];V=X if i<0 else X[F==i]
        try:
            R=learn(P,U);y=predict(R,V);diff=abs(y-V[:,2])
            print(k,i,len(R['wings']),np.percentile(diff,[50,90,95,99]).round(3),'z',np.round(np.percentile(predict(R,sh.get_coordinates(P)),[0,100]),2),'n',R['wing_support'])
            if i==-1:
                save(ROOT/'checks'/(s+k+'.json'),R)
                if k=='B095':
                    m=R['planes'];print(np.c_[m[:,:2]@R['T']['R'],m[:,2]+(m[:,:2]@R['T']['R'])@R['T']['lo']].round(3));print(R['wings'])
        except ValueError as e:print(k,i,e);break
