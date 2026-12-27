from meshcraft import *
from audit import *
import networkx as nx
for site,ks in [('b_block',[]),('village_farm',['B069','B083']),('plymouth',['B014'])]:
 os.chdir(ROOT/'batch'/site)
 inv=load('inventory.json');db=bundles(src(load('scene.json')['coarse']))
 for k in ks or inv:
    c=inv[k];p=sh.from_geojson(c['roof']);A=np.load('objects/'+k+'/samples.npz');U=A['U'];N=int(A['N'])
    print(site,k,c['registered'],c['old_profile'],len(U),N,'ground',round(c['base'],2),'top',round(c['z0'],2),'area',round(p.area,1),'percentiles',np.percentile(U[:,2],[0,25,50,75,90,98,100]).round(2))
    for typ in ['core','wall','roof']:
        v,f=part(db,k+'.'+typ);m=tm.Trimesh(v,f,process=False);b=edges(f);g=nx.Graph();g.add_edges_from(b)
        if typ=='roof':print('roof z',np.unique(v[:,2])[:7])
        loops=[]
        for r in nx.connected_components(g):
            j=np.array(nx.cycle_basis(g.subgraph(r))[0]);q=sh.Polygon(v[j,:2])
            loops.append([len(j),round(q.area,2),round(float(v[j,2].max()),2),round(float(v[j,2].min()),2),round(q.difference(p).area,2)])
        print(typ,m.body_count,len(v),'ring count,area,zhi,zlo,out',loops[:6])
    j=np.load('buildings.npz'); a=j.get('ring_'+k,None)
    if a is not None:print('foot z',a[:,2].min(),a[:,2].max())
    if site=='village_farm':
        import structure
        print('raw roof range',np.percentile(structure.predict(load('objects/'+k+'/fit.json'),sh.get_coordinates(p)),[0,50,100]))
