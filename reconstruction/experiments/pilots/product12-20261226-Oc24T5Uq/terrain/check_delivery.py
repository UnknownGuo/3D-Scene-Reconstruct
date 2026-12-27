"""Light, read-only consistency and documentation checks for the locked seven-scene product."""
from sources import *
from sampler import Terrain
import re
def main():
    readme=(HOME_T/'README.md').read_text()
    references=re.findall(r'\]\((.*?)\)',readme)
    for p in references:assert (HOME_T/p).is_file(),p
    q=load(QA/'terrain_summary.json');d=load(O/'final4h/qa/manifest.json');signed=sha(O/'final4h/qa/manifest.json')
    assert q['version']=='final4h'and signed==q['roster']
    n=0
    for s in os.environ['SITES'].split():
        t=Terrain(s,O/'final4h/out')
        path=O/'final4h/out'/s/'Terrain.npz'
        assert d[s]['sha256']==t.version==sha(path)==q['geometry']['sites'][s]['sha']
        assert load(P/'qa/clear4h'/s/'results.json')['mesh']==t.version
        row=q['vertical_checks'][s]['hard']
        for m in ['profile','hole']:
            x=row[m]['clean']['conditioned']
            key=f"{x['n']:,} | {x['p85_m']*100:.2f} / {x['p90_m']*100:.2f}"
            assert key in readme,(s,key)
            n+=1
    assert n==14 and len(d)==7
    h=q['geometry']['total'];k=h['topology']
    assert sum(h['evidence'].values())==sum(h['materials'].values())==k['faces']
    assert h['original_area_m2']+h['extra_m2']==k['xy_area']
    assert k['internal_open_edges']==k['duplicate_direction']==k['non_manifold_edges']==0
    assert h['extra_faces']==h['extra_m2']*8+h['extra_risers']
    assert q['g2_original']['all']['early']==q['g2_original']['all']['background_early']+q['g2_original']['all']['wall_foot_early']+q['g2_original']['all']['wheel_early']
    assert q['receiver']['pooled']['high']['end3_rx_free']['rows']==sum(x['counts']['rx']for x in [v['test']for v in q['rejected_trial'].values()])
    print('release',signed,'groups',n,'links',len(references),'checks passed')
if __name__=='__main__':main()
