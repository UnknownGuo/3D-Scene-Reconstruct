"""Re-evaluate the same geometric tools with a fixed footprint. No changes to acceptance thresholds."""
import tiled,adaptive,roof_tools,evidence_tools
from tiled import *
def applicable(rows):
    if any(v['valid']for v in rows['options'].values()):return False
    a=rows['original']
    return any(r['metrics']['mean_depth']<a['mean_depth']-.012 and r['metrics']['overlap']<a['overlap']-.060 for r in rows['options'].values())
def fixed_scores(ev):
    fit=clone(roof_tools,footprint=adaptive.fixed)
    judge=clone(evidence_tools,toolset=fit.toolset)
    result,choices=judge.analyze(ev)
    for k,r in result['options'].items():
        guard=boundary(ev,choices[k]);r['boundary']=guard
        if not guard['passed'] or guard['changed_area']>1.e-5:r['valid']=False
        if r['valid']:
            extra=expansion(ev,choices[k]);r['multi_view']=extra;r['valid']=bool(extra['passed'])
    return result,choices
def compete(ev):
    old,tools=tiled.screen(ev)
    if isinstance(ev,TileEvidence) or not applicable(old):return old,tools
    try:modified,alt=fixed_scores(ev)
    except (ValueError,RuntimeError,sh.errors.GEOSException,np.linalg.LinAlgError)as e:
        old['fixed_failure']=str(e)[:220];return old,tools
    require(fingerprint(old['original'])==fingerprint(modified['original']),'inconsistent original')
    modified['free_boundary']=old
    if not any(v['valid']for v in modified['options'].values()):
        old['fixed_rejected']=dict(options=modified['options'],rejected=modified['rejected'])
        return old,tools
    return modified,alt
def display(report):
    x=report
    return {k:[round(v['score'],4),round(v['metrics']['mean_depth'],4),round(v['metrics']['overlap'],4),v['valid'],v.get('multi_view',{}).get('passed')]for k,v in x['options'].items()}
def probe(site,batch,path):
    q=Scene(path_for(site,batch),check=False)
    params=options(q,None,4)
    out=X/'checks'/site/path;require(not out.exists(),'preserve checks')
    out.mkdir(parents=True,exist_ok=False)
    save(out/'pool.json',[r[1]['id']for r in params])
    for weight,r,cams in params:
        k=r['id']
        if isinstance(cams,dict):
            log(site,k,'broad roof branch unchanged');continue
        ev=Evidence(q,r,cams)
        result,choices=compete(ev)
        save(out/(k+'-score.json'),dict(report=result,source=q.source['digest'],coarse=sha(q.root/'assembly/Scene.blend'),views=dict(model=ev.model,review=ev.review)))
        log(site,k,'changed',bool(result.get('free_boundary')),'tested',bool(result.get('fixed_rejected') or result.get('free_boundary')),display(result))
        if result.get('free_boundary'):
            for n,d in result['options'].items():
                if d['valid']:writepic(out/(k+'-'+n+'.jpg'),ev.pair(ev.initial,choices[n],3,278))
if __name__=='__main__':probe(*sys.argv[1:])
