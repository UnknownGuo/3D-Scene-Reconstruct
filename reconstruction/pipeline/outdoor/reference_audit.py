"""Check flight-dependent elevation references, with no photo decoding or mutation of the metric reconstruction."""
from coreio import *
import datetime
from ingest import dji_meta


def clock(stamp):
    parsed = dji_meta.capture_time(None, None, stamp)
    if not parsed["dt_sort"]:
        return None, None
    return parsed["dt_basis"], datetime.datetime.fromisoformat(parsed["dt_sort"])


def sec(s):
    _, value = clock(s)
    return (value - datetime.datetime(1970, 1, 1)).total_seconds() if value else None


def segments(seq, gap=60.):
    out, chunk, previous = [], [], None
    for q in seq:
        basis, at = clock(q.get("dt"))
        if at is not None:
            if previous is not None:
                last_basis, last = previous
                if basis != last_basis or at < last or (at - last).total_seconds() > gap:
                    out.append(chunk)
                    chunk = []
            previous = basis, at
        chunk.append(q)
    if chunk:
        out.append(chunk)
    return out


def diff(rows):
    return [r['abs_alt']-r['rel_alt'] for r in rows if r.get('abs_alt') is not None and r.get('rel_alt') is not None]
def q3(values):
    if len(values)==0:return None
    return dict(zip(('p05','p50','p95'),map(float,np.percentile(values,[5,50,95]))))
def chosen(seq):
    return [r for r in seq if r['role']=='model']
def metadata(seq):
    parts=segments(chosen(seq));values=[]
    for i,part in enumerate(parts,1):
        d=diff(part)
        values.append(dict(index=i,n=len(part),first=part[0]['name'],last=part[-1]['name'],dual_count=len(d),offset=q3(d)))
    ok=[r['offset']['p50'] for r in values if r['dual_count']>=4]
    span=float(np.ptp(ok)) if len(ok)>1 else None
    spread=q3(diff(chosen(seq)))
    warn=bool((span is not None and span>2) or (spread and spread['p95']-spread['p05']>2))
    return dict(blocks=values,span=span,overall=spread,warning=warn,gap_s=60,scope='Training times only. Segments split on clock changes, backwards time or gaps >60s; these are not necessarily unique flights. Inspect differing takeoff origins or altitude references if flagged.')
def options(seq,alignment):
    from dense import estimate, quality
    # The baseline pose minus recorded residual is its geotag. Recover the same estimated
    # camera centres and compare alternative fits using EXACTLY the original fitting indices.
    rows={r['name']:r for r in chosen(seq)}
    origin=alignment['projection']
    selected=[q for q in alignment['delta'] if all(rows[q['frame']].get(f) is not None for f in ('abs_alt','rel_alt','x','y','z'))]
    info=dict(paired=len(selected))
    if not selected:return info
    def field(k):return np.asarray([rows[d['frame']][k] for d in selected],float)
    hold=np.asarray([d['excluded_from_fit'] for d in selected],bool)
    pred=np.c_[field('x'),field('y'),field('z')]+np.array([d['err_m'] for d in selected],float)
    info.update(test=int(hold.sum()),train=int((~hold).sum()),reference=origin['alt'])
    if hold.sum()<1 or (~hold).sum()<4:return info
    for f in ['abs_alt','rel_alt']:
        h=field(f)
        target=np.c_[field('x'),field('y'),h-np.median(h[~hold])]
        try:
            tr,ok=estimate(pred[~hold],target[~hold])
            delta=pred@tr.matrix()[:,:3].T+tr.translation-target
            info[f]=dict(kept=int(ok.sum()),scale_from_export=tr.scale,held=quality(delta[hold]),fit=quality(delta[~hold]))
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as e:
            info[f]=dict(failure=str(e)[:132])
    return info
def review(src,align=None):
    seq=src['files'];require(fingerprint(seq)==src['digest'],'changed source')
    d=dict(source=src['digest'],analyst=sha(__file__),reference=src['origin'],**metadata(seq))
    if not align:return d
    from dense import quality
    require(align['source']==src['digest'] and align['projection']==src['origin'],'alignment binding')
    d['alternative']=options(seq,align)
    d['alignment']=fingerprint(align)
    pos={r['frame']:r for r in align['delta']}
    for chunk,row in zip(segments(chosen(seq)),d['blocks']):
        eligible=[pos[t['name']] for t in chunk if t['name'] in pos]
        held=np.array([t['err_m'] for t in eligible if t['excluded_from_fit']])
        row['registered_tags']=len(eligible);row['check']=len(held)
        if len(held):row.update(errors=quality(held),vertical_signed=q3(held[:,2]))
    return d
def audit(key,batch):
    p=path_for(key,batch);src=load(p/'source.json')
    full=(p/'alignment.json').exists()
    d=review(src,load(p/'alignment.json') if full else None)
    name='reference.json' if full else 'origin.json'
    dest=p/'diagnostics'/name
    if dest.exists():require(load(dest)==d,'different diagnostic. Keep earlier result.')
    else:save(dest,d)
    log(key,'segments',len(d['blocks']),'height-reference span',d['span'],'inspection flag',d['warning'])
    if full:log('reference comparison',[(h,d['alternative'].get(h,{}).get('held',{}).get('xyz')) for h in ('rel_alt','abs_alt')])
    return d
if __name__=='__main__':audit(*sys.argv[1:3])
