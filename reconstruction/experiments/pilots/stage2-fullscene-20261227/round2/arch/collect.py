from arch import *

def recollect(folder,names=sites):
    req(folder.resolve().is_relative_to(ROOT),'must stay inside arch')
    folder.mkdir(exist_ok=False)
    # Schedule reviewed sheet fields first, not a scene-name exception.
    for s in sorted(names,key=lambda t:-sum(r.get('category')=='roof_metal' for r in load(B/'observations.json').get(t,{}).values())):
        extract(s,folder)
    if list(names)==list(sites):
        review_table(folder)
        if folder.resolve()==ROOT/'samples' and not (ROOT/'pi_review.json').exists():save(ROOT/'pi_review.json',load(folder/'pi_review.json'))
        if folder.resolve()!=ROOT/'samples':
            original=ROOT/'samples'
            for s in names:
                req(sha(folder/(s+'.json'))==sha(original/(s+'.json')),'sample plan drift '+s)
            req(sha(folder/'pi_review.json')==sha(ROOT/'pi_review.json'),'review drift')
            print('MATCH: ledgers + camera, crop, sample digests',flush=True)

if __name__=='__main__':
    recollect(ROOT/(sys.argv[1] if len(sys.argv)>1 else 'samples'))
