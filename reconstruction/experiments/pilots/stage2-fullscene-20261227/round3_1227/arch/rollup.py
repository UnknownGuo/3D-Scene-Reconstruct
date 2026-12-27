from summarize import summary as combine,D,json,sha

def summary():
    report=combine(approved=True);report['fit']=json.loads((D/'fit.json').read_text())
    report['entry_sha256']=sha(D/'apply.py')
    for s,r in report['sites'].items():
        if r['new_panes']:
            hits=json.loads((D/f'approved_rays_{s}.json').read_text())
            assert len(hits)==4*r['new_panes'] and all(h['delta_m']<.001 for h in hits)
        assert sha(D/'plans'/(s+'.json'))==sha(D/'replay'/(s+'.json'))
    return report
