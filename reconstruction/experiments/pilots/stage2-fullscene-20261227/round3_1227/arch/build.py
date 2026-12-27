"""Recompute plans in a new directory, using only the archived modeling split."""
from evidence import derive,D,d5
import json,sys
from collections import Counter

def run(dest,sites):
    if dest.parent!=D:raise ValueError('workdir only')
    dest.mkdir(exist_ok=False)
    for site in sites:
        plan=derive(site)
        item=dest/(site+'.json');item.write_text(json.dumps(plan,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=1)+'\n')
        print(site,d5.sha(item),len(plan['buildings']),len(plan['extras']),len(plan['changes']),Counter(p['parent']for p in plan['extras']),len(plan['rejects']),flush=True)
if __name__=='__main__':run(D/sys.argv[1],sys.argv[2:] or sorted(d5.sites))
