"""Replay from immutable per-instance masks, provider glTF files, modeling cameras and depths."""
import sys,re
from pathlib import Path
from core import req,sha,load,save,sites
from reconstruct import F,ingest
from library_fx import SPECS,normalize


def scope(name):
    req(re.fullmatch('[a-zA-Z0-9_-]+',name) and not (F/name).exists(),'must create a fresh round-local folder')
    return F/name


def check_sources(root,parts):
    receipts=dict(models={},ledgers={})
    for k in SPECS:
        rec=normalize(k,root/'models')
        req(rec==load(F/'models'/(k+'.json')),'changed normalized model: '+k)
        receipts['models'][k]=rec['sha256']
    for part in parts:
        req(re.fullmatch('part[0-9]+',part),'unknown input')
        out=root/'estimates'/part
        ingest(F/'pred'/(part+'.jsonl'),out)
        for p in sorted(out.glob('*/ledger.json')):
            rel=p.relative_to(root);req(sha(p)==sha(F/rel),'ledger replay mismatch: '+str(rel))
            receipts['ledgers'][str(rel)]=sha(p)
        req(sha(out/'totals.json')==sha(F/'estimates'/part/'totals.json'),'totals mismatch')
    save(root/'source_equality.json',receipts)
    return receipts
