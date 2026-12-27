"""Partition CPU work by evidence family. No manual lists or site-dependent thresholds."""
from decide4 import *
def solve(tag,family):
    keys=[k for k in readlist()if bool(stage(DATA/k)['deck'])==(family=='court')]
    need(keys and family in ('court','standard'),'empty or unknown family')
    process(tag,keys)
if __name__=='__main__':solve(*sys.argv[1:])
