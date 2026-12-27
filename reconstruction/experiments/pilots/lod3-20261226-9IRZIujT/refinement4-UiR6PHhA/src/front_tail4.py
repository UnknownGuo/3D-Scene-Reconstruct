"""Disjoint small-facade queue, drawn from the locked manifest."""
from front_scan4 import *
def subset(count):
    def area(k):return sum(s['w']*s['h']*s['visible'] for s in load(DATA/k/'facades.json'))
    keys=sorted(readlist(),key=area)
    return keys[:count]
if __name__=='__main__':
    chosen=subset(int(sys.argv[1]))
    need(not any((DATA/k/'fronts.json').exists()for k in chosen),'already submitted to main pool')
    commit(R/'front_tail_queue.json',chosen)
    # The larger pool processes keys in descending area order and skips completed keys.
    with concurrent.futures.ThreadPoolExecutor(3)as pool:done=sum(pool.map(process,chosen))
    print(now(),done,len(chosen));need(done==len(chosen),'unanswered')
