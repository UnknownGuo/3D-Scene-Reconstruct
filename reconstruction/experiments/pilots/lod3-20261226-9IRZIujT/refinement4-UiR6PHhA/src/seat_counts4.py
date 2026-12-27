"""Supply explicit zeros for the empty Counter serialization between the two facade stages.
Only for an isolated run, only for an exact empty input, and before any exterior release is frozen.
"""
from registry4 import *
from ownership4 import write
def zero(seat,trial):
    if 'groups'in seat['counts']:return None
    need(not seat['rows']and not seat['classes']and not seat['declined']and not seat['counts'],'non-empty bracket stage')
    need(not trial['rows']and trial['summary']['candidates']==trial['summary']['matched']==0,'nonempty candidates')
    return dict(groups=0,parts=0,buildings=0,net=0)
def stage(label):
    need(D!=SOURCE and not(D/'delivery/envelope/locked.json').exists(),'only before an isolated release')
    folder=D/'bays'/label;record=folder/'seated.json'
    s=load(record)
    need(s['code']==digest(SOURCE/'src/brackets4.py')and s['input']==digest(folder/'edges.json'),'missing bracket or edge provenance')
    counts=zero(s,load(folder/'edges.json'))
    if counts is not None:
        path=folder/'empty_seating.json'
        write(path,s);need(digest(path)==digest(record),'could not preserve raw count')
        s.update(counts=counts,explicit_zero=dict(before=digest(path),code=digest(Path(__file__))))
        write(record,s);print('No retained image candidates. Recorded verified zero counts.')
if __name__=='__main__':stage(sys.argv[1])
