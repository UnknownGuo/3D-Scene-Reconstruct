from land import *
def expand():
    h=get('checks/pilot.json')
    assert h['code']==sha('src/land.py') and h['test']==sha('src/pilot3.py') and h['plan']==sha('checks/plan.md') and h['grade']==sha(before/'grade.npz')
    assert all(sha(wk/k)==v for k,v in h['inputs'].items())
    data=inputs(); q=run(data,data['inside'])
    print('estimates',len(q['status']),np.bincount(q['status'])/4)
    i,j=q['r'],q['c']
    for k in ['covered','enclosed','visible','exterior','water','block']:
        print(k,np.bincount(q['status'][data[k][i,j]],minlength=4)/4)
    np.savez('checks/estimates.npz',**q)
    dump('checks/fit.json',dict(pilot=sha('checks/pilot.json'),result=sha('checks/estimates.npz')))
if __name__=='__main__':expand()
