from common import *
def measure(ref,out,critical=False):
 ref=set(ref);out=set(out)
 check(len(ref)>0 and len(out)>0 and ref<=out,'missing required items')
 return True
def strict(x):
 check(np.isfinite(np.asarray(x,float)).all() and len(x)>0,'nonfinite/empty')
 return quant(x)
def reject(qa):
 check(qa.get('classes') and not qa.get('fail') and qa['objects']>0 and qa['traced']==qa['objects'],'mesh evidence')
 check(set(qa['classes'])<=set(qa['moved_classes']) and qa.get('placeholder_verified') and qa.get('same_batch'),'incomplete edit check')
def tabulate(s):
 root=work(s);sp=load(root/'split.json');review=load(P/'configs/rc5/dev_review.json')[s]
 n=sp['dev']+sp['extra'];check(len(n)==len(set(n))==30,'incomplete')
 trials=[load(root/'trials'/(Path(k).stem+'.json')) for k in n];check([a['name'] for a in trials]==n,'order')
 rep={}
 for group,r in [('fixed',range(len(sp['dev']))),('extra',range(len(sp['dev']),30)),('all',range(30))]:
  summaries={}
  for arm in trials[0]['arms']:
   pred=[t['arms'][arm] for t in trials];bounds=np.zeros(8,'i')
   for i in r:
    for a in pred[i]:bounds[a['cid']]+=1
   rows=[]
   for h,k in enumerate([1,6,3]):
    yes=set(review['yes'][h])&set(r);no=set(review['no'][h])&set(r);test={i for i in r if any(a['cid']==k for a in pred[i])}
    check(not yes&no,'label overlap')
    tp=len(yes&test);fp=len(no&test)
    rows.append(dict(ref=len(yes),pred=len(test),tp=tp,fp=fp,fn=len(yes-test),unresolved=len(set(r)-yes-no),precision=tp/(tp+fp) if tp+fp else None))
   summaries[arm]=dict(count=bounds[1:],frame_review=rows)
  rep[group]=summaries
 rep['scope']='manual thumbnail screen of class presence only, no box precision'
 rep['per_frame']=n;rep['unregistered']=sp['unregistered_dev']
 save(root/'experiments.json',rep);print(s,[rep['all'][k]['count'][0] for k in ('orig0.45','orig0.3','ext0.45','ext0.3')],rep['all']['ext0.3'])
if __name__=='__main__':
 for site in sys.argv[1:] or SITES:tabulate(site)
