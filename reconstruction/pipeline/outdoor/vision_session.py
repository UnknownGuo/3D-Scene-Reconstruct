"""Allow-listed local tool calls with retained input provenance. Model output is never executable code."""
from coreio import *
from view import writepic
def parse(text,allowed):
    if len(text)>3000:return None
    m=re.search(r'\{[^{}]*\}',text,re.S)
    if not m:return None
    try:msg=json.loads(m.group())
    except ValueError:return None
    if not isinstance(msg,dict) or not isinstance(msg.get('tool'),str):return None
    tool=msg['tool'].strip().lower()
    if tool not in allowed:return None
    detail=msg.get('visible','')
    if not isinstance(detail,str):return None
    return dict(tool=tool,visible=detail[:225])
class Session:
    def __init__(self,out):
        self.out=out;self.counter=0;self.worker=None;self.handle=None
        self.stepdir=out/'steps';self.stepdir.mkdir(exist_ok=True,parents=True)
    def __enter__(self):
        self.guard=gpu();self.guard.__enter__()
        try:
            self.handle=(self.out/'vision.log').open('a')
            self.worker=subprocess.Popen([str(GP),'-u',str(X/'vision_worker.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.handle,cwd=X,text=True,env=env())
            info=self.receive('ready');save(self.out/'engine.json',info)
            log('local visual review',info['model'],info['card'])
        except BaseException:
            self.__exit__(*sys.exc_info());raise
        return self
    def receive(self,kind):
        import select
        while True:
            require(select.select([self.worker.stdout],[],[],290)[0],'vision timeout')
            row=self.worker.stdout.readline()
            if not row:raise RuntimeError('vision worker exited. See '+str(self.out/'vision.log'))
            if not row.startswith('{'):continue
            res=json.loads(row)
            require(res['type']==kind,'unexpected worker message')
            return res
    def transmit(self,msg):
        self.worker.stdin.write(json.dumps(msg,default=conv)+'\n');self.worker.stdin.flush()
    def __exit__(self,*info):
        try:
            if self.worker and self.worker.poll() is None:
                try:
                    self.transmit({'cmd':'close'});self.worker.wait(timeout=25)
                except (subprocess.TimeoutExpired,BrokenPipeError):
                    self.worker.terminate();self.worker.wait(timeout=12)
            if self.handle:self.handle.close()
        finally:self.guard.__exit__(*info)
    def ask(self,key,images,question,allowed):
        require(all(re.fullmatch('[a-z0-9_-]+',n) for n in [key,*allowed]),'bad tool name')
        self.counter+=1;prefix='%02d-%s'%(self.counter,key)
        items=[]
        for i,pic in enumerate(images):
            p=self.stepdir/(prefix+'-%d.jpg'%i);writepic(p,pic)
            items.append(p)
        prompt=question+' Choose exactly one tool from '+json.dumps(allowed)+'. Reply with one JSON object, with keys "tool" (exactly one allowed name) and "visible" (one short sentence describing only visible evidence).'
        for trial in range(2):
            if trial:prompt+=' Strict syntax required. No markdown. The value of tool MUST match a listed lowercase name.'
            self.transmit(dict(images=items,prompt=prompt))
            reply=self.receive('answer')
            call=parse(reply['text'],allowed)
            trace=dict(step=self.counter,name=key,attempt=trial,inputs={p.name:sha(p) for p in items},prompt=prompt,allowed=allowed,decision=call,elapsed=reply['sec'],tokens=[reply['input_tokens'],reply['new_tokens']],MiB=reply['peak_mib'])
            save(self.stepdir/(prefix+'-%d.json'%trial),trace)
            log('tool',key,call)
            if call:return call
        raise ValueError('No valid tool call. Check '+str(self.stepdir))
