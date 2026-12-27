"""Exercise the real local Pi runtime. Only registered extension commands, no model prompts."""
import subprocess,threading,queue,json,time,sys,re
from pathlib import Path
root=Path(__file__).resolve().parents[1]
fitting=sys.argv[1:2]==['--finish']
complete=sys.argv[1:2]==['--full']
envelope=sys.argv[1:2]==['--envelope']
exterior=sys.argv[1:2]==['--exterior']
args=sys.argv[2:]if fitting or complete or envelope or exterior else sys.argv[1:]
assert not args or len(args)==1 and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,60}',args[0])
p=subprocess.Popen([str(root/'agent'),'pi','--rpc'],cwd=root,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
q=queue.Queue()
def lines():
    for line in p.stdout:
        try:m=json.loads(line)
        except ValueError:
            if re.search(r'Error|failed|exception',line,re.I):print('runtime',line.strip()[:190],flush=True)
            continue
        if m.get('type')in('message_start','tool_execution_start','agent_start'):
            q.put(dict(type='unexpected_model',event=m['type']));continue
        q.put(m)
threading.Thread(target=lines,daemon=True).start()
def send(obj):
    p.stdin.write(json.dumps(obj)+'\n');p.stdin.flush()
def wait(test):
    limit=time.monotonic()+50
    while time.monotonic()<limit:
        try:m=q.get(timeout=1)
        except queue.Empty:
            if p.poll() is not None:raise ValueError('Pi quit before reply')
            continue
        assert m.get('type')!='unexpected_model',m
        if m.get('type')=='response' and m.get('success')==False:raise ValueError(str(m)[:250])
        if test(m):return m
    raise TimeoutError('No Pi answer')
def request(cmd,expected):
    send(dict(type='prompt',message=cmd))
    out=wait(lambda m:m.get('method')=='notify')
    print(cmd,out['message'].splitlines()[0][:160],flush=True)
    assert expected in out['message'],(expected,out['message'][:180])
try:
    send(dict(type='get_commands',id='probe'))
    r=wait(lambda m:m.get('id')=='probe')
    got={o['name']for o in r['data']['commands']if o['name'].startswith('lod3')}
    print('EXTENSIONS',sorted(got),flush=True)
    assert got=={'lod3','lod3-run','lod3-new','lod3-list','lod3-status','lod3-resume','lod3-fit','lod3-build','lod3-detail','lod3-envelope'}
    request('/lod3','180 栋')
    request('/lod3-list vineyard','B002')
    request('/lod3 village_farm/B082','solar_thermal 3')
    request('/lod3 village_farm/B047','扩展版共 2 组')
    request('/lod3-status builtThree','扩展版回读完成')
    request('/lod3 ../../temporary','无效字符')
    request('/lod3-status photorefit','已完成 Blender 回读')
    request('/lod3-run invalidtest village_farm/B9999','已登记')
    request('/lod3-fit madeup','已完成回读')
    request('/lod3-detail madeup','已完成回读')
    request('/lod3-build invalidtest village_farm/B9999','已登记')
    request('/lod3 plymouth/B126','J0002 门板与导轨')
    request('/lod3-envelope madeup','已完成回读')
    request('/lod3-envelope photorefit','屋面扩展版回读')
    if (root/'work/builtThree/delivery/envelope/verified.json').exists():
        request('/lod3-resume builtThree','该版本已经完成')
        request('/lod3-status builtThree','外部细节版回读完成')
    if args and complete:
        request('/lod3-build '+args[0]+' plymouth/B065 village_farm/B047 plymouth/B006','已启动')
        request('/lod3-status '+args[0],args[0])
    elif args and envelope:
        request('/lod3-envelope '+args[0],'已启动')
        request('/lod3-status '+args[0],args[0])
    elif args and exterior:
        request('/lod3-build '+args[0]+' plymouth/B126 plymouth/B081 plymouth/B121','已启动')
        request('/lod3-status '+args[0],args[0])
    elif args and fitting:
        request('/lod3-fit '+args[0],'已启动')
        request('/lod3-status '+args[0],args[0])
    elif args:
        request('/lod3-run '+args[0]+' village_farm/B076','已启动')
        request('/lod3-status '+args[0],args[0])
    print('PI PASS',flush=True)
finally:
    p.stdin.close()
    try:p.wait(timeout=9)
    except subprocess.TimeoutExpired:p.terminate();p.wait(timeout=6)
