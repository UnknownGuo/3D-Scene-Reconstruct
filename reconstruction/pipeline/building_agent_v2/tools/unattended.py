"""Opt in at launch to one automatic retry of a truncated final decision.

The original supervisor and its model, limits, scene checks and checkpoints stay
intact. Re-use the standalone retry tool, which checks all inputs under lock.
"""
from pathlib import Path
import os,re,sys,shlex,subprocess,fcntl
from supervise import directory,root,require,read,write,sha,signature,supervise,event
def entry_files():
    return {**signature(),**{x:sha(root/x) for x in ('unattended','tools/unattended.py','retry-selection','tools/retry_decision.mjs')}}
def should_retry(d):
    c=d/'closing'
    if any((d/k).exists() for k in ('pause','delivery.json','selection-retry')):return False
    if not all((d/k).is_file() for k in ('state.json','closing/choice.json','closing/model.json','request.json')):return False
    s=read(d/'state.json');q=read(c/'choice.json')
    return (s['state']=='stopped' and s['last']=='selection' and q['stop']=='length' and not q['ok']
            and q['rev'] is None and read(c/'model.json')==read(d/'request.json'))
def run(d):
    require(read(d/'unattended.json')==entry_files(),'launch components changed')
    with (d/'unattended.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:supervise(d)
        except ValueError as err:
            if str(err)!='no valid selection' or not should_retry(d):raise
            require(read(d/'unattended.json')==entry_files(),'launch components changed')
            event(d,'automatic length retry',limit=49152)
            subprocess.run(['./retry-selection','--run',d.name],check=True)
def main(args):
    if len(args)==2 and args[0]=='--worker':
        return run(directory(args[1]))
    require(1<=len(args)<=4 and not args[0].startswith('-'),'usage: ./unattended site/batch:building [job [provider/model [thinking]]]')
    name=subprocess.check_output(['./agent','start',*args],text=True).strip()
    d=directory(name)
    write(d/'unattended.json',entry_files())
    cmd=shlex.join(['./unattended','--worker',d.name])+' >> '+shlex.quote(str(d/'supervisor.log'))+' 2>&1'
    subprocess.run(['tmux','new-session','-d','-s','auto_'+d.name,'-c',str(root),cmd],check=True)
    print(f'{d.name}   /attach {d.name}',flush=True)
if __name__=='__main__':main(sys.argv[1:])
