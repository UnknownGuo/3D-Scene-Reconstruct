import os,sys,json,hashlib
from pathlib import Path
if os.environ.get('MODE') not in ('export_scene','check_scene'):
    raise ValueError('unsupported export mode')
if sys.argv[-1]!='run' or not sys.argv[-2].replace('_','').replace('-','').isalnum():
    raise ValueError('unexpected scene or batch')
root=Path(os.environ['CASCADE']).resolve();file=Path(os.environ['PIPE'])/'outdoor'/(os.environ['MODE']+'.py');expected=Path(os.environ['RR'])/'rawchain'/sys.argv[-2]/sys.argv[-1];assert root==expected
code=file.read_text();pattern="OUTDOOR/'jobs'/s/batch/'assembly'";assert code.count(pattern)==1
replacement=code.replace(pattern,"Path("+repr(str(root))+" )/'assembly'");h=lambda z:hashlib.sha256(z.encode()).hexdigest()
(root/(file.stem+'.source.json')).write_text(json.dumps(dict(original=h(code),isolated=h(replacement),override='output path only')))
exec(compile(replacement,str(file),'exec'),{'__file__':str(file),'__name__':'__main__'})
