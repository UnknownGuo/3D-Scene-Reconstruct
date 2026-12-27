from core import *
import re,sys
root=Path(sys.argv[1]);p=root/'blender-open.log';f=root/'cold.json';q=load(f);rows=p.read_text(errors='replace').splitlines();err=[s for s in rows if re.search(r'(?:^|\s)(?:error:|error \(|error \||fatal:|failed to read|Traceback \()',s,re.I)];req(any('COLD OK '+root.name in s for s in rows)and any('Blender quit'in s for s in rows),'incomplete cold session');q.update(first_open_log_errors=err,cold_errors=len(err),log_sha=sha(p));save(f,q);req(not err,err)
