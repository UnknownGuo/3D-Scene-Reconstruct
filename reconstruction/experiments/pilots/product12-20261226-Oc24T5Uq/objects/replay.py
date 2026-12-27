"""Replay the complete production sequence. Refuses to reuse a run name."""
import base, sys
if len(sys.argv)!=2 or not base.re.fullmatch(r'[A-Za-z0-9_-]{1,48}',sys.argv[1]):
 raise SystemExit('replay.py RUN_NAME')
root=base.E/'replay'/sys.argv[1]
root.mkdir(parents=True,exist_ok=False)
base.os.environ.pop('SURFACE',None)
expected=base.OUT
base.lib=root/'library'
base.OUT=root/'out'
import cars, bridge, trees, build_library, ready, verify_all
from base import sha, dump, load, SITES, P, E, OUT
build_library.build()
lib_checks={p.name:sha(p)==sha(base.lib/p.name) for p in (E/'library').glob('*') if p.is_file()}
results={'library_checks':lib_checks,'sites':{}}
assert all(lib_checks.values()),lib_checks
for s in SITES:
 cars.solve(s,OUT,rescue=True)
 for spec in load(E/'bridges.json'):
  if s==spec['site']:bridge.make(spec,OUT)
 trees.build(s,OUT)
 ready.receipt(s,OUT)
 verify_all.check(s,P/'buildings/release_base/base',OUT,root/'qa/actual')
 old={p.name:sha(p) for p in (expected/s).glob('*.npz')}
 new={p.name:sha(p) for p in (OUT/s).glob('*.npz')}
 results['sites'][s]={'expected':len(old),'got':len(new),
    'ready_identical':sha(OUT/s/'ready.json')==sha(expected/s/'ready.json'),
    'audit_identical':sha(root/'qa/actual'/(s+'.json'))==sha(E/'qa/actual'/(s+'.json')),
    'different':sorted(n for n in set(old)|set(new) if old.get(n)!=new.get(n))}
 print('REPLAY',s,results['sites'][s],flush=True)
 dump(root/'result.json',results)
results['identical']=all(not x['different'] and x['ready_identical'] and x['audit_identical'] for x in results['sites'].values())
dump(root/'result.json',results)
assert results['identical']
print('REPLAY COMPLETE',root,flush=True)
