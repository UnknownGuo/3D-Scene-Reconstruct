"""Use the same in-split connections as the rescue trial. No reference poses fed to global optimizer."""
from guided import *


def run_diagnostic(path, origin, graph_id, variant):
    primary = diagnostic.Registration(path)
    seq, refs = primary.rows, primary.refs
    require(len({origin, graph_id, variant}) == 3, "distinct versions")
    local = diagnostic.folder_for(primary, origin)
    guide = diagnostic.folder_for(primary, graph_id)
    require((local/"plan.json").is_file() and (guide/"input.json").is_file()
            and load(guide/"input.json").get("parent") == origin, "wrong local feature batch")
    spec = dict(algorithm="global", program=sha(__file__), source=sha(local/"plan.json"),
                graph=sha(guide/"input.json"), protocols=[sha(X/f) for f in ("COVERAGE.md", "GAPS2.md")])

    def compute(target, case, i):
        source = guide/f"g{i:03d}"
        links=load(source/'verified.json')
        names=set(case['targets']+case['references'])
        require(names==set(p.name for p in (source/'photos').iterdir()) and all(n in seq and sha(source/'photos'/n)==seq[n]['sha256'] for n in names),'source mismatch')
        tab=source/'features.db';out=target/'features.db'
        with closing(sqlite3.connect('file:'+str(tab)+'?mode=ro&immutable=1',uri=True)) as c,closing(sqlite3.connect(out)) as dest:
            require({r[0] for r in c.execute('select name from images')}==names,'db inclusion')
            require(c.execute('select count(*) from two_view_geometries where rows>=15').fetchone()[0]==links['usable'],'match count')
            c.backup(dest)
        opts=pc.GlobalPipelineOptions();opts.num_threads=5;opts.random_seed=73
        mapper=opts.mapper
        mapper.random_seed=73;mapper.rotation_averaging.random_seed=73
        mapper.global_positioning.random_seed=73;mapper.global_positioning.use_gpu=False
        ba=mapper.bundle_adjustment
        ba.refine_focal_length=False;ba.refine_principal_point=False;ba.refine_extra_params=False;ba.ceres.use_gpu=False
        mapper.num_threads=5
        sparse=target/'sparse';sparse.mkdir()
        models=pc.global_mapping(out,source/'photos',sparse,opts)
        entries={}
        for key,rec in models.items():
            camera=refs[case['references'][0]].camera
            require(all(np.allclose(v.params,camera.params,atol=.0001) for v in rec.cameras.values()),'intrinsics changed')
            entries[str(key)]=compare_global(refs,rec,case['targets'],case['references'])
        save(target/"models.json", entries)

    diagnostic.execute(primary, variant, "global", spec, compute, parent=graph_id)


if __name__=='__main__':run_diagnostic(path_for(*sys.argv[1:3]),*sys.argv[3:])
