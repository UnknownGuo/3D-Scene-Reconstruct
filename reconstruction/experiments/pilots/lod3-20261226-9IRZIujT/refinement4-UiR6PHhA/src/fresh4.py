"""One registered-site input contract, from approved source frames to primary observations.
Uses no older LoD3 delivery and is isolated from the development release."""
from registry4 import *
import subprocess
def command(p,args):
    print(now(),'stage',p.stem,*args,flush=True)
    wrapper=[str(SOURCE/'src/offline4.py')]if(D/'.offline').exists()else []
    subprocess.run([sys.executable,'-u']+wrapper+[str(p)]+list(map(str,args)),cwd=D,check=True)
def survey_stage(tag,*args):
    if not (D/'.offline').exists():
        return command(A/'src'/(tag+'.py'),args)
    # Reuse the Python interpreter only. Each camera reader still verifies its own images,
    # job, geometry and modeling role. The request handler cannot execute a network backend.
    from offline4 import replay
    import vision
    vision.ask=replay
    import survey,elevations,rescan,fit3
    need(rescan.ask is replay and vision.ask is replay,'offline provider not active')
    actions={'survey':survey.main,'elevations':elevations.run,'vision':vision.scan,'rescan':rescan.run,
             'fit3':lambda dst:fit3.Fit(dst).run()}
    print(now(),'offline stage',tag,*args,flush=True)
    try:return actions[tag](*args)
    finally:
        registered.Cameras.image.cache_clear()
        registered.Cameras.depth.cache_clear()
        os.chdir(D)
def prepare(keys):
    need(D!=SOURCE and D.parent==SOURCE/'work','fresh work must be isolated')
    ident=D/'requested_buildings.json'
    if ident.exists():need(load(ident)==keys,'resume requires the same targets in the same order')
    else:commit(ident,keys)
    rows={};sites={};tables={}
    for key in keys:
        s,b=check_key(key)
        folder=ROOT/'batch'/s
        os.chdir(folder)
        if s not in sites:
            job=load('job.json')
            require_manifest(s,job,load('binding.json'),load('scene.json'))
            tables[s]=load('inventory.json')
            sites[s]=dict(inventory=digest('inventory.json'),blend=digest('model.blend'),mesh=digest('readback.npz'),job=digest('job.json'))
        need(b in tables[s],'unregistered building')
        obj=tables[s][b]
        need(obj['category']=='building'and obj['site']==s and obj['target']==b,'not registered building')
        rows[key]=dict(key=key,tag=D.name,primary_survey=True,status=obj['status'],clipped=obj['clipped'],area=obj['area'])
    need(rows and len(rows)==len(keys),'empty or duplicate input')
    receipt=R/'cohort.json'
    if receipt.exists():
        previous=load(receipt)
        need(list(previous['rows'])==keys and previous['sites']==sites,'run exists for different targets/sources')
        return
    for key in keys:
        s,b=key.split('/');dst=D/'survey'/key;dst.mkdir(parents=True,exist_ok=True)
        call=survey_stage
        if not(dst/'source.json').exists():call('survey',s,b,dst)
        info=load(dst/'source.json')
        need(info['site']==s and info['bid']==b and info['role']=='modeling'and info['binding']['modeling_only'],'unregistered source')
        need(info['job']==sites[s]['job']and info['blend']==sites[s]['blend']and info['mesh']==sites[s]['mesh'],'source changed')
        need({f['name']for f in info['framebook'] if f['role']=='primary'}==set(info['receipts'])and all(views.get_role(f['name'])==f['role']for f in info['framebook']),'non-primary frame')
        if not(dst/'side_sources.json').exists():call('elevations',dst)
        if not(dst/'roof.json').exists():call('vision',dst,'roof')
        if (dst/'walls.png').exists()and not(dst/'walls.json').exists():call('vision',dst,'walls')
        if not(dst/'second.json').exists():call('rescan',dst)
        if not(dst/'fit3.json').exists():call('fit3',dst)
        output={p.name:digest(p) for p in dst.iterdir()if p.is_file()and p.name!='survey_receipt.json'}
        f=dst/'survey_receipt.json';commit(f,dict(target=b,scene=s,modeling_only=True,formal=False,outputs=output))
        rows[key]['delivery']=digest(f)
    commit(receipt,dict(rows=rows,sites=sites,formal=False,modeling_only=True,created=now()))
def pipeline(keys):
    prepare(keys);sites=sorted({k.split('/')[0]for k in keys})
    def step(script,*args):
        f=D/'logs'/(script+'.done')
        if f.exists():return
        command(SOURCE/'src'/(script+'.py'),args);f.write_text(now())
    step('registry4','crops',*sites);step('bases4')
    step('ortho4');step('critic4','discover','2')
    step('rays4');step('recess_search');step('local_checks')
    step('row4',*sites);step('secondlook');step('sweep4');step('rescue4')
    step('scene_prior4');step('terrace4');step('repair4')
    step('panel_scan4');step('equipment4');step('equip_scan4');step('fill_volume4')
    step('reconsider4')
    step('front_scan4');step('circular4');step('tankcheck4')
    step('rowsaudit4')
    step('roofstudy4');step('atrium_scan4');step('porch4')
    step('canopy4');step('spans4');step('webs4')
    step('decide4','solution')
    step('ownership4','solution','result')
    print(now(),'READY',D/'delivery/result/locked.json',flush=True)
if __name__=='__main__':pipeline(sys.argv[1:])
