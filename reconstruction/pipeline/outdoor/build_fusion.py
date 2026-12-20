"""Link a separate local driver against the existing COLMAP build. Do not modify its sources."""
from coreio import *
import shlex

TOOLS=Path(os.environ.get('RECON_COLMAP_TOOLS',P/'private/tools')).expanduser()
BUILD=TOOLS/'colmap-build'
BASE=TOOLS/'colmap-3.12.6-src/src/colmap/mvs'
HEADER=X/'mapped_fusion.hh'
MVS=BASE/'fusion.cc'
EXPECTED='e3a6aea2bf1ad94ec700b8ba7da4ba96600d58c250cc6b9aea1603d8c848c414'
def source():
    require(sha(MVS)==EXPECTED and sha(BASE/'mat.h')=='8bbd5d9b0c2cc8ce1926bd681f31daab0f178966d58a756ec6adceb715500b49',
            'inspect the COLMAP version first')
    s=MVS.read_text()
    marker='#include <Eigen/Geometry>'
    s=s.replace(marker,marker+'\n#include "'+str(HEADER)+'"')
    init='  const auto& model = workspace_->GetModel();'
    require(s.count(init)==1,'workspace')
    s=s.replace(init, init+'''
  if (!options_.use_cache || options_.max_image_size>0 || input_type_!="geometric" ||
      workspace_format_lower_case!="colmap")
    throw std::runtime_error("Unscaled cached COLMAP geometric fusion only");
  outdoor_maps::Dataset planes(model.images.size());
  outdoor_maps::Activate in_scope(planes);
  LOG(INFO) << "Read-only file-backed depth and normal planes. RGB uses native COLMAP.";''')
    depth='    const auto& depth_map = workspace_->GetDepthMap(image_idx);'
    normal='    const auto& normal_map = workspace_->GetNormalMap(image_idx);'
    require(s.count(depth)==2 and s.count(normal)==1,'unexpected data access')
    s=s.replace(depth,'''    planes.attach(image_idx, workspace_path_, image_name);
    const auto& depth_map = *planes.z.at(image_idx);''',1)
    s=s.replace(depth,'    const auto& depth_map = *outdoor_maps::active->z.at(image_idx);')
    s=s.replace(normal,'    const auto& normal_map = *outdoor_maps::active->normal.at(image_idx);')
    return s
def build(tag):
    require(re.fullmatch('[a-zA-Z0-9_-]+',tag),'tag')
    dst=X/'native'/('fusion-'+tag)
    require(not dst.exists(),'use a new build name')
    dst.mkdir()
    path=dst/'fusion.cc'
    path.write_text(source())
    cmd=subprocess.check_output(['ninja','-t','commands','src/colmap/exe/colmap'],cwd=BUILD,text=True).splitlines()
    matches=[row for row in cmd if row.endswith(' -c '+str(MVS))]
    require(len(matches)==1,'one build recipe needed')
    compiler=shlex.split(matches[0]);link=shlex.split(cmd[-1])
    require(compiler[0]=='/usr/bin/c++' and link[:3]==[':','&&','/usr/bin/c++'] and link[-2:]==['&&',':'],'unexpected build system')
    obj=dst/'fusion.o'
    program=dst/'colmap'
    first=compiler[:compiler.index('-MD')]+['-o',str(obj),'-c',str(path)]
    second=link[2:-2]
    pos=second.index('-o')
    require(second[pos+1]=='src/colmap/exe/colmap' and second.count('-o')==1,'output')
    second[pos+1]=str(program)
    second.insert(pos,str(obj))
    info=dict(binary=sha(COL),release='3.12.6',use='stereo_fusion',inputs={str(p):sha(p)for p in (MVS,HEADER,BASE/'mat.h',path,Path(__file__))},
              build_folder=str(BUILD),compile=first,link=second)
    save(dst/'build.json',info)
    for command in [first,second]:
        log('building',command[command.index('-o')+1])
        subprocess.run(command,cwd=BUILD,check=True)
    info['program']=sha(program)
    save(dst/'verified.json',info)
    log('built',program,info['program'])

if __name__=='__main__':build(sys.argv[1])
