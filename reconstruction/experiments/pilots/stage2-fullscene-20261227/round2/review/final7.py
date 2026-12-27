from pathlib import Path
import hashlib,json,re,sys,os,unicodedata as U
from html.parser import HTMLParser
from urllib.parse import unquote
class Tags(HTMLParser):
    def __init__(self):super().__init__();self.ids=[];self.links=[];self.pics=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if 'id'in a:self.ids.append(a['id'])
        if tag=='a'and 'href'in a:self.links.append(a['href'])
        if tag=='img'and 'src'in a:self.pics.append(a['src'])

def norm(k):return U.normalize('NFC',str(k)).casefold()
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
d=Path(sys.argv[1]);fp=d/'index.html';entry=d.parent/'00_三维重建报告.html';u=entry.read_text();assert u.count('id="lod22-23-r2"')==1,'new section missing';assert 'id="lod22-23-20261227"'in u and 'id="p12-Oc24T5Uq"'in u;part=u.split('id="lod22-23-r2"')[1].split('</section>')[0];assert '未通过'in part and 'D5'in part and 'HOLD'in part and '未验证'in part
src=fp.read_text();a=Tags();a.feed(part);b=Tags();b.feed(src);packet=json.loads(src.split('<script id="packet" type="application/json">')[1].split('</script>')[0]);q=packet['contrast7'];assert not(packet['accept']or packet['transfer']);assert len(a.links)>=4 and a.pics;assert 'private/'not in part and ':// 'not in part
for url in a.links+a.pics:
    path,_,tag=unquote(url).partition('#');loc=entry.parent/path;assert loc.is_file()and d in loc.parents,(url,loc);assert not tag or tag in b.ids or tag.startswith('view=') and tag[5:]in packet['labels'],url
assert len(b.ids)==len(set(b.ids))and not any(k in src for k in ['http://','https://','file:','/Users/','/home/','Bearer ','@@']);assert '../00_三维重建报告.html#lod22-23-r2'in b.links
for url in b.links:
    stem,_,tag=unquote(url).partition('#');assert not stem or (d/stem).is_file(),url
    if not stem and tag:assert tag in b.ids or tag.startswith('view=') and tag[5:]in packet['labels'],url
for u in b.pics:
    assert u.startswith('data:image/png;base64,') or (d/u).is_file(),u
files={'index.html':sys.argv[2]};assert set(v['site']for v in packet['cards'])==set(s['id']for s in packet['scenes'])
for row in packet['scenes']:
    site=row['id'];files['blender/'+site+'.blend']=row['hash'];assert row['holds'] and not row['blender_errors'] and row['rt_status']=='pass';assert q['chain7']['proof'][site]['pending']==row['holds']
for row in packet['cards']:
    for side in ['before','after','photo']:files[('private'if side=='photo'else'views')+'/'+side+'/'+row['id']+'.png']=row['sha'][side]
assert len(files)==83;actual=[k for k in d.rglob('*')if k.is_file()];assert not any(k.is_symlink() for k in d.rglob('*'));assert len(actual)==83 and {norm(k.relative_to(d))for k in actual}=={norm(f)for f in files};assert all(sha(d/name)==x for name,x in files.items());assert q['echo']['stations']==939 and q['echo']['calls']==3756;assert len(q['tests'])==2 and len(q['events'])==939 and len(q['views'])==3 and len(q['chain7']['views'])==25 and q['unions']['both']==38 and q['unions']['either']==48;assert '未通过'in src and '未验证'in src and 'HOLD'in src
print(json.dumps(dict(files=len(files),bytes=sum(k.stat().st_size for k in actual),blends=sum(1 for k in actual if k.suffix=='.blend'),models_B=sum(k.stat().st_size for k in actual if k.suffix=='.blend'),photos=len(list((d/'private/photo').glob('*.png'))),views=len(list((d/'views').rglob('*.png'))),entry_links=len(a.links),entry_images=len(a.pics),fragment_links=len(b.links),sha=sha(fp),fresh_tests=q['echo']['calls'],fresh_changes=q['echo']['differences'],model_accepted=packet['accept'],transfer=packet['transfer'])))
