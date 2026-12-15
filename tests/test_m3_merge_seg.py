import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scratch.m3.merge_seg import digest,merge


def sample(tmp_path):
    tab = tmp_path/"frames.csv"
    tab.write_text("global_index,flight,filename,relative_path,region,split\n88,f,a.jpg,f/a.jpg,A,train\n")
    a = tmp_path/"one"
    a.mkdir()
    info = dict(global_index=88,image="f/a.jpg",source_sha256="s",config_sha256="c",vocab_sha256="v")
    pred = a/"seg_88.npz"
    pred.write_bytes(b"prediction")
    meta = a/"seg_88.json"
    meta.write_text(json.dumps(info))
    (a/"seg_88.done.json").write_text(json.dumps(dict(info,status="complete",
        npz_sha256=digest(pred),json_sha256=digest(meta))))
    return tab,[a],tmp_path/"view","v","c"


def test_publish_and_reuse(tmp_path):
    args = sample(tmp_path)
    a = merge(*args)
    view = args[2]/"A"
    assert len(list(view.iterdir())) == 3 and (view/"seg_88.done.json").is_file()
    assert merge(*args) == a
    (view/"seg_88.npz").unlink()
    with pytest.raises(ValueError, match="existing view"):
        merge(*args)
    assert (view/"seg_88.done.json").exists()


@pytest.mark.parametrize("error", ["duplicate","missing","tamper","holdout"])
def test_invalid_never_published(tmp_path,error):
    args = sample(tmp_path)
    tab,src,target,*_ = args
    if error=="duplicate":
        src.append(src[0])
    if error=="missing":
        (src[0]/"seg_88.done.json").unlink()
    if error=="tamper":
        (src[0]/"seg_88.npz").write_bytes(b"other")
    if error=="holdout":
        tab.write_text(tab.read_text().replace("88","85"))
    with pytest.raises((ValueError,FileNotFoundError),match="88|85"):
        merge(*args)
    assert not target.exists()
