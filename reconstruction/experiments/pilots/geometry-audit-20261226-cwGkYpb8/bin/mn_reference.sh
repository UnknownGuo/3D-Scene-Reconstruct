#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
trap 'echo $? > "$W/logs/mn_reference.exit"' EXIT
cd products/phase2/reference
url='https://minedbuildings.z5.web.core.windows.net/legacy/usbuildings-v2/Minnesota.geojson.zip'
printf '%s\n' "$url" > SOURCE_URL
test ! -e Minnesota.geojson.zip
curl -4 -fsSL --retry 4 --retry-all-errors --retry-delay 6 --connect-timeout 15 --max-time 600 -D response.txt -o state.partial "$url"
"$V" - <<'PY'
from foundation import *
import zipfile,base64,hashlib,re
z=Path('state.partial')
head=Path('response.txt').read_text();m=re.search(r'(?im)^content-length: *(\d+)',head)
need(m is None or z.stat().st_size==int(m.group(1)),'zip size')
md=re.search(r'(?im)^content-md5: *(\S+)',head)
if md:
 with z.open('rb')as f:need(hashlib.file_digest(f,'md5').digest()==base64.b64decode(md.group(1)),'MD5 from server')
with zipfile.ZipFile(z)as f:
 need(f.testzip()is None,'zip CRC')
 save('zip.json',dict(source=Path('SOURCE_URL').read_text().strip(),bytes=z.stat().st_size,md5_attested=md is not None,digest=digest(z),names=f.namelist(),use='independent planimetric proxy, excluded from model generation',license='Microsoft US Building Footprints, ODbL',description='https://github.com/Microsoft/USBuildingFootprints'))
z.rename('Minnesota.geojson.zip')
PY
cat zip.json
