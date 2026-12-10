#!/usr/bin/env python3
"""极简本地标注器：数字键 1–9 填标签、自动跳下一张、实时写回 blank_labels.csv。

用法（在 eval_set/ 目录下，或任意位置指定 --dir）：
    python3 label_tool.py                 # 打开 http://127.0.0.1:8765
    python3 label_tool.py --port 9000
    python3 label_tool.py --dir /path/to/eval_set

只读 `cards/face_XXXXXX.jpg` 与 `blank_labels.csv`；只改 blank_labels.csv 的两列
（human_label、judgeability），其它列原样保留。第一次写入前会存一份 .bak。

快捷键
  1–9          主标签（见页面底部图例）
  Shift+1–9    次标签
  g / b        玻璃幕墙 / 阳台栏杆
  x            几何破碎（清空标签）
  c            看不清（清空标签）
  ← / Backspace 上一张（可改错）
  → / 空格 / s  跳过（不写入）
  0            清空当前行的两个字段

没有第三方依赖，只用标准库。
"""
import argparse
import csv
import json
import os
import shutil
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LABELS = [
    "building_facade_concrete", "bare_soil_land", "asphalt_road",
    "sidewalk_pavement", "grass_lawn", "tree_canopy",
    "shrub_hedge", "car", "farmland_plot",
    "traffic_utility_pole", "pedestrian_bridge", "street_lamp",
    "metal_fence_railing", "construction_site_fence", "water_pond",
    "sports_court", "brick_compound_wall", "rooftop_structures",
    "building_facade_glass", "balcony_railing_metal",
]
KEYS = ["1", "2", "3", "4", "5", "6", "7", "8", "9",
        "!", "@", "#", "$", "%", "^", "&", "*", "(",
        "g", "b"]
KEYMAP = dict(zip(KEYS, LABELS))
ZH = {
    "building_facade_concrete": "建筑立面(混凝土)", "bare_soil_land": "裸土",
    "asphalt_road": "沥青道路", "sidewalk_pavement": "人行道铺装",
    "grass_lawn": "草坪", "tree_canopy": "树冠", "shrub_hedge": "灌木绿篱",
    "car": "汽车", "farmland_plot": "农田", "traffic_utility_pole": "电杆/交通杆",
    "pedestrian_bridge": "人行天桥", "street_lamp": "路灯",
    "metal_fence_railing": "金属栏杆", "construction_site_fence": "施工围挡",
    "water_pond": "水面", "sports_court": "球场", "brick_compound_wall": "砖围墙",
    "rooftop_structures": "屋顶构筑物", "building_facade_glass": "玻璃幕墙",
    "balcony_railing_metal": "阳台栏杆",
}

LOCK = threading.Lock()


class Store:
    def __init__(self, d):
        self.dir = os.path.abspath(d)
        self.csv_path = os.path.join(self.dir, "blank_labels.csv")
        self.cards = os.path.join(self.dir, "cards")
        if not os.path.exists(self.csv_path):
            raise SystemExit(f"找不到 {self.csv_path}")
        with open(self.csv_path, newline="", encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))
        self.fields = ["face_id", "stratum", "human_label", "judgeability"]
        self.backed_up = os.path.exists(self.csv_path + ".bak")

    def save(self):
        with LOCK:
            if not self.backed_up:
                shutil.copy2(self.csv_path, self.csv_path + ".bak")
                self.backed_up = True
            tmp = self.csv_path + ".tmp"
            with open(tmp, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=self.fields)
                w.writeheader()
                for r in self.rows:
                    w.writerow({k: r.get(k, "") for k in self.fields})
            os.replace(tmp, self.csv_path)

    def set(self, face_id, label=None, judge=None, clear=False):
        for r in self.rows:
            if r["face_id"] == str(face_id):
                if clear:
                    r["human_label"] = ""
                    r["judgeability"] = ""
                else:
                    if label is not None:
                        r["human_label"] = label
                        r["judgeability"] = "可判断"
                    if judge is not None:
                        r["human_label"] = ""
                        r["judgeability"] = judge
                self.save()
                return True
        return False

    def snapshot(self):
        done = sum(1 for r in self.rows if (r.get("human_label") or r.get("judgeability")))
        out = []
        for i, r in enumerate(self.rows):
            fid = r["face_id"]
            card = f"face_{int(fid):06d}.jpg"
            out.append(dict(i=i, face_id=fid, stratum=r["stratum"],
                            label=r.get("human_label", ""),
                            judge=r.get("judgeability", ""),
                            card=card if os.path.exists(os.path.join(self.cards, card)) else None))
        return dict(rows=out, total=len(out), done=done)


STORE = None


def page_html():
    return """<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8">
<title>mini-A 标注</title>
<style>
:root{--fg:#111;--dim:#777;--bg:#f7f7f8;--card:#fff;--accent:#0b6}
*{box-sizing:border-box}
body{margin:0;font:15px/1.5 -apple-system,"PingFang SC","Noto Sans CJK SC",sans-serif;background:var(--bg);color:var(--fg)}
header{display:flex;align-items:center;gap:16px;padding:10px 18px;background:#fff;border-bottom:1px solid #e5e5e5;position:sticky;top:0;z-index:5}
h1{font-size:15px;margin:0;font-weight:600}
#bar{flex:1;height:6px;background:#eee;border-radius:3px;overflow:hidden}
#bar > i{display:block;height:100%;width:0;background:var(--accent);transition:width .15s}
#count{font-variant-numeric:tabular-nums;color:var(--dim)}
main{display:grid;grid-template-columns:minmax(0,1fr) 360px;gap:18px;padding:18px;max-width:1500px;margin:0 auto}
#cardbox{background:var(--card);border:1px solid #e5e5e5;border-radius:10px;padding:10px;display:flex;align-items:center;justify-content:center;min-height:420px}
#card{max-width:100%;max-height:86vh;border-radius:6px;cursor:zoom-in}
body.focus main{grid-template-columns:1fr;max-width:none}
body.focus aside{display:none}
body.focus #card{max-height:94vh;cursor:zoom-out}
#meta{padding:4px 2px;color:var(--dim);font-size:13px}
#meta b{color:var(--fg)}
aside{background:var(--card);border:1px solid #e5e5e5;border-radius:10px;padding:14px}
#toast{min-height:24px;font-weight:600;color:var(--accent);margin-bottom:8px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:5px}
.grid.special{grid-template-columns:1fr 1fr}
button{display:flex;gap:6px;align-items:baseline;width:100%;padding:5px 7px;border:1px solid #dfe3e6;background:#fff;border-radius:6px;cursor:pointer;text-align:left;font:13px/1.35 inherit}
button span.cn{display:block;color:#888;font-size:11px}
button span{overflow-wrap:anywhere;min-width:0}
button:hover{background:#f0f8f4;border-color:#b9dccb}
kbd{display:inline-block;min-width:22px;text-align:center;padding:1px 5px;border:1px solid #ccc;border-bottom-width:2px;border-radius:4px;background:#fafafa;font:12px/1.4 ui-monospace,monospace}
.small{color:var(--dim);font-size:12px}
hr{border:0;border-top:1px solid #eee;margin:12px 0}
</style></head>
<body>
<header>
  <h1>mini-A 阶段 5 标注</h1>
  <div id="bar"><i></i></div>
  <div id="count">–</div>
</header>
<main>
  <section>
    <div id="cardbox"><img id="card" alt="card" title="按 f 或点击图片放大/还原"></div>
    <div id="meta"></div>
  </section>
  <aside>
    <div id="toast">&nbsp;</div>
    <div class="grid" id="labels"></div>
    <hr>
    <div class="grid special" id="special"></div>
    <hr>
    <div class="small" id="help">f 或点击图片：放大/还原</div>
  </aside>
</main>
<script>
let S = null, idx = 0;
const $ = s => document.querySelector(s);

function render() {
  const r = S.rows[idx];
  if (!r) { $('#card').removeAttribute('src'); $('#meta').textContent = '没有更多了'; return; }
  const img = $('#card');
  if (r.card) { img.src = '/cards/' + r.card; img.style.display = ''; }
  else { img.removeAttribute('src'); img.style.display = 'none'; }
  $('#meta').innerHTML = `第 <b>${idx + 1}</b> / ${S.total} 张 · face <b>${r.face_id}</b> · ${r.stratum}`
    + (r.card ? '' : ' · <span style="color:#b00">卡片缺失</span>');
  $('#count').textContent = `${S.done} 已标 / ${S.total}`;
  $('#bar > i').style.width = (100 * S.done / S.total) + '%';
  [...document.querySelectorAll('button[data-k]')].forEach(b => {
    b.style.borderColor = (b.dataset.label && b.dataset.label === r.label) ? '#0b6' : '#dfe3e6';
  });
}

async function post(body) {
  const res = await fetch('/label', {method: 'POST', headers: {'Content-Type': 'application/json'},
                                     body: JSON.stringify(body)});
  return res.json();
}

async function setLabel(label) {
  const r = S.rows[idx];
  await post({face_id: r.face_id, label});
  r.label = label; r.judge = '可判断';
  S.done = S.rows.filter(x => x.label || x.judge).length;
  toast('已保存：' + label);
  next();
}
async function setJudge(j) {
  const r = S.rows[idx];
  await post({face_id: r.face_id, judge: j});
  r.label = ''; r.judge = j;
  S.done = S.rows.filter(x => x.label || x.judge).length;
  toast('已保存：' + j);
  next();
}
async function clearRow() {
  const r = S.rows[idx];
  await post({face_id: r.face_id, clear: true});
  r.label = ''; r.judge = '';
  S.done = S.rows.filter(x => x.label || x.judge).length;
  toast('已清空本行');
  render();
}
function toast(t) { $('#toast').textContent = t; setTimeout(() => { if ($('#toast').textContent === t) $('#toast').innerHTML = '&nbsp;'; }, 1200); }
function next() { if (idx < S.total - 1) idx++; render(); }
function prev() { if (idx > 0) idx--; render(); }

function firstUnlabeled() {
  const i = S.rows.findIndex(r => !r.label && !r.judge);
  return i < 0 ? 0 : i;
}

const FW = {'１':'1','２':'2','３':'3','４':'4','５':'5','６':'6','７':'7','８':'8','９':'9','０':'0',
             '！':'!','＠':'@','＃':'#','＄':'$','％':'%','＾':'^','＆':'&','＊':'*','（':'('};
window.addEventListener('keydown', e => {
  if (e.metaKey || e.ctrlKey || e.altKey || e.isComposing) return;
  let k = e.key;
  if (FW[k]) k = FW[k];
  if (KEYMAP[k]) { e.preventDefault(); setLabel(KEYMAP[k]); return; }
  if (k === 'x') { e.preventDefault(); setJudge('几何破碎'); return; }
  if (k === 'c') { e.preventDefault(); setJudge('看不清'); return; }
  if (k === '0') { e.preventDefault(); clearRow(); return; }
  if (k === 'Backspace' || k === 'ArrowLeft') { e.preventDefault(); prev(); return; }
  if (k === 'ArrowRight' || k === ' ' || k === 's') { e.preventDefault(); next(); return; }
  if (k === 'f') { e.preventDefault(); document.body.classList.toggle('focus'); return; }
});

let KEYMAP = {};
function buildUI(meta) {
  KEYMAP = meta.keymap;
  const L = $('#labels');
  meta.labels.forEach(([k, label]) => {
    const b = document.createElement('button');
    b.dataset.k = k; b.dataset.label = label;
    b.innerHTML = `<kbd>${k === '!' ? 'S1' : k === '@' ? 'S2' : k === '#' ? 'S3' : k === '$' ? 'S4' : k === '%' ? 'S5' : k === '^' ? 'S6' : k === '&' ? 'S7' : k === '*' ? 'S8' : k === '(' ? 'S9' : k}</kbd><span><span>${label}</span><span class="cn">${meta.zh[label] || ''}</span></span>`;
    b.onclick = () => setLabel(label);
    L.appendChild(b);
  });
  const X = $('#special');
  X.className = 'grid special';
  [['x', '几何破碎'], ['c', '看不清'], ['0', '清空本行']].forEach(([k, t]) => {
    const b = document.createElement('button');
    b.innerHTML = `<kbd>${k}</kbd><span>${t}</span>`;
    b.onclick = () => (k === '0' ? clearRow() : setJudge(t));
    X.appendChild(b);
  });
  const H = document.createElement('button');
  H.innerHTML = `<kbd>←</kbd><span>上一张（改错）</span>`;
  H.onclick = prev; X.appendChild(H);
  const N = document.createElement('button');
  N.innerHTML = `<kbd>→</kbd><span>跳过（不写入）</span>`;
  N.onclick = next; X.appendChild(N);
}

$('#card').addEventListener('click', () => document.body.classList.toggle('focus'));

(async () => {
  const meta = await (await fetch('/meta')).json();
  buildUI(meta);
  S = meta.state;
  idx = firstUnlabeled();
  render();
})();
</script>
</body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        p = self.path.split("?")[0]
        if p in ("/", "/index.html"):
            return self._send(200, page_html(), "text/html; charset=utf-8")
        if p == "/meta":
            labels = [[k, l] for k, l in KEYMAP.items()]
            return self._send(200, json.dumps(
                dict(labels=labels, zh=ZH, keymap=KEYMAP, state=STORE.snapshot()),
                ensure_ascii=False))
        if p.startswith("/cards/"):
            name = os.path.basename(p[len("/cards/"):])
            fp = os.path.join(STORE.cards, name)
            if os.path.exists(fp):
                with open(fp, "rb") as f:
                    return self._send(200, f.read(), "image/jpeg")
            return self._send(404, b"no card", "text/plain")
        return self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path != "/label":
            return self._send(404, b"not found", "text/plain")
        n = int(self.headers.get("Content-Length", 0))
        try:
            data = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            return self._send(400, json.dumps(dict(ok=False, error="bad json")))
        ok = STORE.set(data.get("face_id"), label=data.get("label"),
                       judge=data.get("judge"), clear=bool(data.get("clear")))
        return self._send(200, json.dumps(dict(ok=ok, **STORE.snapshot()), ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    global STORE
    STORE = Store(a.dir)
    s = STORE.snapshot()
    print(f"[label_tool] {s['total']} 行，已标 {s['done']}；目录 {STORE.dir}")
    print(f"[label_tool] http://127.0.0.1:{a.port}/")
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    if not a.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(f"http://127.0.0.1:{a.port}/")).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[label_tool] 已退出；CSV 已实时保存")


if __name__ == "__main__":
    main()
