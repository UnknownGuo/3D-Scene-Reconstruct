// Run after building the atlas. Private and live tests are opt-in.
const { chromium } = require("playwright-core");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const assert = require("node:assert/strict");
process.chdir(path.dirname(__dirname));
const local = pathToFileURL(path.resolve("site/dist/index.html")).href;
const gallery = pathToFileURL(path.resolve("../reports/M3_M4_接管_20261215/全A粗模/核查/照片对照.html")).href;
const cases = {
  productLoad: async function(page) {
    const urls=[];
    page.on("request",r=>urls.push(r.url()));
    await page.goto(local);
    const pic=page.locator("#articleWrap .atlas-fig img").first();
    await pic.evaluate(im=>im.decode());
    assert.equal(await page.evaluate(()=>state.id),"P0");
    assert.deepEqual(urls.map(u=>new URL(u).pathname.split("/").pop()).filter(n=>/^(data-|view-mesh|street|l1[.])|[.](?:png|webp|jpg|svg|blend)$/i.test(n)),["fig_region_view.webp"]);
    assert(!await page.evaluate(()=>Boolean(ATLAS.towers||ATLAS.surface)));
    assert((await page.locator("#articleWrap").innerText()).includes("全 A 区"));
    assert.equal(await page.locator("#treeSvg [data-id=P2B]").count(),1);
  },
  readingAndLoad: async function(page) {
    page.setDefaultTimeout(6000);
    const urls=[];
    page.on("request",request=>urls.push(request.url()));
    const names=()=>urls.map(s=>new URL(s).pathname.split("/").pop());
    // This assertion describes the archived research tree. Its home now has an explicit URL.
    await page.goto(local+"#node=M0");
    await page.locator("#articleWrap .atlas-fig img").first().evaluate(im=>im.decode());
    await page.waitForTimeout(160);
    assert.equal(names().filter(v=>v.endsWith(".svg")).length,1);
    assert(!names().some(v=>/^(data-|view-mesh|street|l1\.)|\.(png|webp|jpg)$/i.test(v)));
    console.log("First screen",names());
    assert(!await page.evaluate(()=>Boolean(ATLAS.towers||ATLAS.surface)));
    const docs=await page.evaluate(()=>{
      const ids=ATLAS.order.filter(id=>!document.querySelector("#rep-"+id+" .chapter-copy > p:first-child > strong")?.textContent.endsWith("？"));
      const links=[...document.querySelectorAll("#fullReportWrap .node-link")];
      return [ids,links.filter(a=>!N[a.hash.slice(6)]).map(a=>a.hash),links.length];
    });
    assert.deepEqual(docs.slice(0,2),[[],[]]);
    assert(docs[2]>200);
    console.log("Question first + internal links",docs[2]);
    await page.locator('#articleWrap [href="#node=D-09"]').first().click();
    await page.locator('.surf-obj').waitFor();
    assert.equal(names().filter(v=>v.startsWith("data-surface-")).length,1);
    assert(!names().some(v=>v.startsWith("data-towers-")));
    await page.goto(local+"#node=3B-16&case=C47");
    await page.locator(".tower-study").waitFor();
    assert.equal(names().filter(v=>v.startsWith("data-towers-")).length,1);
    await page.goto(local+"#node=3C");
    await page.locator(".goto-steps").click();
    assert(await page.locator("#articleWrap .step-set button").first().evaluate(b=>document.activeElement===b&&b.getBoundingClientRect().top<innerHeight));
    await page.goto(local+"#node=M1");
    const pic=page.locator("#articleWrap .atlas-fig img").first();
    await pic.evaluate(im=>im.decode());
    assert((await pic.getAttribute("src")).endsWith(".webp"));
    assert(!names().includes("fig_1c_l1_mesh.png"));
    await pic.click();
    await page.locator("#lightboxImg").evaluate(im=>im.decode());
    assert(names().includes("fig_1c_l1_mesh.png"));
    await page.keyboard.press("Escape");
    await page.locator("#reportToggleBtn").click();
    await page.locator('#rep-register a[href="#node=R1"]').first().click();
    assert(await page.locator("#rep-R1").evaluate(r=>r.getBoundingClientRect().top<innerHeight));
    await page.locator("#reportToggleBtn").click();
    await page.setViewportSize({width:320,height:700});
    await page.goto(local+"#node=2A");
    await page.locator(".prose .compact").first().waitFor();
    for(const selector of [".toolbar",".prose .compact"]){
      assert(await page.locator(selector).first().evaluate(el=>el.scrollWidth<=el.clientWidth+1));
    }
    const offline=pathToFileURL(path.resolve("丽水三维重建_进展图谱.html")).href;
    urls.length=0;
    await page.goto(offline+"#node=D-09&item=V312");
    await page.locator(".surf-obj").waitFor();
    await page.goto(offline+"#node=3B-16&case=C47");
    await page.locator(".tower-study").waitFor();
    assert(!urls.some(s=>/^https?:/.test(s)));
    assert(!names().some(v=>v.startsWith("data-")));
  },
  croppedModels: async function(page){
    page.setDefaultTimeout(6500);
    const loaded=[];
    page.on("request",r=>loaded.push(new URL(r.url()).pathname));
    const offline=pathToFileURL(path.resolve("丽水三维重建_进展图谱.html")).href;
    // Count actual draws to detect a return to an idle animation loop.
    await page.addInitScript(()=>{
      window.draws=0;
      if(window.WebGL2RenderingContext){
        const upload=WebGL2RenderingContext.prototype.bufferData;
        WebGL2RenderingContext.prototype.bufferData=function(target,data,...rest){
          if(!window.meshDigest&&data instanceof Float32Array&&data.length>300000&&data.some(v=>v<0)){
            window.meshDigest=crypto.subtle.digest("SHA-256",data).then(buf=>
              Array.from(new Uint8Array(buf),v=>v.toString(16).padStart(2,"0")).join(""));
          }
          return upload.call(this,target,data,...rest);
        };
        const original=WebGL2RenderingContext.prototype.drawArrays;
        WebGL2RenderingContext.prototype.drawArrays=function(...args){
          window.draws++;return original.apply(this,args);
        };
      }
    });
    for(const [id,mode,size,width,file] of [["1C","shape",40286,1340,local],["1C","shape",40286,375,local],["3B","shape",56948,1024,local],
      ["3E-06","proof",56948,375,local],["D-01","color",56948,320,local],["2B","color",40286,320,offline]]){
      await page.setViewportSize({width,height:782});
      await page.goto(file+"#node="+id);
      const action=page.locator(".sample-view button");
      await action.waitFor();
      assert.equal(await page.locator("iframe").count(),0);
      if(!loaded.some(s=>s.endsWith("/l1.html")))assert(!loaded.some(s=>s.endsWith("/view-mesh.js")));
      await action.click();
      const frame=page.frameLocator(".sample-view iframe");
      const canvas=frame.locator("canvas");
      await canvas.waitFor();
      const header=await frame.locator("header").boundingBox();
      assert(header&&header.y>=0&&header.y+header.height<=782,"preview controls must be visible on open");
      assert.equal(await frame.locator("button[aria-pressed=true]").getAttribute("data-mode"),mode);
      assert.equal(await frame.locator("#data").getAttribute("data-faces"),String(size));
      for(const [view,count] of [["color",8],["proof",3],["shape",0]]){
        await frame.locator('[data-mode="'+view+'"]').click();
        assert.equal(await frame.locator("footer span").count(),count);
        assert(await canvas.evaluate(c=>{
          const doc=c.ownerDocument;
          return c.width<=1200&&doc.documentElement.scrollWidth<=doc.documentElement.clientWidth+1&&doc.querySelector("footer").getBoundingClientRect().bottom<=doc.documentElement.clientHeight+1;
        }));
      }
      await frame.locator("#top").click();
      await frame.locator("#reset").click();
      const rendered=await canvas.evaluate(async c=>{
        const w=c.ownerDocument.defaultView;
        const frames=async n=>{for(let i=0;i<n;i++)await new Promise(r=>w.requestAnimationFrame(r))};
        await frames(3);const d=w.draws;await frames(6);return [d,w.draws];
      });
      assert(rendered[0]>0&&rendered[0]===rendered[1]);
      // Hash the exact, ordered float32 positions passed to WebGL against the
      // independently decoded local reference. A wrong delta or index fails here.
      const expected={
        40286:"097798e22c92c1951c0327b0a28c40d8cd44916e8417d3ca4cd2b87c3e98f361",
        56948:"47032f4e69d7aeb73183cff001db1cfc326370089de062081a49ce448a0cbdb9"
      };
      assert.equal(await canvas.evaluate(c=>c.ownerDocument.defaultView.meshDigest),expected[size]);
      await action.click();
      assert.equal(await page.locator("iframe").count(),0);
      console.log("Preview",id,width,size,mode,"idle frames redraws",rendered[1]-rendered[0]);
    }
  },

  hostedPreviews: async function(page){
    // Exercise the web path without a connection. Alter the first response to
    // verify that an obsolete or incomplete sample never reaches the viewer.
    page.setDefaultTimeout(5500);
    let bad=true, opened=0;
    await page.route("https://atlas.test/**",route=>{
      const file=new URL(route.request().url()).pathname.slice(1)||"index.html";
      if(file==="street.html"&&bad)return route.fulfill({body:"incomplete",contentType:"text/html"});
      if(file==="view-mesh.js")opened++;
      return route.fulfill({path:path.resolve("site/dist",file)});
    });
    await page.goto("https://atlas.test/#node=D-01");
    const action=page.locator(".sample-view button");
    const frame=page.frameLocator(".sample-view iframe");
    await action.click();
    await page.getByText(/三维文件尚未完整载入/).waitFor();
    assert.equal(opened,0);
    await action.click();
    bad=false;
    await action.click();
    await frame.locator("canvas").waitFor();
    assert.equal(opened,1);
    const scene=page.frames().find(f=>f.parentFrame()===page.mainFrame()).url();
    assert(scene.startsWith("blob:"));
    // Changing nodes must release the object URL and its decoded geometry.
    await page.goto("https://atlas.test/#node=1C");
    await page.locator(".article-title").filter({hasText:"340 张近景"}).waitFor();
    assert.equal(await page.locator("iframe").count(),0);
    assert(await page.evaluate(async src=>{try{await fetch(src);return false}catch{return true}},scene));
    await action.click();
    await frame.locator("canvas").waitFor();
    assert.equal(await frame.locator("[aria-pressed=true]").getAttribute("data-mode"),"shape");
    await action.click();
    assert.equal(await page.locator("iframe").count(),0);
    console.log("Checked payload integrity, preview retry and release on navigation");
  },

  sampleReading: async function (page) {
    page.setDefaultTimeout(5000);
    const requests = [];
    page.on("request", r=>requests.push(r.url()));
    await page.goto(local+"#node=M0");
    await page.locator('[data-id="2A"]').click();
    assert.equal(await page.locator("#articleWrap ol .go").count(), 5);
    assert.equal(await page.locator("#articleWrap table i").count(), 8);
    await page.locator('#articleWrap ol [data-go="2A-01"]').click();
    assert.match(await page.locator(".article-title").innerText(), /分类类别及判定规则/);
    await page.locator('[data-id="2B"]').click();
    assert(!requests.some(u=>u.endsWith("/l1.html")));
    await page.locator(".sample-view button").click();
    await page.frameLocator(".sample-view iframe").locator("canvas").waitFor();
    assert.equal(requests.filter(u=>u.endsWith("/l1.html")).length,1);
    await page.locator(".sample-view button").click();
    assert.equal(await page.locator("iframe").count(),0);
  },
  localArea: async function (page) {
    const fs = require("node:fs/promises");
    const url = pathToFileURL(
      path.resolve("../reports/M3_M4_接管_20261215/全A粗模/核查/分区随机复核.html"),
    ).href;
    const outside = [];
    page.on("request", (r) => {
      if (/^https?:/.test(r.url())) outside.push(r.url());
    });
    page.setDefaultTimeout(5000);
    await page.goto(url);
    const pair = (i) => page.waitForSelector('#left[data-pair="' + i + '"]');
    await pair(1);
    const [validated, stable] = await page.evaluate(async () => {
      if (
        Object.keys(data).sort().join() !== "n,plates,sample,width" ||
        data.n !== 222 ||
        data.plates.length !== 12 ||
        data.width !== 186 ||
        !answers.every((v) => v === null)
      )
        return [0, false];
      const diag = document.createElement("canvas");
      const g = diag.getContext("2d", { willReadFrequently: true });
      let done = 0;
      for (const [idx, src] of data.plates.entries()) {
        const img = new Image();
        img.src = src;
        await img.decode();
        if (img.naturalWidth !== 1520 || img.naturalHeight !== (idx === 11 ? 209 : 1045))
          return [done, false];
        diag.width = img.naturalWidth;
        diag.height = img.naturalHeight;
        g.drawImage(img, 0, 0);
        for (let row = 0; row < img.height / 209; row++) {
          for (let col = 0; col < 4 && done < 222; col++) {
            await show(done);
            for (const [j, name] of ["left", "right"].entries()) {
              const c = document.getElementById(name);
              if (Number(c.dataset.pair) !== done + 1) return [done, false];
              const got = c.getContext("2d").getImageData(0, 0, 186, 186).data;
              const want = g.getImageData(380 * col + 186 * j, 209 * row, 186, 186).data;
              for (let k = 0; k < want.length; k++) if (got[k] !== want[k]) return [done, false];
            }
            done++;
          }
        }
      }
      await Promise.all([show(4), show(220), show(0)]);
      return [done, document.getElementById("left").dataset.pair === "1" && at === 0 && ready];
    });
    assert.deepEqual([validated, stable], [222, true]);
    await page.keyboard.press("0");
    await page.keyboard.press("Enter");
    await pair(2);
    await page.locator("#options button[value='4']").click();
    await page.keyboard.press("ArrowLeft");
    await pair(1);
    assert.match(await page.locator("#current").innerText(), /难辨/);
    await page.locator("#jump").fill("222");
    await page.locator("#jump").press("Enter");
    await pair(222);
    assert(await page.locator("#next").isDisabled());
    await page.keyboard.press("7");
    await page.reload();
    await pair(222);
    await page.locator("#skip").click();
    await pair(3);
    const wait = page.waitForEvent("download");
    await page.locator("#save").click();
    const download = await wait;
    const result = JSON.parse(await fs.readFile(await download.path(), "utf8"));
    assert.deepEqual(Object.keys(result).sort(), ["answers", "sample", "version"]);
    assert.equal(result.sample, "2f23aa1dbcea9294ad008e90339c45d3b6108810bcaae3f8d532bc5015045cc0");
    assert.equal(result.answers.length, 222);
    assert.deepEqual(
      result.answers.filter((v) => v !== null),
      [0, 4, 7],
    );
    const resume = async (obj, match) => {
      await page
        .locator("#file")
        .setInputFiles({
          name: "resume.json",
          mimeType: "application/json",
          buffer: Buffer.from(JSON.stringify(obj)),
        });
      await page.waitForFunction((s) => document.getElementById("storage").textContent.includes(s), match);
    };
    await page.locator("#prev").click();
    await pair(2);
    await page.locator("#clear").click();
    await resume({ ...result, sample: "stale" }, "不符");
    assert.equal(await page.evaluate(() => answers[1]), null);
    await resume(result, "已合并");
    await pair(3);
    assert.deepEqual(await page.evaluate(() => answers), result.answers);
    await resume({ ...result, answers: Array(222).fill(8) }, "不符");
    assert.deepEqual(await page.evaluate(() => answers), result.answers);
    for (const width of [360, 390, 800, 1360]) {
      await page.setViewportSize({ width, height: 812 });
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      await page.locator("#right").click();
      assert(await page.locator("dialog[open]").isVisible());
      await page.locator("#close").click();
    }
    assert.deepEqual(outside, []);
    console.log("All 222 unlabelled pairs pixel matched, draft and file resume tested, no remote requests");
  },
  overview: async function (page) {
    page.setDefaultTimeout(4000);
    for (const [width, height] of [[1440, 900], [1280, 720], [995, 760], [390, 844], [320, 670]]) {
      await page.setViewportSize({width, height});
      await page.goto(local+"#node=M0");
      await page.reload();
      const desktop = width > 960;
      if(!desktop)await page.locator('[data-mob="graph"]').click();
      const root = desktop ? "#treeSvg .node-g" : "#mobileIndex .tree-item";
      const all = await page.evaluate(() => ATLAS.order.filter(id => !product(id)&&N[id].kind !== "step"));
      const grab = () => page.locator(root).evaluateAll(items => items.map(b => b.dataset.id || b.dataset.go));
      assert.deepEqual(await grab(), all);
      assert.equal(await page.locator("#mobileIndex").isVisible(), !desktop);
      if (desktop) {
        const clips = await page.evaluate(() => {
          const bad = [], bounds = wrap.getBoundingClientRect();
          for (const node of svg.querySelectorAll(".node-g")) {
            const r = node.querySelector("rect").getBoundingClientRect();
            if (r.left < bounds.left || r.right > bounds.right || r.top < bounds.top || r.bottom > bounds.bottom)
              bad.push(node.dataset.id);
            const words = [...node.querySelectorAll(".node-code,.node-label,.node-sub")].map(t=>t.getBBox());
            for (let i=0;i<words.length;i++) for (const b of words.slice(i+1)) {
              const a=words[i];
              if (Math.min(a.x+a.width,b.x+b.width)-Math.max(a.x,b.x)>1 &&
                  Math.min(a.y+a.height,b.y+b.height)-Math.max(a.y,b.y)>2)
                bad.push(node.dataset.id+" overlap");
            }
          }
          return bad;
        });
        assert.deepEqual(clips, []);
        await page.locator('[data-toggle="M2"]').click();
        assert.equal(await page.locator('[data-id="2A"]').count(), 0);
        await page.locator('[data-toggle="M2"]').click();
        await page.locator('[data-id="3E"]').click();
      } else {
        assert(await page.evaluate(()=>document.getElementById("mobileIndex").scrollWidth<=innerWidth));
        await page.locator('#mobileIndex [data-go="3E"]').click();
      }
      assert.deepEqual(await grab(), all);
      await page.locator('#articleWrap [data-go="3E-02"]').click();
      assert.equal(await page.evaluate(()=>state.id),"3E-02");
      await page.locator('[data-filter="all"]').click();
      assert.deepEqual(await grab(), all);
      assert(await page.locator(root).first().isVisible());
      assert.equal(await page.evaluate(()=>state.id),"M0");
      console.log("Tree and return", width, all.length);
    }
  },
  navigation: async function (page) {
    page.setDefaultTimeout(3000);

    await page.goto(local);
    const info = await page.evaluate(async () => {
      let errs = [],
        num = 0;
      const count = Object.keys(N).length;
      for (const id of ATLAS.order) {
        selectNode(id, false, false);
        fit();
        const p = svg.querySelector('[data-id="' + id + '"]');
        if (!p || !article.querySelector(".article-title")?.textContent.includes(N[id].title))
          errs.push("missing " + id);
        if (p) {
          const r = p.querySelector("rect").getBBox();
          for (const key of [".node-label", ".node-code", ".node-sub"]) {
            const n = p.querySelector(key);
            if (!n) continue;
            const box = n.getBBox();
            if (
              box.x + box.width > r.width + 0.5 ||
              box.x < 0 ||
              (key === ".node-sub" &&
                box.x <
                  p.querySelector(".node-code").getBBox().x + p.querySelector(".node-code").getBBox().width + 2)
            )
              errs.push("clip " + id + " " + key);
          }
        }
        if (reader.scrollWidth > reader.clientWidth + 1) errs.push("reader " + id);
        num++;
      }
      const imgs = [...document.querySelectorAll("#fullReportWrap img")];
      await Promise.all(
        imgs.map(async (i) => {
          i.loading = "eager";
          try {
            await i.decode();
          } catch {
            errs.push(i.src);
          }
        }),
      );
      for (const a of document.querySelectorAll("[data-go]"))
        if (!N[a.dataset.go]) errs.push("link " + a.dataset.go);
      return {
        errs,
        num,
        count,
        imgs: imgs.length,
        steps: ATLAS.order.filter((i) => N[i].kind === "step").length,
        q: ATLAS.queueHeadline,
        current: job,
      };
    });
    console.log(info);
    for (const f of ["risk", "bug", "all"]) {
      await page.locator('[data-filter="' + f + '"]').click();
      console.log(f, await page.locator(".node-g").count());
      if (f !== "all")
        assert.equal(await page.locator('.node-g[data-id^="' + (f === "risk" ? "R" : "B") + '"]').count(), 4);
    }
    await page.locator("#btnNow").click();
    assert.equal(await page.evaluate(() => state.id), info.current);
    await page.locator('[data-id="3B"]').click();
    assert.equal(await page.locator("#articleWrap .queue-drawer tbody tr").count(), 21);
    await page.locator("#articleWrap .queue-drawer summary").click();
    console.log(await page.locator("#articleWrap .queue-drawer tbody tr").first().innerText());
    await page.locator("#articleWrap .queue-drawer tbody tr button").nth(2).click();
    await page.locator("#reportToggleBtn").click();
    assert.equal(await page.locator("#fullReportWrap .report-sec").count(), info.count + 1);
    await page.locator("#reportToggleBtn").click();
    await page.locator('[data-id="3A"]').click();
    await page.locator("#articleWrap .fig-zoom-btn").first().click();
    assert.equal(await page.locator(".lightbox.open").count(), 1);
    await page.keyboard.press("Escape");
    await page.setViewportSize({ width: 375, height: 748 });
    await page.waitForTimeout(100);
    assert.deepEqual(
      await page.evaluate(() => {
        const errors = [];
        for (const id of ATLAS.order) {
          selectNode(id, true, false);
          if (reader.scrollWidth > reader.clientWidth + 1 || document.body.scrollWidth > innerWidth + 1)
            errors.push(id);
        }
        return { mobile: errors };
      }),
      { mobile: [] },
    );
    assert.equal(info.errs.length, 0);
  },
  previews: async function (page) {
    page.setDefaultTimeout(4000);

    await page.goto(local + "#node=M0");
    for (let i = 0; i < 4; i++) {
      await page.locator(".proof-tile").nth(i).click();
      assert.equal(await page.locator(".lightbox.open").count(), 1);
      await page.keyboard.press("Escape");
    }
    await page.evaluate(() => selectNode("3B-12", true, false));
    const range = page.locator(".proof-compare input");
    await range.focus();
    await page.keyboard.press("Home");
    assert.equal(await range.inputValue(), "0");
    await page.keyboard.press("End");
    assert.equal(await range.inputValue(), "100");
    await range.fill("38");
    await page.locator(".proof-compare").evaluate((n) => n.scrollIntoView({ block: "start" }));
    await page.waitForTimeout(150);
    const checks = await page.locator(".proof-pair img").evaluateAll(async (imgs) => {
      await Promise.all(imgs.map((i) => i.decode()));
      return imgs.map((i) => [
        i.naturalWidth,
        i.naturalHeight,
        i.width,
        i.height,
        i.getBoundingClientRect().top,
        i.getBoundingClientRect().left,
      ]);
    });
    console.log(checks);
    assert.deepEqual(checks[0], checks[1]);
    const box = await page.locator(".proof-pair").boundingBox();
    await page.mouse.move(box.x + box.width * 0.38, box.y + box.height / 2);
    await page.mouse.down();
    await page.mouse.move(box.x + box.width * 0.73, box.y + box.height / 2);
    await page.mouse.up();
    assert.equal(await range.inputValue(), "73");
    await page.waitForTimeout(80);
    for (let i = 0; i < 2; i++) {
      await page.locator(".proof-full .fig-zoom-btn").nth(i).click();
      assert.equal(await page.locator(".lightbox.open").count(), 1);
      await page.keyboard.press("Escape");
    }
  },
  periphery: async function (page) {
    page.setDefaultTimeout(3200);
    await page.goto(local + "#node=L3-03&tile=P56");
    const state1 = await page.evaluate(() => document.querySelector(".block-read").textContent);
    assert.ok(state1.includes("P56") && state1.includes("2,079"));
    const errs = await page.evaluate(() => {
      const e = [];
      for (const m of document.querySelectorAll(".block-menu button")) {
        m.click();
        for (const k of document.querySelectorAll(".block-grid button")) {
          k.click();
          if (
            !document.querySelector(".block-read strong")?.textContent.includes(k.textContent) ||
            k.getAttribute("aria-pressed") !== "true" ||
            location.hash.split("tile=")[1] !== k.textContent
          )
            e.push(k.textContent);
        }
      }
      return [document.querySelectorAll(".block-grid button").length, e];
    });
    assert.deepEqual(errs, [66, []]);
    console.log("4 x 66 passed");
    await page.locator(".block-menu button").first().click();
    await page.locator(".block-grid button").filter({ hasText: "P60" }).click();
    await page.locator(".block-review").evaluate((n) => n.scrollIntoView({ block: "center" }));
    await page.waitForTimeout(80);
    await page.locator(".block-print").click();
    assert.equal(await page.locator(".lightbox.open").count(), 1);
    await page.waitForTimeout(80);
    await page.keyboard.press("Escape");
    await page.setViewportSize({ width: 375, height: 812 });
    await page.waitForTimeout(120);
    await page.locator(".block-review").evaluate((n) => n.scrollIntoView({ block: "start" }));
    await page.waitForTimeout(80);
  },
  buildings: async function (page) {
    page.setDefaultTimeout(3800);
    for (const [width, height] of [
      [1460, 950],
      [390, 840],
    ]) {
      await page.setViewportSize({ width, height });
      await page.goto(local + "#node=3E-10&case=C47");
      await page.reload();
      await page.locator(".body-study").waitFor();
      assert.ok((await page.locator(".body-focus").innerText()).includes("418.25"));
      await page.locator('[data-case="C18"]').click();
      assert.ok((await page.locator(".body-focus").innerText()).includes("5 处树冠"));

      await page.locator(".body-control select").focus();
      await page.keyboard.press("ArrowDown");
      await page.keyboard.press("Enter");
      assert.equal(await page.evaluate(() => state.id), "3E-10");
      await page.locator("select").selectOption("C19");
      assert.equal(await page.locator("select").inputValue(), "C19");
      const values = await page.evaluate(() => {
        const errors = [];
        const sel = article.querySelector("select");
        for (const r of ATLAS.buildings) {
          sel.value = r.id;
          sel.dispatchEvent(new Event("change"));
          const text = article.querySelector(".body-focus").innerText;
          if (
            !text.includes(r.id) ||
            !text.includes(r.roof.toFixed(2) + "%") ||
            !location.hash.endsWith("case=" + r.id) ||
            article.scrollWidth - article.clientWidth > 2 ||
            article.querySelectorAll(".body-hot [aria-pressed=true]").length !== Number(r.trial != "unchanged")
          )
            errors.push(r.id);
        }
        return [sel.options.length, errors];
      });
      assert.deepEqual(values, [53, []]);
      console.log("all 53 and keyboard passed", width);
    }
  },
  feedback: async function (page) {
    page.setDefaultTimeout(3500);

    for (const width of [1440, 360]) {
      await page.setViewportSize({ width, height: 800 });
      await page.goto(local + "#node=M0");
      await page.reload();
      const btn = page.locator(".quick-study button");
      assert.equal(await btn.count(), 5);
      await btn.nth(3).click();
      assert.equal(await page.evaluate(() => state.id), "L3-04");
      const box = page.locator(".review-paths details");
      assert.equal(await box.count(), 5);
      for (let i = 0; i < 5; i++) {
        await box.nth(i).locator("summary").click();
        assert.equal(await box.nth(i).locator("button").count(), 2);
      }
      const paths = await page
        .locator(".review-paths [data-go]")
        .evaluateAll((a) => a.map((e) => e.dataset.go));
      for (const x of paths) {
        await page.evaluate(() => selectNode("L3-04", true, false));
        const b = page.locator('.review-paths [data-go="' + x + '"]').first();
        await b.locator("xpath=ancestor::details/summary").click();
        await b.click();
        assert.equal(await page.evaluate(() => state.id), x);
      }
      await page.evaluate(() => selectNode("M0", true, false));
      await btn.nth(4).click();
      assert.equal(await page.locator("#articleWrap .step-entry").count(), 10);
      await page.locator('#articleWrap [data-go="D-04"]').click();
      assert.ok((await page.locator(".article-title").innerText()).includes("轻量"));
      console.log("review routes", width, paths.length, "ok");
    }
  },
  recentLinks: async function (page) {
    page.setDefaultTimeout(3000);

    for (const width of [1280, 980, 550, 360]) {
      await page.setViewportSize({ width, height: 776 });
      await page.goto(local + "#node=M0");
      await page.reload();
      const btn = page.locator(".recent-checks button");
      assert.equal(await btn.count(), 3);
      const shape = await page
        .locator(".recent-checks")
        .evaluate((s) => [s.scrollWidth, s.clientWidth, s.clientHeight]);
      assert.ok(shape[0] <= shape[1] + 1);
      const ids = await btn.evaluateAll((a) => a.map((k) => k.dataset.go));
      for (let i = 0; i < 3; i++) {
        await btn.nth(i).click();
        assert.equal(await page.evaluate(() => state.id), ids[i]);
        await page.evaluate(() => selectNode("M0", true, false));
      }
      console.log(width, shape, ids);
    }
  },
  topicGroups: async function (page) {
    page.setDefaultTimeout(4500);
    for (const width of [1366, 995, 375]) {
      await page.setViewportSize({ width, height: 768 });
      await page.goto(local + "#node=3C-14");
      await page.reload();
      const spec = await page.evaluate(() => ATLAS.stepTopics);
      for (const [key, topics] of Object.entries(spec)) {
        await page.evaluate((k) => selectNode(k, false, false), key);
        const keys = await page.evaluate((k) => steps(N[k]).map((n) => n.id), key);
        const firsts = topics.map((s) => keys.indexOf(s[0]));
        if (width > 960) {
          for (let j = 0; j < topics.length; j++) {
            const topic = topics[j][0];
            const hit = page.locator('[data-topic="' + topic + '"]');
            if (j % 2 === 0) await hit.click();
            else await hit.press("Enter");
            assert.equal(await page.evaluate(() => state.id), topic);
            const visible = await page.evaluate(() =>
              collect()[2]
                .filter((n) => n.kind === "step")
                .map((n) => n.id),
            );
            assert.deepEqual(visible, keys.slice(firsts[j], firsts[j + 1]));
            assert.equal(
              await page.locator('[data-topic="' + topic + '"]').getAttribute("aria-pressed"),
              "true",
            );
            assert.ok(
              await page.evaluate(() =>
                Array.from(document.querySelectorAll(".topic-btn")).every(
                  (b) => b.querySelector("text").getBBox().width < b.querySelector("rect").getBBox().width,
                ),
              ),
            );
          }
          await page.locator('[data-topic="all"]').click();
          assert.deepEqual(
            await page.evaluate(() =>
              collect()[2]
                .filter((n) => n.kind === "step")
                .map((n) => n.id),
            ),
            keys,
          );
          await page.locator('[data-id="' + key + '-01"]').click();
          await page.locator('[data-topic="' + topics.at(-1)[0] + '"]').press("Space");
          assert.equal(await page.evaluate(() => state.id), topics.at(-1)[0]);
        } else {
          assert.equal(await page.locator("[data-topic]").count(), 0);
          assert.ok((await page.locator("#mobileIndex .step-entry").count()) >= keys.length);
          assert.equal((await page.locator("#articleWrap .step-set h3").count()) >= topics.length, true);
        }
      }
      console.log("width", width, "all grouped branches and topics ok");
    }
  },
  paving: async function (page) {
    page.setDefaultTimeout(5000);

    for (const width of [1440, 980, 367]) {
      await page.setViewportSize({ width, height: 850 });
      await page.goto(local + "#node=3E-20");
      await page.reload();
      const range = page.locator(".proof-compare input");
      const btn = page.locator(".ground-choices button");
      assert.equal(await btn.count(), 4);
      for (let j = 0; j < 4; j++) {
        await btn.nth(j).click();
        await range.focus();
        await page.keyboard.press("Home");
        assert.equal(await range.inputValue(), "0");
        await page.keyboard.press("End");
        assert.equal(await range.inputValue(), "100");
        await range.fill("40");
        const loc = page.locator(".ground-view");
        await loc.evaluate((n) => n.scrollIntoView({ block: "start" }));
        const checks = await page.locator(".proof-pair img").evaluateAll(async (imgs) => {
          await Promise.all(imgs.map((i) => i.decode()));
          return imgs.map((i) => [
            i.naturalWidth,
            i.naturalHeight,
            i.width,
            i.height,
            i.getBoundingClientRect().top,
            i.getBoundingClientRect().left,
          ]);
        });
        assert.deepEqual(checks[0], checks[1]);
        assert.equal(checks[0][0], j % 2 ? 400 : 1488);
        assert.ok(await loc.evaluate((e) => e.scrollWidth <= e.clientWidth + 1));
        const box = await page.locator(".proof-pair").boundingBox();
        await page.mouse.move(box.x + box.width * 0.4, box.y + box.height / 2);
        await page.mouse.down();
        await page.mouse.move(box.x + box.width * 0.73, box.y + box.height / 2);
        await page.mouse.up();
        assert.ok(Math.abs(Number(await range.inputValue()) - 73) <= 1);
        for (let i = 0; i < 2; i++) {
          const b = page.locator(".proof-full .fig-zoom-btn").nth(i);
          await b.click();
          assert.equal(await page.locator(".lightbox.open").count(), 1);
          const src = await page.locator("#lightboxImg").getAttribute("src");
          assert.ok(src.endsWith((i ? "fig_ground_" : "fig_3e_top_") + (j % 2 ? "ec.png" : "e.png")), src);
          await page.keyboard.press("Escape");
        }
      }
      console.log("Ground controls", width, "4 modes paired + sliding + full images ok");
    }
  },
  towerViews: async function (page) {
    page.setDefaultTimeout(4000);

    for (const [width, height] of [
      [1440, 900],
      [390, 844],
      [320, 720],
    ]) {
      await page.setViewportSize({ width, height });
      await page.goto(local + "#node=3B-16&case=C47&metric=above48");
      await page.reload();
      const a = page.locator(".tower-study");
      await a.waitFor();
      assert.ok((await a.locator(".tower-summary").innerText()).includes("1,274 / 2,584"));
      await a.locator('[data-rule="depth"]').click();
      assert.ok((await a.locator(".tower-summary").innerText()).includes("779 / 2,584"));
      await a.locator('[data-tower="C49"]').click();
      await a.locator('[data-rule="face"]').click();
      await page.reload();
      await a.waitFor();
      assert.ok((await a.locator(".tower-summary").innerText()).includes("1,096 / 2,351"));

      await page.locator('.tower-extra a[href="#node=3E-10&case=C49"]').click();
      await page.locator(".body-focus").waitFor();
      assert.equal(await page.locator("select").inputValue(), "C49");
      await page.locator("select").selectOption("C18");
      await page.locator('.body-focus a[href="#node=3B-16&case=C18"]').click();
      await a.waitFor();
      assert.equal(await page.locator("select").inputValue(), "C18");
      const b = await page.evaluate(() => {
        const s = article.querySelector(".tower-study"),
          sel = s.querySelector("select"),
          bad = [];
        const controls = [...s.querySelectorAll("[data-rule]")];
        let n = 0;
        for (const v of ATLAS.towers) {
          sel.value = v.id;
          sel.dispatchEvent(new Event("change"));
          for (let k = 0; k < 5; k++) {
            n++;
            const b = controls[k];
            b.click();
            const sum = s.querySelector(".tower-summary").innerText;
            const diagram = s.querySelector("svg");
            const counts = ["#ced9e4", "#0b756f"].map((color) =>
              Array.from(
                diagram
                  .querySelector('path[fill="' + color + '"]')
                  ?.getAttribute("d")
                  ?.matchAll(/h(\d+)v1H/g) || [],
              ).reduce((n, u) => n + +u[1], 0),
            );
            if (
              !sum.includes(v.id) ||
              !sum.includes(v.hits[k].toLocaleString("zh-CN") + " / " + v.n.toLocaleString("zh-CN")) ||
              !diagram.getAttribute("aria-label").includes(v.id) ||
              !location.hash.endsWith("case=" + v.id + "&metric=" + b.dataset.rule) ||
              article.scrollWidth > article.clientWidth + 2 ||
              b.getAttribute("aria-pressed") !== "true" ||
              s.querySelectorAll("[data-rule][aria-pressed=true]").length !== 1 ||
              counts[1] !== v.hits[k] ||
              counts[0] + counts[1] !== v.n ||
              s.querySelector('.case-cross[href^="#node=3E-10"]').hash !== "#node=3E-10&case=" + v.id ||
              s.querySelector('.case-cross[href^="#node=D-09"]').hash !== "#node=D-09&item=" + v.id
            )
              bad.push([v.id, k]);
          }
        }
        return [n, bad.length, bad.slice(0, 3)];
      });
      assert.deepEqual(b, [265, 0, []]);
      console.log("All 53 × 5 maps, counts, URLs and crosslinks passed", width);
    }
  },
  development: async function (page) {
    page.setDefaultTimeout(4000);

    for (const width of [1440, 390, 320]) {
      await page.setViewportSize({ width, height: 890 });
      await page.goto(local + "#node=D-08&link=26&seed=60");
      await page.reload();
      const s = page.locator(".rt-study");
      await s.waitFor();
      assert.ok((await s.locator(".rt-readout").innerText()).includes("没有有效路径"));
      await s.locator('button[data-band="1.35"]').click();
      await s.locator('button[data-idx="1"][data-run="0"]').click();
      assert.ok((await s.locator(".rt-readout").innerText()).includes("96.08 dB"));

      const result = await page.evaluate(() => {
        const panel = article.querySelector(".rt-study");
        const { links, seeds } = ATLAS.development;
        const err = [];
        let n = 0,
          missing = 0;
        for (const band of panel.querySelectorAll("[data-band]")) {
          band.click();
          for (const b of panel.querySelectorAll("button[data-idx]")) {
            n++;
            b.click();
            let k = +b.dataset.run,
              r = links[+b.dataset.idx - 1],
              c = panel.querySelector(".rt-readout").innerText;
            if (!r.counts[k]) missing++;
            if (
              +b.textContent !== r.counts[k] ||
              b.getAttribute("aria-pressed") !== "true" ||
              r.band !== +band.dataset.band ||
              b.clientWidth + 1 < b.scrollWidth ||
              panel.clientWidth + 1 < panel.scrollWidth ||
              !location.hash.endsWith("link=" + r.index + "&seed=" + seeds[k]) ||
              !c.includes(r.counts[k] ? r.loss_db[k].toFixed(2) + " dB" : "损耗无可用值")
            )
              err.push(r.index);
          }
        }
        return [n, missing, err];
      });
      assert.deepEqual(result, [216, 14, []]);
      console.log("216 link results, 14 without a valid path", width);
    }
  },
  mapFilters: async function (page) {
    page.setDefaultTimeout(5400);
    for (const width of [1390, 390, 320]) {
      await page.setViewportSize({ width, height: 895 });
      await page.goto(local + "#node=D-09");
      await page.reload();
      const panel = page.locator(".surface-study");
      const canvas = panel.locator("canvas"),
        field = panel.locator(".surf-obj"),
        read = panel.locator(".surf-read"),
        m = panel.locator(".surf-metric");
      await canvas.waitFor();
      assert.ok((await m.innerText()).includes("492,380"));
      assert.ok((await m.innerText()).includes("89.75%"));
      const grids = await page.evaluate(async () => {
        const area = article.querySelector(".surface-study"),
          plot = area.querySelector("canvas");
        const index = await surfaceCache,
          code = ATLAS.surface;
        let tests = 0;
        const errors = [];
        for (const el of area.querySelectorAll("[data-zone]")) {
          el.click();
          let r = index.regions[el.dataset.zone];
          for (let i = -1; i < 9; i++)
            for (let j = 0; j < 3; j++) {
              if ((i === 8 || i === 0) && j !== 0) continue;
              let field = area.querySelector(".surf-class"),
                evidence = area.querySelector(".surf-ev");
              if (j === 0) {
                field.value = String(i);
                field.dispatchEvent(new Event("change"));
              }
              evidence.value = String(j);
              evidence.dispatchEvent(new Event("change"));
              const range =
                r.reduce(
                  (sum, v, k) => sum + ((i === -1 || Math.floor(k / 3) === i) && (!j || k % 3 === j) ? v : 0),
                  0,
                ) / 4;
              tests++;
              if (
                !area
                  .querySelector(".surf-metric b")
                  .innerText.includes(range.toLocaleString("zh-CN") + " m²") ||
                area.scrollWidth > area.clientWidth + 1
              )
                errors.push([el.dataset.zone, i, j, area.querySelector(".surf-metric b").innerText, range]);
            }
        }
        area.querySelector('[data-zoom="0"]').click();
        const pix = plot.getContext("2d").getImageData(0, 0, plot.width, plot.height).data;
        let dif = 0;
        for (let i = 0; i < index.cells.length; i++) {
          const c = index.cells[i],
            k = (c & 15) - 1;
          if (!c) {
            if (pix[i * 4 + 3] !== 0) dif++;
            continue;
          }
          const col = k === 8 ? [255, 255, 255] : code.palette[k];
          if (
            pix[i * 4] !== col[0] ||
            pix[i * 4 + 1] !== col[1] ||
            pix[i * 4 + 2] !== col[2] ||
            pix[i * 4 + 3] !== 255
          )
            dif++;
        }
        return [tests, errors.length, errors.slice(0, 2), dif];
      });
      assert.deepEqual(grids, [78, 0, [], 0]);
      await field.fill("C47");
      await field.press("Enter");
      await field.blur();
      assert.ok((await read.innerText()).includes("113,375"));

      await page.reload();
      await canvas.waitFor();
      assert.equal(await field.inputValue(), "C47");
      await field.fill("v312");
      await field.press("Enter");
      assert.ok((await read.innerText()).includes("乔灌木 10 格"));
      await field.fill("B15");
      await field.press("Enter");
      assert.equal(await field.inputValue(), "C18");
      await field.fill("V901");
      await field.press("Enter");
      assert.ok(await field.evaluate((b) => !b.checkValidity()));
      await panel.locator('[data-zoom="0"]').click();
      await canvas.click();
      await panel.locator('[data-zoom="1"]').click();
      assert.equal(await canvas.getAttribute("width"), "744");
      await canvas.focus();
      await page.keyboard.press("ArrowRight");
      assert.equal(await page.evaluate(() => state.id), "D-09");
      console.log("All raw colours, 78 filters, zoom, B/C/V, touch layout and URL reload OK", width);
    }
  },
  objectLocations: async function (page) {
    page.setDefaultTimeout(6000);

    await page.goto(local + "#node=D-09");
    await page.locator(".surf-obj").waitFor();
    const stats = await page.evaluate(async () => {
      const el = article.querySelector(".surface-study"),
        input = el.querySelector(".surf-obj");
      const info = el.querySelector(".surf-read");
      const { cells } = await surfaceCache;
      let found = 0,
        empty = 0;
      const problems = [];
      for (const group of ATLAS.surface.objects) {
        const id = group.id;
        input.value = id;
        input.dispatchEvent(new Event("input"));
        const p = new URLSearchParams(location.hash.slice(1));
        const fail = () => problems.push(id);
        if (
          p.get("item") !== id ||
          !info.innerText.includes(id) ||
          !info.innerText.includes(group.faces.toLocaleString("zh-CN") + " 面")
        )
          fail();
        if (group.cells) {
          const idHere = cells[+p.get("y") * ATLAS.surface.width + +p.get("x")];
          found++;
          if (
            idHere >> 7 !== Number(id.slice(1)) ||
            (idHere & 15) !== (id[0] === "V" ? 8 : 2) ||
            el.querySelector(".surf-pin").hidden
          )
            fail();
        } else {
          empty++;
          if (
            !el.querySelector(".surf-pin").hidden ||
            p.has("x") ||
            !info.innerText.includes(
              { occluded: "被挡住", no_grid_centre: "未命中", outside: "有效区外" }[group.reason],
            )
          )
            fail();
        }
      }
      return [found, empty, problems.length, problems.slice(0, 4)];
    });
    assert.deepEqual(stats, [424, 25, 0, []]);
    console.log(stats);
    await page.goto(local + "#node=3B-16&case=C47");
    await page.locator(".tower-extra .case-cross").nth(1).click();
    await page.waitForSelector(".surf-obj");
    assert.equal(await page.locator(".surf-obj").inputValue(), "C47");
    await page.locator(".surf-read .case-cross").click();
    assert.equal(await page.locator(".tower-study select").inputValue(), "C47");
  },
  localObjects: async function (page) {
    page.setDefaultTimeout(6000);

    const fs = require("fs"),
      { pathToFileURL } = require("url"),
      p = require("path");
    const url = pathToFileURL(p.resolve("../reports/M3_M4_接管_20261215/全A粗模/原面数据/对象索引.html")).href;
    const hits = [];
    page.on("request", (q) => {
      if (q.url().startsWith("http")) hits.push(q.url());
    });
    for (const width of [1420, 390, 320]) {
      await page.setViewportSize({ width, height: 840 });
      await page.goto(url);
      const select = page.locator("select");
      const input = page.locator("input");
      await input.fill("");
      for (const [k, n] of Object.entries({
        all: 449,
        C: 53,
        B: 39,
        V: 396,
        held: 14,
        infer: 71,
        absent: 25,
        risk: 6,
      })) {
        await select.selectOption(k);
        assert.equal(await page.locator("tbody tr:visible").count(), n);
      }
      await page.locator("button").click();
      await input.fill("b15");
      assert.equal(await page.locator("tbody tr:visible").getAttribute("id"), "C18");
      await input.fill("V312");
      assert.ok((await page.locator("tbody tr:visible").innerText()).includes("乔灌木10格"));
      assert.equal(await page.evaluate(() => document.body.scrollWidth <= innerWidth), true);
      await input.fill("C47");
      await page.reload();
      assert.equal(await page.locator("tbody tr:visible").count(), 1);
      if (width === 390) await page.waitForTimeout(80);
      const refs = await page.evaluate(() => [...document.querySelectorAll("a")].map((a) => a.href));
      assert.equal(refs.filter((s) => s.startsWith("https://")).length, 449);
      const bad = refs.filter((s) => s.startsWith("file:") && !fs.existsSync(new URL(s)));
      assert.equal(bad.length, 0);
      await page.locator("#C47 a").nth(2).click();
      await page.locator(".surf-obj").waitFor();
      assert.equal(await page.locator(".surf-obj").inputValue(), "C47");
      console.log(width, refs.length, "all local file links, 8 filters and C47 lookup OK");
    }
    assert.equal(hits.length, 0);
  },
  localGallery: async function (page) {
    const p = gallery;
    const remote = [];
    page.on("request", (r) => {
      if (r.url().startsWith("http")) remote.push(r.url());
    });
    page.setDefaultTimeout(6000);
    await page.goto(p);
    await page.waitForSelector("#a[data-sheet]");
    const checks0 = await page.evaluate(async () => {
      const problems = [];
      let n = 0;
      const seen = new Set();
      for (let s = 0; s < sets.length; s++)
        for (let l = 0; l < sets[s].cards.length; l++) {
          goto(s, l);
          n++;
          const z = sets[s].cards[l],
            size = sets[s].size;
          const a = $("a"),
            b = $("b");
          if (!seen.has(z.pic)) {
            await Promise.all([a.decode(), b.decode()]);
            seen.add(z.pic);
          }
          for (const [idx, el] of [a, b].entries()) {
            const cell = el.parentElement.getBoundingClientRect(),
              im = el.getBoundingClientRect(),
              scale = cell.width / size;
            if (
              !el.naturalWidth ||
              el.naturalWidth !== media[z.pic].w ||
              im.width <= 0 ||
              Math.abs((cell.left - im.left) / scale - (z.xy[0] + idx * size)) > 0.1 ||
              Math.abs((cell.top - im.top) / scale - z.xy[1]) > 0.1
            )
              problems.push([s, l, "pos"]);
          }
          if (
            $("answer").innerText.indexOf(z.tag) < 0 ||
            document.documentElement.scrollWidth > innerWidth ||
            !location.hash.endsWith("/" + z.id)
          )
            problems.push([s, l, "text"]);
        }
      return [n, seen.size, problems.length, problems.slice(0, 2)];
    });
    console.log(checks0, remote);
    assert.deepEqual(checks0, [1043, 58, 0, []]);
    assert.equal(remote.length, 0);
    await page.setViewportSize({ width: 360, height: 852 });
    await page.locator("#phone").selectOption("7");
    for (let k = 0; k <= 8; k++) {
      await page.locator("#filter").selectOption(String(k));
      const n = await page.locator("#choose option").count();
      if (k < 7) assert.equal(n, [218, 10, 32, 32, 10, 77, 99][k]);
      assert.ok(!(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)));
      console.log("list", k, n);
    }
    await page.locator("#filter").selectOption("1");
    await page.locator("#choose").selectOption({ label: "编号 155" });
    assert.match(await page.locator("#explain").innerText(), /铺装 3 张，裸土 30 张/);
    assert.ok(page.url().endsWith("#survey/155"));
    await page.locator("#blind").check();
    assert.equal(await page.locator("#choose option").count(), 218);
    assert.ok(page.url().endsWith("#survey/155"));
    assert.ok(!(await page.locator("#caption").isVisible()));
    assert.ok(!(await page.locator("#scope").isVisible()));
    await page.locator("#blind").uncheck();
    await page.setViewportSize({ width: 1190, height: 891 });
    await page.waitForTimeout(80);
    await page.reload();
    assert.ok(page.url().endsWith("#survey/155"));
    assert.equal(remote.length, 0);
    await page.setViewportSize({ width: 357, height: 807 });
    for (const [idx, sizes] of [
      [8, [186, 61, 37, 24, 21, 63, 71]],
      [9, [146, 46, 45, 55, 91, 18, 30]],
      [10, [160, 80, 79, 80, 5, 80, 80]],
    ]) {
      await page.locator("#phone").selectOption(String(idx));
      const sizes0 = await page.evaluate(() => groups[si].map((g) => g.items.length));
      console.log("filter", idx, sizes0);
      assert.deepEqual(sizes0, sizes);
      for (let k = 0; k < sizes.length; k++) {
        await page.locator("#filter").selectOption(String(k));
        assert.equal(await page.locator("#choose option").count(), sizes[k]);
        assert.ok(!(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)));
      }
      const prev = page.url();
      await page.locator("#blind").check();
      assert.equal(await page.locator("#choose option").count(), sizes[0]);
      assert.equal(page.url(), prev);
      await page.locator("#blind").uncheck();
    }
    await page.locator("#filter").selectOption("1");
    await page.locator("#choose").selectOption({ label: "编号 02" });
    await page.setViewportSize({ width: 1230, height: 853 });
    await page.waitForTimeout(80);
    await page.reload();
    assert.ok(page.url().endsWith("#pixels/2"));
    assert.equal(remote.length, 0);
  },
  localMobile: async function (page) {
    const p = gallery;
    const remote = [];
    page.on("request", (r) => {
      if (r.url().startsWith("http")) remote.push(r.url());
    });
    page.setDefaultTimeout(6000);
    await page.goto(p);
    await page.waitForSelector("#a[data-sheet]");
    await page.setViewportSize({ width: 375, height: 780 });
    await page.locator("#phone").selectOption("2");
    await page.locator("#choose").selectOption({ label: "编号 57" });
    assert.ok(page.url().endsWith("#raised/57"));
    await page.locator("#blind").check();
    assert.ok(!(await page.locator("#caption").isVisible()));
    await page.keyboard.press("ArrowRight");
    await page.keyboard.press("ArrowLeft");
    assert.ok(page.url().endsWith("#raised/57"));
    await page.locator("#blind").uncheck();
    await page.waitForTimeout(80);
    await page.reload();
    assert.ok(page.url().endsWith("#raised/57"));
    for (let w of [320, 390, 768, 945, 1450]) {
      await page.setViewportSize({ width: w, height: 795 });
      const result = await page.evaluate(() => {
        let n = 0;
        for (let s = 0; s < sets.length; s++) {
          goto(s, 0);
          if (document.documentElement.scrollWidth > innerWidth) n++;
        }
        return [n, $("tag").innerText, $("phone").value];
      });
      assert.deepEqual(result, [0, "验证照片", "10"]);
      console.log(w, "all 11 ok");
    }
    assert.deepEqual(remote, []);
  },
  publicSite: async function (page) {
    page.setDefaultTimeout(10000);

    const url = "https://3d.mingqiguo.com/";
    const events = [];
    page.on("requestfailed", (r) => events.push(r.url()));
    await page.goto(url + "#node=M0", { waitUntil: "domcontentloaded", timeout: 22000 });
    await page.locator('#articleWrap a.node-link[href="#node=D-09"]').click();
    await page.locator(".surf-obj").fill("C47");
    await page.locator(".surf-obj").press("Enter");
    const item = await page.locator(".surf-read").innerText();
    assert.ok(item.includes("113,375"));
    await page.locator(".surf-read .case-cross").click();
    assert.equal(await page.locator(".tower-study select").inputValue(), "C47");
    await page.goto(url + "#node=D-08&link=26&seed=60");
    assert.ok((await page.locator(".rt-readout").innerText()).includes("没有有效路径"));
    await page.goto(url + "#node=D-09&item=V312");
    assert.ok((await page.locator(".surf-read").innerText()).includes("乔灌木 10 格"));
    await page.goto(url + "#node=3E-20");
    assert.equal(await page.locator(".proof-compare input[type=range]").count(), 1);
    for (const [node,width,mode] of [["D-01",1340,"color"],["1C",375,"shape"],["3E-06",320,"proof"]]){
      await page.setViewportSize({width,height:800});
      await page.goto(url+"#node="+node);
      const button=page.locator(".sample-view button");
      await button.click();
      const frame=page.frameLocator(".sample-view iframe");
      await frame.locator("canvas").waitFor();
      assert.equal(await frame.locator("[aria-pressed=true]").getAttribute("data-mode"),mode);
      await frame.locator("[data-mode=color]").click();
      assert.equal(await frame.locator("footer span").count(),8);
      await frame.locator("[data-mode=proof]").click();
      assert.equal(await frame.locator("footer span").count(),3);
      await frame.locator("#top").click();
      await frame.locator("#reset").click();
      await button.click();
      assert.equal(await page.locator("iframe").count(),0);
    }
    assert.equal(events.filter((q) => !q.includes("fig")).length, 0);
    console.log(
      item,
      await page.evaluate(() => [ATLAS.order.length, Object.values(N).filter((n) => n.kind == "step").length]),
      events.filter((q) => !q.includes("fig")).length,
    );
  },
};
async function main() {
  const args = new Set(process.argv.slice(2));
  const browser = await chromium.launch({
    channel: "chrome",
    headless: true,
    args: ["--disable-gpu", "--disable-background-networking"],
  });
  try {
    for (const [key, check] of Object.entries(cases)) {
      if ((key.startsWith("local") && !args.has("--private")) || (key === "publicSite" && !args.has("--live")))
        continue;
      const page = await browser.newPage({ viewport: { width: 1420, height: 870 }, locale: "zh-CN" });
      const errors = [];
      page.on("pageerror", (e) => errors.push(String(e)));
      try {
        console.log("Checking", key);
        await check(page);
        assert.deepEqual(errors, []);
      } finally {
        await page.context().close();
      }
    }
  } finally {
    await browser.close();
  }
  console.log("Atlas checks passed");
}
main().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
