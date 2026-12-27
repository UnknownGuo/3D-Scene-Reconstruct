const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { pathToFileURL } = require("node:url");

const npm = path.join(process.env.HOME, ".npm/_npx");
const reference = fs.readdirSync(npm).map(n => path.join(npm, n, "node_modules/playwright-core"))
  .find(dir => fs.existsSync(path.join(dir, "package.json")));
const { chromium } = require(reference);

(async () => {
  const entry = path.resolve(process.argv[2]);
  const browser = await chromium.launch({headless:true, executablePath:"/usr/bin/google-chrome",
                                        args:["--disable-gpu"]});
  try {
    for (const width of [360, 768, 1400]) {
      const page = await browser.newPage({viewport:{width,height:900}});
      const errors = [];
      page.on("requestfailed", p => errors.push(p.url()));
      page.on("pageerror", error => errors.push(String(error)));
      await page.goto(pathToFileURL(entry).href);
      await page.evaluate(async () => {
        await Promise.all([...document.images].map(image => image.decode()));
      });
      for (const summary of await page.locator("summary").all()) {
        await summary.click();
        assert.equal(await summary.evaluate(e => e.parentElement.open), true);
      }
      assert.deepEqual(errors, []);
      const layout = await page.evaluate(() => ({
        scroll: document.documentElement.scrollWidth,
        window: innerWidth,
        anchorOk: [...document.querySelectorAll('a[href^="#"]')].every(a =>
          document.getElementById(a.hash.slice(1))),
        reviews: document.querySelectorAll("pre.review").length,
        missingImages: [...document.images].filter(e => e.naturalWidth === 0).length
      }));
      assert.equal(layout.scroll, layout.window);
      assert.equal(layout.anchorOk, true);
      assert.equal(layout.reviews, 2);
      assert.equal(layout.missingImages, 0);
      console.log("PASS", width, layout);
      await page.close();
    }
  } finally {
    await browser.close();
  }
})().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
